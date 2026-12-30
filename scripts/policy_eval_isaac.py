#!/usr/bin/env python
"""policy_eval_sync with Isaac RTX as the renderer. MuJoCo still does the physics.

Two processes, because one is impossible: ``isaacsim==5.1.0.0`` is
``Requires-Python ==3.11.*`` (``isaacsim-kernel`` pins ``numpy==1.26.0``) and
``lerobot==0.5.1`` needs python>=3.12 with numpy>=2.0. Isaac Sim 6.1 does not merge them
either -- it collides at ``numpy==2.3.1`` vs ``<2.3.0``. The renderer runs in its own
interpreter (see scripts/isaac_render_server.py) and this process blocks on it, so the
two stay in lockstep: no dropped frames, no clock, nothing asynchronous. It is not dora.
"""
from __future__ import annotations

import argparse
import atexit
import functools
import importlib
import inspect
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HEADER = struct.Struct("!II")
BOOT_TIMEOUT_S = 900.0    # Kit boots in 25-40 s warm; a cold asset cache is far slower.
RENDER_TIMEOUT_S = 300.0
#: The replay renders the wrist-camera training data came from: ego and wrist cameras
#: both at 424x240, then resized to 224x224.
WRIST_RES = (424, 240)
#: The ego view the replay renders hold too (ego_with_hand/, ego_wo_hand/, the Hugging Face
#: videos/head_*.mp4) when a dataset has no recorded camera size.
REPLAY_EGO_RES = (424, 240)
#: One eye of the 848x240 stereo recording used by older datasets.
RGB_MP4_EGO_RES = (424, 240)
#: Send the hob's lit rings and the patty's sear and step Flow on the simulated clock, as the
#: training replays did (stove flames, browned patty). On by default.
#: BHP_RENDER_FLOW=0 turns it off.
RENDER_FLOW_ENV = "BHP_RENDER_FLOW"


def render_flow_enabled(environ=os.environ) -> bool:
    return environ.get(RENDER_FLOW_ENV, "1") != "0"
WRIST_KEYS = {"observation.images.wrist_left": "left", "observation.images.wrist_right": "right"}
RIGHT_EYE_KEY = "observation.images.right"


def _send(sock, header: dict, blob: bytes = b"") -> None:
    payload = json.dumps(header).encode("utf-8")
    sock.sendall(HEADER.pack(len(payload), len(blob)))
    sock.sendall(payload)
    if blob:
        sock.sendall(blob)


def _recv_exactly(sock, count: int) -> bytes:
    chunks, remaining = [], count
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError(f"render server closed with {remaining} of {count} bytes unread")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv(sock) -> tuple[dict, bytes]:
    header_len, blob_len = HEADER.unpack(_recv_exactly(sock, HEADER.size))
    header = json.loads(_recv_exactly(sock, header_len).decode("utf-8"))
    return header, (_recv_exactly(sock, blob_len) if blob_len else b"")


def render_server_env(bh_repo_root: str, environ) -> dict:
    """The render server's environment: ``environ`` with the simulator checkout importable.

    Put the bhddl package root before the simulator checkout on PYTHONPATH.
    With the checkout alone, Python finds the submodule's outer directory
    instead of the package that supplies liquid meshes.
    """
    env = dict(environ)
    paths = [os.path.join(bh_repo_root, "bhddl"), bh_repo_root]
    inherited = env.pop("BHP_RENDER_PYTHONPATH", env.get("PYTHONPATH"))
    if inherited:
        paths.append(inherited)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["BH_ROOT"] = bh_repo_root
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    return env


class IsaacBridge:
    """Owns the render subprocess and hands back frames for the current sim state.

    One render per control tick, not two: the video frame is captured right after
    ``env.step()`` and the policy's observation is read at the top of the next iteration,
    with nothing stepping the env in between. Those are the same state, so the second
    caller is served from cache. Halving the RTX work is worth the bookkeeping.
    """

    def __init__(self, python: str, bh_repo_root: str, res, res3, camera: str,
                 emit_third: bool, wrist: bool = False, wrist_res=WRIST_RES,
                 eyes: str = "both") -> None:
        self.python = python
        # "left" mounts only the left ZED eye; the server repeats it in the stereo layout.
        self.eyes = eyes
        self.wrist = bool(wrist)
        self.wrist_res = tuple(wrist_res)
        self._wrist = None
        self.bh_repo_root = bh_repo_root
        self.flow = render_flow_enabled()
        self.res = res
        self.res3 = res3
        self.camera = camera
        self.emit_third = emit_third
        self.proc = None
        self.sock = None
        self._listener = None
        self._sock_dir = None
        self._booted = False
        # Single-slot cache keyed on (epoch, sim time, step). `epoch` separates trials:
        # TaskEnv.reset keeps env.data.time and step_count running, so a new trial's first
        # frame has the same (time, step) as the previous trial's last one. new_trial(),
        # which _install runs after every reset_trial_state, bumps it.
        self._epoch = 0
        self._last_time = None
        self._cache_key = None
        self._cache = None
        # The current trial's texture sets (rollout_textures); None keeps the scene's baked ones.
        self._texture_sets = None

    def start(self) -> None:
        server = Path(__file__).resolve().parent / "isaac_render_server.py"
        if not server.is_file():
            raise FileNotFoundError(f"render server not found: {server}")
        if not os.access(self.python, os.X_OK):
            raise FileNotFoundError(
                f"isaac python is not executable: {self.python}\n"
                "       Point --isaac-python or ISAAC_PYTHON at the full bh interpreter, "
                "e.g. <conda>/envs/bh/bin/python")

        self._sock_dir = tempfile.mkdtemp(prefix="bhp-isaac-")
        sock_path = os.path.join(self._sock_dir, "render.sock")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(sock_path)
        self._listener.listen(1)
        self._listener.settimeout(BOOT_TIMEOUT_S)

        env = render_server_env(self.bh_repo_root, os.environ)

        print(f"[policy_eval_isaac] starting render server: {self.python}", flush=True)
        self.proc = subprocess.Popen(
            [self.python, str(server), "--socket", sock_path],
            env=env, cwd=self.bh_repo_root)
        try:
            self.sock, _ = self._listener.accept()
        except socket.timeout as exc:
            self.stop()
            raise RuntimeError(
                f"render server did not connect within {BOOT_TIMEOUT_S:.0f}s") from exc
        self.sock.settimeout(BOOT_TIMEOUT_S)
        atexit.register(self.stop)

    def stop(self) -> None:
        if self.sock is not None:
            try:
                _send(self.sock, {"op": "close"})
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Kit is known not to exit cleanly; do not let it hold the GPU.
                self.proc.kill()
        self.proc = None
        if self._sock_dir and os.path.isdir(self._sock_dir):
            for name in os.listdir(self._sock_dir):
                try:
                    os.unlink(os.path.join(self._sock_dir, name))
                except OSError:
                    pass
            try:
                os.rmdir(self._sock_dir)
            except OSError:
                pass
            self._sock_dir = None

    def _call(self, header: dict, timeout: float) -> tuple[dict, bytes]:
        if self.sock is None:
            raise RuntimeError("render server is not running")
        self.sock.settimeout(timeout)
        _send(self.sock, header)
        reply, blob = _recv(self.sock)
        if not reply.get("ok"):
            raise RuntimeError(
                "isaac render server failed: "
                + str(reply.get("error", "<no reason>"))
                + ("\n" + reply["traceback"] if reply.get("traceback") else ""))
        return reply, blob

    def _boot(self, env) -> None:
        started = time.perf_counter()
        reply, _ = self._call({
            "op": "boot",
            "scene_xml": env.scene_xml_text,
            "rest_poses": env.get_rest_poses(),
            "res": list(self.res),
            "res3": list(self.res3) if self.res3 else None,
            "emit_third": self.emit_third,
            "camera": self.camera,
            "wrist": self.wrist,
            "wrist_res": list(self.wrist_res),
            "eyes": self.eyes,
            "flow": self.flow,
            # The first trial's draw; the scene's baked marker when there is none.
            "texture_sets": self._texture_sets,
        }, BOOT_TIMEOUT_S)
        self._booted = True
        print(f"[policy_eval_isaac] Kit ready in {time.perf_counter() - started:.1f}s "
              f"(render_mode={reply.get('render_mode')})", flush=True)

    def new_trial(self, texture_sets: dict | None = None) -> None:
        """A trial starts: drop the cached frames, and have the server restart its per-trial
        state (warm-up passes, the follow camera's smoothing, flames, sear and the Flow
        clock) and re-skin the scene with ``texture_sets`` (rollout_textures; None keeps the
        textures as they are). Called right after the evaluator's reset_trial_state (see
        _install). Before the first render there is no server yet: boot starts it fresh and
        applies the sets kept here."""
        self._epoch += 1
        self._cache_key = None
        self._cache = None
        self._wrist = None
        self._last_time = None
        self._texture_sets = None if texture_sets is None else dict(texture_sets)
        if self._booted:
            self._call({"op": "reset", "texture_sets": self._texture_sets}, RENDER_TIMEOUT_S)

    def frames(self, env) -> tuple[np.ndarray, np.ndarray | None]:
        """(stereo HxWx3 left|right, third-person or None) for the env's current state."""
        if not self._booted:
            self._boot(env)

        now = float(env.data.time)
        # The check this bridge always had: an env whose clock goes back on reset starts a
        # trial here too, in case a caller resets it without going through reset_trial_state.
        # TaskEnv's clock never goes back, which is why new_trial is called explicitly.
        if self._last_time is not None and now < self._last_time - 1e-9:
            try:
                self.new_trial()
            except RuntimeError:
                pass
        self._last_time = now

        key = (self._epoch, now, int(getattr(env, "step_count", -1)))
        if key == self._cache_key and self._cache is not None:
            return self._cache

        # The renderer's per-frame inputs besides poses, as the training replays recorded
        # them (env.get_success_metrics): lamps, the patty's sear and which hob rings are lit.
        try:
            metrics = env.get_success_metrics() or {}
        except Exception:  # noqa: BLE001 - these are cosmetic; never fail a rollout for them
            metrics = {}

        request = {
            "op": "render",
            "links": env.get_robot_link_poses(),
            "objs": env.get_obj_states(),
            "lights": metrics.get("lights") or {},
            "want_third": self.emit_third,
            "want_wrist": self.wrist,
        }
        if self.flow:
            request.update(appearance=metrics.get("appearance") or {},
                           burners=metrics.get("burners") or {}, time=now)
        reply, blob = self._call(request, RENDER_TIMEOUT_S)

        stereo_shape = tuple(reply["stereo_shape"])
        count = int(np.prod(stereo_shape))
        stereo = np.frombuffer(blob, dtype=np.uint8, count=count).reshape(stereo_shape)
        offset = count
        third = None
        if reply.get("third_shape"):
            third_shape = tuple(reply["third_shape"])
            third = np.frombuffer(
                blob, dtype=np.uint8, count=int(np.prod(third_shape)), offset=offset
            ).reshape(third_shape)
            offset += int(np.prod(third_shape))
        wrist = {}
        for side in ("left", "right"):
            shape = (reply.get("wrist_shapes") or {}).get(side)
            if shape:
                wrist[side] = np.frombuffer(
                    blob, dtype=np.uint8, count=int(np.prod(shape)), offset=offset
                ).reshape(tuple(shape))
                offset += int(np.prod(shape))
        if self.wrist and sorted(wrist) != ["left", "right"]:
            raise RuntimeError("isaac render server returned no wrist frames")
        self._cache_key = key
        self._cache = (stereo, third)
        self._wrist = wrist
        return self._cache

    def wrist_frames(self, env) -> dict[str, np.ndarray]:
        """{"left", "right"} wrist frames (HxWx3, at ``wrist_res``) for the current state."""
        if not self.wrist:
            raise RuntimeError(
                "this checkpoint uses wrist cameras; re-run policy_eval_isaac.py with --wrist "
                "(BHP_ROLLOUT_WRIST=1 for slurm/sbatch_rollout.sh)")
        self.frames(env)
        return self._wrist


_BRIDGE: IsaacBridge | None = None


def ego_eyes(choice: str) -> tuple[str, str]:
    """The training videos used both-eye tiled rendering, even for a left-eye input."""
    if choice != "auto":
        return choice, "--eyes"
    return "both", "match the tiled rendering used for training"


def checkpoint_wrist_config(checkpoint, *, max_depth=4, max_bytes=8 << 20) -> Path | None:
    """Choose the wrist hardware before the evaluator builds the environment."""
    camera = "wrist_left"
    if not checkpoint:
        return None
    root = Path(checkpoint).expanduser()
    if root.name.startswith("ckpt_") and root.parent.name == "checkpoints":
        # Psi-0 loads <run>/checkpoints/ckpt_<step>, but saves its camera list
        # in <run>/run_config.json. Inspect that file without scanning other runs.
        config = root.parent.parent / "run_config.json"
        try:
            if (config.stat().st_size <= max_bytes
                    and camera in config.read_text(encoding="utf-8", errors="ignore")):
                return config
        except OSError:
            pass
    roots = [root] if root.is_dir() else []
    roots.append(root.parent)  # Psi-0 keeps run_config.json beside checkpoints/
    for base in roots:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            depth = len(Path(dirpath).relative_to(base).parts)
            if depth >= max_depth or (base is not root and depth >= 1):
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith((".", "wandb", "rollout"))]
            for name in filenames:
                path = Path(dirpath) / name
                if not name.endswith(".json") and not (name == "conf.yaml" and path.parent.name == "experiment_cfg"):
                    continue
                try:
                    if path.stat().st_size > max_bytes:
                        continue
                    if camera in path.read_text(encoding="utf-8", errors="ignore"):
                        return path
                except OSError:
                    continue
    return None


#: Light bounces of the frames a policy trained on. Teleop rgb.mp4 was rendered live at
#: Kit's RTPT preset (3); the offline replay renders (wrist/ego_with_hand/ego_wo_hand
#: videos) raise it to 10 so glass transmits. A rollout must light the scene the same way.
TELEOP_BOUNCES = 3
REPLAY_BOUNCES = 10


def checkpoint_training_dataset(checkpoint) -> Path | None:
    """The dataset directory the run that produced ``checkpoint`` trained on.

    Read from the training job's ``train/status.json`` (``dataset_dir``), found by walking
    up from the checkpoint, which every backend's run layout puts under ``<run>/train``;
    a LeRobot checkpoint's own ``train_config.json`` is the fallback.
    """
    if not checkpoint:
        return None
    path = Path(checkpoint).expanduser()
    for directory in (path, *path.parents):
        if directory.name == "runs":
            break
        for status in (directory / "status.json", directory / "train" / "status.json"):
            if status.parent.name != "train" or not status.is_file():
                continue
            try:
                dataset = json.loads(status.read_text(encoding="utf-8")).get("dataset_dir")
            except (OSError, ValueError):
                dataset = None
            if dataset:
                return Path(dataset)
    for config in (path / "pretrained_model" / "train_config.json", path / "train_config.json"):
        try:
            root = (json.loads(config.read_text(encoding="utf-8")).get("dataset") or {}).get("root")
        except (OSError, ValueError):
            continue
        if root:
            return Path(root)
    return None


def checkpoint_training_manifest(checkpoint) -> tuple[Path | None, dict]:
    """The LeRobot dataset ``checkpoint`` trained on (or its GR00T/Psi0/XR1 dataset was
    derived from) and its conversion manifest; ``{}`` when either cannot be read."""
    dataset = checkpoint_training_dataset(checkpoint)
    if dataset is None:
        return None, {}
    try:
        manifest = json.loads((dataset / "conversion_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dataset, {}
    # A GR00T/Psi0/XR1 dataset is derived from a LeRobot one, and XR1's manifest does not
    # repeat the camera source: read it from that LeRobot dataset (``input``).
    source = manifest.get("input")
    if isinstance(source, str) and Path(source) != dataset:
        try:
            manifest = json.loads((Path(source) / "conversion_manifest.json").read_text(encoding="utf-8"))
            dataset = Path(source)
        except (OSError, ValueError):
            pass
    return dataset, manifest


def training_render_bounces(checkpoint) -> tuple[int | None, str]:
    """The bounce count ``checkpoint``'s training frames were rendered with, and why.

    ``None`` when the training dataset or its conversion manifest cannot be found.
    """
    dataset, manifest = checkpoint_training_manifest(checkpoint)
    if dataset is None:
        return None, "training dataset not found"
    if not any(isinstance(manifest.get(k), bool) for k in ("wrist", "ego_from_replay")):
        return None, f"no camera provenance in {dataset}"
    if manifest.get("wrist") or manifest.get("ego_from_replay"):
        return REPLAY_BOUNCES, f"{dataset} was converted from the replay renders"
    return TELEOP_BOUNCES, f"{dataset} was converted from the teleop rgb.mp4"


def recorded_source_cameras(checkpoint) -> tuple[dict | None, str]:
    """``{camera key: [width, height]}`` of the frames ``checkpoint`` trained on before
    conversion resized them, and where that was read: the training dataset's conversion
    manifest when available, then ``source_cameras`` in an archived ``run.json`` beside
    the checkpoints. None for data converted before it was recorded."""
    from behavior_humanoid_policy.data import cameras as source_cameras

    dataset, manifest = checkpoint_training_manifest(checkpoint)
    found = source_cameras.valid(manifest.get(source_cameras.KEY))
    if found:
        return found, f"recorded by the conversion of {dataset}"
    found, run = source_cameras.of_run(checkpoint)
    if found:
        return found, f"recorded in {run}"
    return None, ""


def recorded_size(checkpoint, key: str) -> tuple[tuple[int, int] | None, str]:
    """The (width, height) camera ``key``'s training frames had, if the data recorded it."""
    recorded, where = recorded_source_cameras(checkpoint)
    size = (recorded or {}).get(key)
    return (tuple(size), f"its training frames' size, {where}") if size else (None, "")


def training_ego_resolution(checkpoint) -> tuple[tuple[int, int], str]:
    """The per-eye (width, height) ``checkpoint``'s ego training frames were rendered at, and
    why. The conversion records each camera's source frame size in ``source_cameras``.
    Rendering at another size can change the field of view and detail.
    Older datasets used 424x240 replay renders or one eye of an 848x240 rgb.mp4."""
    size, why = recorded_size(checkpoint, "observation.images.left")
    if size:
        return size, why
    dataset, manifest = checkpoint_training_manifest(checkpoint)
    if dataset is None:
        return REPLAY_EGO_RES, "training dataset not found; the pipeline's datasets are the replay renders"
    if not any(isinstance(manifest.get(k), bool) for k in ("wrist", "ego_from_replay")):
        return REPLAY_EGO_RES, (f"no conversion_manifest.json in {dataset}; the pipeline's datasets "
                                "are the replay renders")
    if manifest.get("wrist") or manifest.get("ego_from_replay"):
        return REPLAY_EGO_RES, f"{dataset} was converted from the replay renders"
    return RGB_MP4_EGO_RES, f"{dataset} was converted from the teleop rgb.mp4 (one 424x240 eye)"


def ego_resolution(wrist: bool, checkpoint, width=None, height=None):
    """The per-eye ego (width, height) a rollout renders at, and why."""
    if wrist:
        default, why = recorded_size(checkpoint, "observation.images.left")
        if default is None:
            default, why = WRIST_RES, "the wrist replay renders (no source size recorded)"
    else:
        default, why = training_ego_resolution(checkpoint)
    if width is not None or height is not None:
        why = "--isaac-width/--isaac-height"
    return (width or default[0], height or default[1]), why


def training_wrist_resolution(checkpoint) -> tuple[tuple[int, int], str]:
    """The (width, height) the wrist cameras' training frames had: recorded by the data
    (source_cameras), else the wrist replay renders' 424x240."""
    size, why = recorded_size(checkpoint, "observation.images.wrist_left")
    return (size, why) if size else (WRIST_RES, "the wrist replay renders (no source size recorded)")


def trial_texture_sets(passthrough, environ=os.environ):
    """seed -> the texture sets of that trial (rollout_textures): a draw per trial keyed on the
    evaluation-wide trial index, found from this process's --seed and its parallel_rollout
    offset, or with BHP_TRIAL_TEXTURES=0 the scene's baked draw for all."""
    from behavior_humanoid_policy.rollout import textures as rollout_textures
    from behavior_humanoid_policy.rollout.recording import TRIAL_OFFSET_ENV

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--seed", type=int, default=0)  # policy_eval_sync's default
    process_seed = parser.parse_known_args(passthrough)[0].seed
    offset = int(environ.get(TRIAL_OFFSET_ENV) or 0)
    per_trial = rollout_textures.enabled(environ)
    if per_trial:
        print(f"[policy_eval_isaac] texture sets: drawn per trial from base seed "
              f"{process_seed - offset}, as teleop draws them per episode", flush=True)
    else:
        print(f"[policy_eval_isaac] texture sets: the scene's own for every trial "
              f"({rollout_textures.TRIAL_TEXTURES_ENV}=0)", flush=True)
    return rollout_textures.for_process(process_seed, offset, per_trial=per_trial)


def _install(pes, bridge: IsaacBridge, policy_size=(224, 224), texture_sets=None) -> None:
    """Rebind the render entry points (ego, video, and the multi-camera render_policy_images),
    and wrap reset_trial_state so each trial's renders start afresh (IsaacBridge.new_trial),
    re-skinned with ``texture_sets(seed)`` when given (rollout_textures.for_process; a draw
    equal to the scene's is a no-op in the renderer). Nothing else in policy_eval_sync changes.

    ``policy_size`` is (height, width): the geometry the *policy* was trained on, which
    defaults to 224x224. Psi0 resolves its saved checkpoint size first; None keeps
    the native eye for aspect-preserving transforms. main() reads it off the
    runtime the policy shim installed rather than keeping a per-backend table here.
    """
    from PIL import Image

    size = None if policy_size is None else (int(policy_size[0]), int(policy_size[1]))

    def render_eye_policy_image(env, side):
        stereo, _ = bridge.frames(env)
        half = stereo.shape[1] // 2
        eye = np.ascontiguousarray(stereo[:, :half] if side == "left" else stereo[:, half:])
        if size is None:
            return eye
        height, width = size
        resized = Image.fromarray(eye, mode="RGB").resize(
            (width, height), Image.Resampling.BILINEAR)  # PIL takes (w, h)
        return np.array(resized, dtype=np.uint8, copy=True, order="C")

    def render_left_policy_image(env):
        return render_eye_policy_image(env, "left")

    def render_inference_video_frames(env):
        stereo, third = bridge.frames(env)
        if third is None:
            raise ValueError(
                "isaac render server returned no third-person frame; "
                "re-run with --no-video or enable the third-person camera")
        return np.ascontiguousarray(stereo), np.ascontiguousarray(third)

    wrist_size = size or (224, 224)

    def render_policy_images(env, keys):
        """The ego view plus whichever right-eye and wrist views ``keys`` names, each resized
        to the training image size."""
        images = {}
        for key in keys:
            if key == "observation.images.left":
                images[key] = render_left_policy_image(env)
            elif key == RIGHT_EYE_KEY:
                if bridge.eyes != "both":
                    raise ValueError(f"{key} needs both ZED eyes rendered; pass --eyes both")
                images[key] = render_eye_policy_image(env, "right")
            elif key in WRIST_KEYS:
                frame = bridge.wrist_frames(env)[WRIST_KEYS[key]]
                height, width = wrist_size
                images[key] = np.array(
                    Image.fromarray(np.ascontiguousarray(frame), mode="RGB").resize(
                        (width, height), Image.Resampling.BILINEAR),
                    dtype=np.uint8, copy=True, order="C")
            else:
                raise ValueError(f"the Isaac evaluator cannot render camera {key!r}")
        return images

    # Every trial begins with the evaluator's reset_trial_state, which the evaluator, the
    # rollout recorder and custom runtimes all look up on the module when they
    # call it, so rebinding it here starts each trial's renders afresh (IsaacBridge.new_trial).
    reset_trial_state = pes.reset_trial_state
    trial = {"begun": False}

    def begin_trial(seed):
        bridge.new_trial(texture_sets(int(seed)) if texture_sets is not None and seed is not None else None)
        trial["begun"] = True

    def render_while_settling(env):
        bridge.frames(env)  # every camera, ego, wrist and third person; the frames are dropped

    @functools.wraps(reset_trial_state)
    def reset_trial_state_and_renderer(*args, **kwargs):
        trial["begun"] = False
        result = reset_trial_state(*args, **kwargs)
        if not trial["begun"]:  # no settle rendered this trial in (BHP_SETTLE_TICKS=0, ...)
            begin_trial(kwargs.get("seed"))
        return result

    # rollout_settle starts the trial before its settle and renders the settle's last ticks,
    # so the first observation follows a run of draws of this trial, as in the training replays.
    pes.SETTLE_RENDER = (begin_trial, render_while_settling)

    pes.render_left_policy_image = render_left_policy_image
    pes.render_inference_video_frames = render_inference_video_frames
    pes.render_policy_images = render_policy_images
    pes.reset_trial_state = reset_trial_state_and_renderer
    pes.RENDERER = "isaac"  # read by rollout_recording's provenance
    pes.ISAAC_EYES = getattr(bridge, "eyes", None)  # likewise: which ego render path ran
    # ... and each trial's texture sets, by its seed.
    pes.ISAAC_TRIAL_TEXTURES = texture_sets
    # The scene supplies the camera intrinsics. Record the per-eye size with no overrides.
    res = getattr(bridge, "res", None)
    pes.ISAAC_EGO_RENDER = (None if res is None else
                            {"res": [int(res[0]), int(res[1])], "fovy": {}})


def _prepare_runtime(pes, shim, checkpoint, argv):
    from behavior_humanoid_policy.rollout.recording import bind_recording

    try:
        inspect.signature(pes.main).bind(argv, runtime=None)
    except TypeError as exc:
        raise RuntimeError("Update BH_REPO_ROOT to a simulator supporting runtime plans") from exc
    if not hasattr(shim, "runtime_factory"):
        raise TypeError(f"{shim.__name__} must define runtime_factory(checkpoint)")
    runtime = shim.runtime_factory(checkpoint)
    if isinstance(runtime.hz, bool) or not 0 < runtime.hz <= pes.EXPECTED_CONTROL_HZ:
        raise ValueError(f"Invalid policy frequency {runtime.hz} Hz")
    bind_recording(pes)
    return runtime


def main(argv=None) -> int:
    global _BRIDGE
    argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(add_help=False)
    group = parser.add_argument_group("isaac options")
    group.add_argument("--isaac-python", default=os.environ.get("BHP_ISAAC_PYTHON") or os.environ.get("ISAAC_PYTHON"),
                       help="interpreter of the Isaac render env (default: $BHP_ISAAC_PYTHON or $ISAAC_PYTHON)")
    group.add_argument("--bh-repo-root", default=os.environ.get("BH_REPO_ROOT"),
                       help="Behavior-humanoid checkout (default: $BH_REPO_ROOT)")
    group.add_argument("--isaac-width", type=int, default=None,
                       help="per-eye ego width (default: the training frames' width, "
                            "424 for the replay renders and rgb.mp4; "
                            "training_ego_resolution)")
    group.add_argument("--isaac-height", type=int, default=None,
                       help="per-eye ego height (default: the training frames' height, "
                            "240 for the replay renders)")
    group.add_argument("--wrist", nargs="?", const="on", choices=("auto", "on", "off"),
                       default={"1": "on", "0": "off"}.get(os.environ.get("BHP_ROLLOUT_WRIST", ""), "auto"),
                       help="render both D405 wrist cameras and build the robot with its wrist "
                            "hardware (BH_WRIST_CAMERA=1), as the replay training data was. "
                            "auto (default) turns it on when the checkpoint's configs name a "
                            "wrist camera; $BHP_ROLLOUT_WRIST=1/0 forces on/off")
    group.add_argument("--eyes", choices=("auto", "left", "both"), default="auto",
                       help="ego ZED eyes to render. auto (default) = both, as the replay "
                            "training renders were drawn (one tiled render product) even for a "
                            "checkpoint that reads only the left; left renders only the left eye "
                            "through the one-camera path, faster but not the training's path "
                            "(the robot video then repeats it in the right's place)")
    # The third-person shot only feeds the MP4, never the policy, so it is rendered small.
    group.add_argument("--third-width", type=int, default=320)
    group.add_argument("--third-height", type=int, default=180)
    group.add_argument("--camera", choices=("follow", "fix"), default="follow",
                       help="third-person shot: ride along, or a fixed tripod")
    group.add_argument("--policy-shim", default=os.environ.get("BHP_POLICY_SHIM"),
                       help="module providing runtime_factory(checkpoint), e.g. "
                            "behavior_humanoid_policy.policy.psi0.eval_adapter (default: $BHP_POLICY_SHIM)")
    args, passthrough = parser.parse_known_args(argv)
    checkpoints = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    checkpoints.add_argument("--checkpoint")
    args, passthrough = checkpoints.parse_known_args(passthrough, namespace=args)
    if args.checkpoint is not None:
        passthrough = ["--checkpoint", args.checkpoint, *passthrough]

    if any(token.partition("=")[0] == "--renderer" for token in passthrough):
        parser.error("Remove --renderer. Isaac renders all rollouts.")
    if os.environ.get("RENDERER") not in (None, "", "isaac"):
        parser.error("RENDERER must be isaac")
    if not args.isaac_python:
        parser.error("--isaac-python, BHP_ISAAC_PYTHON or ISAAC_PYTHON is required")
    if not args.bh_repo_root:
        parser.error("--bh-repo-root or BH_REPO_ROOT is required")

    if args.wrist == "auto":
        found = checkpoint_wrist_config(args.checkpoint)
        args.wrist = "on" if found else "off"
        print(f"[policy_eval_isaac] wrist cameras: {args.wrist}"
              + (f" ({found} names a wrist camera)" if found else ""), flush=True)
    args.wrist = args.wrist == "on"
    args.eyes, why = ego_eyes(args.eyes)
    print(f"[policy_eval_isaac] ego eyes: {args.eyes} ({why})", flush=True)
    if args.wrist:
        # The D405 robot: its wrist cameras exist and its ego view shows the hardware, as
        # the ego_with_hand training videos do. Read when the env assembles its robot.
        os.environ["BH_WRIST_CAMERA"] = "1"
    if os.environ.get("BH_RTPT_BOUNCES"):
        print(f"[policy_eval_isaac] light bounces: {os.environ['BH_RTPT_BOUNCES']} (BH_RTPT_BOUNCES)",
              flush=True)
    else:
        bounces, reason = training_render_bounces(args.checkpoint)
        if bounces is not None:
            # Inherited by the render server, whose own default only fills an unset value.
            os.environ["BH_RTPT_BOUNCES"] = str(bounces)
        print(f"[policy_eval_isaac] light bounces: "
              + (f"{bounces} ({reason})" if bounces is not None
                 else f"render server default ({reason}); set BH_RTPT_BOUNCES to choose"),
              flush=True)
    eye_res, why = ego_resolution(args.wrist, args.checkpoint,
                                  args.isaac_width, args.isaac_height)
    print(f"[policy_eval_isaac] ego render: {eye_res[0]}x{eye_res[1]} per eye ({why})", flush=True)
    wrist_res, wrist_why = training_wrist_resolution(args.checkpoint)
    if args.wrist:
        print(f"[policy_eval_isaac] wrist render: {wrist_res[0]}x{wrist_res[1]} ({wrist_why})", flush=True)

    bh_repo_root = str(Path(args.bh_repo_root).expanduser().resolve())
    os.environ["BH_ROOT"] = bh_repo_root
    sys.path[:] = [bh_repo_root, *(p for p in sys.path if p != bh_repo_root)]
    import behavior_humanoid.rollout.policy_eval_sync as pes

    policy_size = (224, 224)
    runtime = None
    if args.policy_shim:
        shim = importlib.import_module(args.policy_shim)
        if args.checkpoint is None:
            parser.error("--checkpoint is required")
        runtime = _prepare_runtime(pes, shim, Path(args.checkpoint), passthrough)
        policy_size = runtime.image_size

    # --no-video is policy_eval_sync's flag; honour it here so we do not pay for a
    # third-person RTX pass whose frames nobody writes.
    emit_third = "--no-video" not in passthrough

    _BRIDGE = IsaacBridge(
        python=args.isaac_python,
        bh_repo_root=bh_repo_root,
        res=eye_res,
        res3=(args.third_width, args.third_height),
        camera=args.camera,
        emit_third=emit_third,
        wrist=args.wrist,
        wrist_res=wrist_res,
        eyes=args.eyes,
    )
    _BRIDGE.start()
    _install(pes, _BRIDGE, policy_size=policy_size, texture_sets=trial_texture_sets(passthrough))
    try:
        if runtime is not None:
            return pes.main(passthrough, runtime=runtime)
        return pes.main(passthrough)
    finally:
        _BRIDGE.stop()


if __name__ == "__main__":
    raise SystemExit(main())
