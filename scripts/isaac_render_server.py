#!/usr/bin/env python
"""Isaac RTX render server: draws frames for policy_eval_isaac, over a unix socket.

Runs in the Isaac env (python 3.11, isaacsim 5.1), NOT in the eval env. That split is
forced, not stylistic: ``isaacsim==5.1.0.0`` is ``Requires-Python ==3.11.*`` with
``isaacsim-kernel`` pinning ``numpy==1.26.0``, while ``lerobot==0.5.1`` needs python
>=3.12 and numpy>=2.0. No interpreter satisfies both, so the eval loop and the renderer
have to be two processes. Isaac Sim 6.1 does not fix this -- it moves the collision to
``numpy==2.3.1`` vs lerobot's ``<2.3.0`` -- and it would change the pixels besides, since
6.x defaults to RealTimePathTracing where 5.1 defaults to RaytracedLighting. 5.1 is also
what rendered the training data, which is the whole point.

**Nothing here simulates.** MuJoCo owns physics in the client process; this draws the
poses it is handed. Same contract as nodes/isaac_renderer.py, which says so at length.

The transport is a unix socket rather than stdin/stdout because Kit writes a great deal
to stdout during boot and would corrupt a stdout-framed protocol. stdout/stderr stay
free for Kit's own logging, which is where you look when a render goes wrong.

    python scripts/isaac_render_server.py --socket /tmp/bhp-isaac.sock

Framing, both directions: ``!II`` (header_len, blob_len), then a JSON header, then the
raw blob. Ops: ``boot`` (build the world, once), ``render`` (one frame), ``close``.
A ``render`` blob is the stereo pair, then the third-person frame (``third_shape``), then,
when booted with ``wrist``, the left and right wrist frames (``wrist_shapes``).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import traceback

HEADER = struct.Struct("!II")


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
            raise ConnectionError(f"peer closed with {remaining} of {count} bytes unread")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv(sock) -> tuple[dict, bytes]:
    header_len, blob_len = HEADER.unpack(_recv_exactly(sock, HEADER.size))
    header = json.loads(_recv_exactly(sock, header_len).decode("utf-8"))
    return header, (_recv_exactly(sock, blob_len) if blob_len else b"")


def _log(message: str) -> None:
    print(f"[isaac_render_server] {message}", file=sys.stderr, flush=True)


def _isolated_kit_args(environ) -> list[str]:
    """Keep job-specific Kit settings, caches and logs out of the installation."""
    args = []
    if environ.get("BHP_ISAAC_USER_CONFIG"):
        args.append("--/app/userConfigPath=" + environ["BHP_ISAAC_USER_CONFIG"])
    portable_root = environ.get("BHP_ISAAC_PORTABLE_ROOT")
    if not portable_root and environ.get("BHP_ISOLATED_RUNTIME") == "1":
        portable_root = environ.get("ISAAC_HOME")
    if portable_root:
        args.extend(["--portable-root", portable_root])
    return args


class _Engine:
    """One IsaacRenderer plus the third-person camera, built once and reused.

    Kit cannot be torn down and rebuilt inside a process, so every trial of a rollout
    shares this. That is sound here because TaskEnv.reset() re-seeds the layout without
    rebuilding the model -- object poses move, the scene does not -- and moving poses is
    exactly what write_pose sends every frame.
    """

    #: Extra render passes discarded on the first frame of a trial. The third-person
    #: camera is placed from scratch there, and Omniverse's temporal denoiser has no
    #: history for a shot that jumped, so frame 0 comes back speckled with colour noise.
    #: The ego pair never needs this -- those cameras are parented to the head prim and
    #: move continuously. Costs ~3 RTX passes per trial, which is nothing against 2000.
    WARMUP_PASSES = 3
    FIRST_FLOW_DT = 1.0 / 50.0

    def __init__(self) -> None:
        self.engine = None
        self.follow = None
        self.root_link = None
        self.emit_third = False
        self.wrist = False
        self._warm = 0
        self.flow = False
        self._flow_max_dt = None
        self._flow_time = None      # simulated time of the previous frame, None before the first
        self._flow_burners = {}     # the previous frame's burner controls

    def boot(self, header: dict) -> dict:
        scene_xml = header["scene_xml"]
        if not scene_xml.lstrip().startswith("<"):
            raise ValueError("scene_xml must be the assembled xml text (env.scene_xml_text)")
        width, height = header.get("res") or (640, 360)
        third = header.get("res3")
        self.emit_third = bool(header.get("emit_third", True))
        self.flow = bool(header.get("flow", False))
        # Wrist cameras exist only on the D405 robot, whose scene the client builds with
        # BH_WRIST_CAMERA=1. Rendered at the replay resolution the training videos used.
        self.wrist = bool(header.get("wrist", False))
        wrist_res = tuple(int(v) for v in (header.get("wrist_res") or (424, 240)))
        # policy_eval_isaac sets BH_RTPT_BOUNCES from the checkpoint's training data
        # (3 for teleop rgb.mp4, 10 for the offline replay renders); 10 only fills in
        # when that could not be determined.
        os.environ.setdefault("BH_RTPT_BOUNCES", "10")
        # "left" mounts only the left ZED eye (BH_ISAAC_EYES, read at construction); a
        # client that sends nothing gets both, as before.
        os.environ["BH_ISAAC_EYES"] = str(header.get("eyes") or "both")
        if third:
            # Read by IsaacRenderer at construction, so it has to be set before the import
            # below rather than passed in.
            os.environ["SIM_RENDER_3RD_W"] = str(int(third[0]))
            os.environ["SIM_RENDER_3RD_H"] = str(int(third[1]))
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        sys.argv.extend(_isolated_kit_args(os.environ))

        # Importing isaac_renderer here confines _prepare_isaac_env() to the render
        # process. It scrubs MuJoCo's GL environment and may repin CUDA_VISIBLE_DEVICES.
        from behavior_humanoid.nodes import isaac_renderer as ir
        from behavior_humanoid.rollout.camera import FollowCamera
        from behavior_humanoid.g1 import ROOT_LINK

        self.root_link = ROOT_LINK
        rest = header.get("rest_poses") or {}
        _log(f"booting Kit: {len(scene_xml) / 1024:.0f} KB scene, res={width}x{height}")
        self.engine = ir.IsaacRenderer(
            res=(int(width), int(height)),
            scene_xml=scene_xml,
            dynamic_names=ir._dynamic_body_names(scene_xml),
            emit_third=self.emit_third,
            render_mode=ir._resolve_render_mode(),
            expects_rest=bool(rest),
            wrist_cameras=self.wrist,
            wrist_res=wrist_res if self.wrist else None,
        )
        if rest:
            self.engine.set_rest_poses(rest)
        # The first trial's texture sets (rollout_textures), or the scene's baked
        # bh_texture_sets marker when the client sends none. Every later trial's draw comes
        # with its reset, as teleop's rides each reset_event (see new_trial).
        sets = header.get("texture_sets")
        self.engine.apply_texture_sets(
            sets if sets is not None else ir.scene_texture_sets(ir.scene_root(scene_xml)))
        self.follow = FollowCamera(header.get("camera") or "follow")
        self._warm = self.WARMUP_PASSES
        if self.flow:
            self._start_trial_look()
        _log("Kit ready")
        return {
            "ok": True,
            "stereo_shape": [int(height), int(width) * 2, 3],
            "render_mode": ir._resolve_render_mode(),
        }

    def render(self, header: dict) -> tuple[dict, bytes]:
        import numpy as np

        if self.engine is None:
            raise RuntimeError("render before boot")
        links = header["links"]
        self.engine.write_pose(links, header["objs"])
        lights = header.get("lights")
        if lights:
            self.engine.update_lights(lights)
        if self.flow:
            # The patty's sear, every frame as the training replays applied it (an empty
            # dict leaves the materials alone).
            self.engine.update_appearance(header.get("appearance") or {})

        # Camera.update() reads the last render, so set the pose before rendering both views.
        want_third = bool(self.emit_third and header.get("want_third", True))
        cam3 = getattr(self.engine, "cam3", None) if want_third else None
        if cam3 is not None:
            torch = self.engine.torch
            eye, aim = self.follow.step(self._root_pose(links, np))
            cam3.set_world_poses_from_view(
                torch.tensor([[float(v) for v in eye]], device="cuda:0"),
                torch.tensor([[float(v) for v in aim]], device="cuda:0"))

        if self.flow:
            stereo = self._render_ego(header.get("burners") or {}, header.get("time"))
        else:
            for _ in range(1 + max(0, self._warm)):
                stereo = self.engine.render_stereo()
        self._warm = 0
        if stereo is None:
            raise RuntimeError("render_stereo returned None (no ZED cameras in the scene?)")
        stereo = np.ascontiguousarray(stereo, dtype=np.uint8)
        blob = stereo.tobytes()
        reply = {"ok": True, "stereo_shape": list(stereo.shape), "third_shape": None}

        if cam3 is not None:
            cam3.update(0.0)
            third = np.ascontiguousarray(
                cam3.data.output["rgb"][0].detach().cpu().numpy()[..., :3], dtype=np.uint8)
            reply["third_shape"] = list(third.shape)
            blob += third.tobytes()

        # After the third-person frame, so clients that ignore wrist_shapes are unaffected.
        if self.wrist and header.get("want_wrist", True):
            wrist = self.engine.render_wrist()
            if sorted(wrist) != ["left", "right"]:
                raise RuntimeError(f"render_wrist returned {sorted(wrist)}, expected left and right")
            reply["wrist_shapes"] = {}
            for side in ("left", "right"):
                frame = np.ascontiguousarray(wrist[side], dtype=np.uint8)
                reply["wrist_shapes"][side] = list(frame.shape)
                blob += frame.tobytes()
        return reply, blob

    def _root_pose(self, links: dict, np) -> "np.ndarray":
        """A 7-float [pos, quat_wxyz] for the follow camera, from the reported links.

        FollowCamera wants flat-103's first seven slots; taking them off ROOT_LINK's
        world pose avoids importing sim_1k_physics's packer here, which would drag
        MuJoCo and bhddl into an env that deliberately has neither.
        """
        state = (links or {}).get(self.root_link)
        if state is None:
            return np.zeros(7, dtype=np.float64)
        pose = np.zeros(7, dtype=np.float64)
        pose[0:3] = np.asarray(state["position"], dtype=np.float64)
        pose[3:7] = np.asarray(state["quaternion"], dtype=np.float64)
        return pose

    def _start_trial_look(self) -> None:
        """Reset flames, sear and the Flow clock between trials."""
        self._flow_max_dt = float(self.engine.reset_flow())
        self.engine.reset_appearance()
        self._flow_time = None
        self._flow_burners = {}

    def _render_ego(self, burners: dict, now):
        """The ego pair (left|right), the burner flames advanced by the simulated time since
        the previous frame.

        Hold the previous controls until the last solver step. Warm-up passes
        use a zero step so they do not advance the flames.
        """
        import math

        import numpy as np

        eyes = None
        for _ in range(max(0, self._warm)):
            eyes = self.engine.render_flow_frame(burners if self._flow_time is None else self._flow_burners, 0.0)
        if self._flow_time is None or now is None:
            dt = self.FIRST_FLOW_DT
        else:
            dt = max(0.0, float(now) - self._flow_time)
        if not math.isfinite(dt):
            raise ValueError(f"invalid simulated time {now!r} for the Flow step")
        steps = max(1, math.ceil(dt / self._flow_max_dt - 1e-9))
        for step in range(steps):
            last = step == steps - 1
            controls = burners if last or self._flow_time is None else self._flow_burners
            eyes = self.engine.render_flow_frame(controls, dt / steps)
        if now is not None:
            self._flow_time = float(now)
        self._flow_burners = burners
        return None if eyes is None else np.hstack(eyes)

    def reset_camera(self) -> None:
        """New trial: drop the follow camera's smoothing so it does not glide in from
        wherever the previous trial's last frame left it, and start the flames, the sear and
        the Flow clock afresh."""
        if self.follow is not None:
            self.follow = type(self.follow)(self.follow.mode)
        self._warm = self.WARMUP_PASSES
        if self.engine is not None and self.flow:
            self._start_trial_look()

    def new_trial(self, texture_sets=None) -> None:
        """New trial: restart the per-trial state (reset_camera) and re-skin the scene with
        the trial's texture sets in place, as the teleop renderer does on each reset_event.
        None leaves the textures as they are."""
        self.reset_camera()
        if self.engine is not None and texture_sets is not None:
            self.engine.apply_texture_sets(texture_sets)


def serve(socket_path: str) -> int:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(socket_path)
    _log(f"connected to {socket_path}")
    engine = _Engine()
    try:
        while True:
            try:
                header, _ = _recv(sock)
            except (ConnectionError, OSError) as exc:
                _log(f"client went away ({exc}); exiting")
                return 0
            op = header.get("op")
            try:
                if op == "boot":
                    _send(sock, engine.boot(header))
                elif op == "render":
                    reply, blob = engine.render(header)
                    _send(sock, reply, blob)
                elif op == "reset":
                    engine.new_trial(header.get("texture_sets"))
                    _send(sock, {"ok": True})
                elif op == "close":
                    _send(sock, {"ok": True})
                    _log("closed by client")
                    return 0
                else:
                    _send(sock, {"ok": False, "error": f"unknown op {op!r}"})
            except Exception as exc:  # noqa: BLE001 - the client needs the reason, not a hang
                _log(f"op {op!r} failed: {exc}")
                traceback.print_exc(file=sys.stderr)
                _send(sock, {"ok": False, "error": str(exc),
                             "traceback": traceback.format_exc()})
    finally:
        try:
            sock.close()
        except OSError:
            pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, help="unix socket the client is listening on")
    args = parser.parse_args(argv)
    return serve(args.socket)


if __name__ == "__main__":
    code = main()
    sys.stderr.flush()
    sys.stdout.flush()
    # A normal interpreter exit can leave Kit holding the GPU.
    os._exit(code)
