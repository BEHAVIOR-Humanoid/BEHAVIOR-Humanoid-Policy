"""Record every rollout trial as one ``rollout.npz``: the teleop episode schema plus what only a
rollout knows.

* ``env.step``: row k is the state before step k, the command step k executes, and the ``info``
  of that state (returned by step k-1; row 0's is empty, since nothing evaluates the reset state).
  A last row holds the final state and no command, so rows and policy-camera frames match one to
  one, as in teleop. ``t_state``, ``t_sim_action`` and ``t_img`` are simulated milliseconds
  (``env.data.time``), where teleop records wall-clock ones.
* ``env.get_obj_states`` through :class:`SharedObjectStates`, so the recorder and the Isaac
  renderer each see every part that moved although the env reports a moved part only once.
* the policy's ``select``, the evaluator's ``reset_trial_state`` and its renderers (policy
  images and video frames), for the policy step, the prompt and the timings.

Each trial gets ``trials/trial_<index>/`` with ``rollout.npz``, ``trial.json`` and the
evaluator's two videos, ``robot.mp4`` and ``third_person.mp4`` (:data:`VIDEO_FILES`). ``<index>``
is the trial's place in the whole evaluation, also in a ``scripts/parallel_rollout.py`` worker,
which passes its first trial's index in :data:`TRIAL_OFFSET_ENV`.

``rollout.npz`` holds:

* the teleop ``data.npz`` columns, from ``behavior_humanoid.recording.episode_io.episode_columns``, with
  ``meta_json.info.version = "rollout-1"`` and the trial's provenance under ``info.rollout``;
* the ``replay.npz`` columns (``episode_io.replay_columns``), each prefixed ``replay_``;
* the ``rollout_*`` columns listed in :data:`ROLLOUT_COLUMNS`, and once per second
  (:data:`KEYFRAME_TICKS`) the full MuJoCo state. Direct joint control stores the actual body
  command as ``rollout_body_target`` instead of ``rollout_sonic_target``, omits the latent column,
  and leaves the SONIC timing slot at zero.

A trial is restored to tick t by replay: set the recorded ``BH_*`` environment, build the env as
the evaluator does (``seed_everything(args.seed)``, then ``BHDDLEnv(**_environment_kwargs(args))``),
``reset_trial_state`` it with the trial's ``seed`` (which also runs the pre-trial settle,
``rollout_settle``; the first keyframe is the settled state), ``mj_setState`` the first keyframe, and step it
with the recorded body targets and hand and neck commands. On serve_dish this reproduces every
keyframe bit for bit; ``info.rollout.scene`` checks the build. The first keyframe carries what a
reset leaves from the trials before it in the process: the clock, the solver's warm start and the
controls. The first step overwrites the controls, and without that keyframe the replay matched
every later keyframe apart from the clock.

``trial.json`` beside it holds the evaluator's result row and the provenance. A trial that raises
is recorded up to the exception, written with its traceback, and returned as a ``CRASHED`` row,
which the evaluator's metrics count apart from the attempts. With ``<--out>/resume_requested.json``
(``slurm/sbatch_rollout.sh`` ``RESUME=1``) a trial that finished in an earlier run into the same
directory is kept as it was, so only the crashed and missing ones run again.

A trial records the BHDDL problem it ran (``provenance.bhddl_problem``, the evaluator's
``--bhddl-problem``; a record without one ran problem 0). An evaluation refuses an output
directory holding trials of another problem, resumed or not (:func:`_check_problem`).
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from ..checkpoint import run_layout
from ..checkpoint.run_layout import CRASHED, RESUME_FILE, TRIAL_OFFSET_ENV, custom_identity
from ..paths import REPO_ROOT
from .settle import bind_settle

SCHEMA_VERSION = 1
RECORDER_VERSION = "rollout-1"
TRIALS_DIR = "trials"
ROLLOUT_FILE = "rollout.npz"
TRIAL_FILE = "trial.json"
#: A trial directory's videos, by the evaluator's view name.
VIDEO_FILES = {"robot": "robot.mp4", "third_person": "third_person.mp4"}
#: Provenance a kept trial must share with the run resuming it. The commits may differ: a rerun
#: after a fix is the point. Paths and devices in the environment may differ between nodes.
#: ``settle_ticks`` too (rollout_settle): records from before it existed (2026-11-13) have none,
#: so a run is not resumed into an output directory whose trials started unsettled.
#: ``texture_sets`` records each trial's draw or the process draw with BHP_TRIAL_TEXTURES=0.
#: ``settle_render_ticks`` and the physics solver are compared too, normalized (_finished):
#: records from before 2026-11-22 have neither, which means 0 rendered settle ticks and PGS.
#: ``bhddl_problem`` and ``args`` are compared normalized as well (_same): records from before the
#: evaluator's ``--bhddl-problem`` (simulator 47fedff, 2026-11-26) have neither the key nor the
#: argument, which means problem 0.
SAME_TRIAL = ("task", "trial_index", "seed", "max_ticks", "checkpoint", "renderer", "args", "scene",
              "settle_ticks", "eyes", "texture_sets", "bhddl_problem", "custom")
KEYFRAME_TICKS = 50
MAX_CONSECUTIVE_FAILURES = 3
REPLAY_PREFIX = "replay_"
#: ``rollout_policy_step``: the action was held from an earlier tick, taken from the current
#: chunk, or produced by a new inference.
POLICY_HELD, POLICY_QUEUED, POLICY_INFERRED = 0, 1, 2
#: ``rollout_link_pose`` rows, in this order.
LINKS = ("pelvis", "head_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
#: The hand roots: a contact with one of their descendants is that hand's.
HAND_ROOTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
#: Robot links whose contact with the floor is walking, not a collision.
FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")
#: ``rollout_time_ms`` columns.
TIMINGS = ("policy", "render", "sonic", "step")
ROLLOUT_COLUMNS = {
    "rollout_sonic_target": "[N,29] f32: the body PD target env.step received (SONIC's output)",
    "rollout_policy_step": "[N] i1: POLICY_HELD, POLICY_QUEUED or POLICY_INFERRED",
    "rollout_prompt_index": "[N] i2: row of info.rollout.prompts, -1 for none (or a backend without one)",
    "rollout_contact_robot_env": "[N] u2: robot contacts with anything else, the feet's excluded",
    "rollout_contact_hand": "[N,2] i2: the object_names index each hand touches, -1 for none",
    "rollout_hand_force": "[N,2] f32: each hand's total normal contact force (N)",
    "rollout_link_pose": "[N,4,7] f32: LINKS' world position and quaternion (wxyz)",
    "rollout_time_ms": "[N,4] f32: TIMINGS' wall time on the tick that ends in step k (render "
                       "includes that row's video frames); the last row is 0",
    "rollout_kf_tick": "[K] i4: the row of each keyframe, every KEYFRAME_TICKS rows",
    "rollout_kf_physics": "[K,S] f64: mj_getState(mjSTATE_INTEGRATION) at that row",
}


class SharedObjectStates:
    """``env.get_obj_states()`` shared by several readers.

    The env reports a part only in the first call after it moved (the renderer's delta stream),
    so a second independent caller would consume moves the first never sees. Every call here
    reads the env, and the reader gets the current roots plus every part reported since its own
    previous read, whichever reader's call reported it. The env's own delta check is untouched.
    """

    def __init__(self, read, readers: tuple[str, ...]):
        self._read = read
        self._pending: dict[str, dict[str, dict]] = {reader: {} for reader in readers}

    def __call__(self, reader: str) -> dict:
        states = self._read()
        for name, entry in states.items():
            if "parts" in entry:
                for pending in self._pending.values():
                    pending.setdefault(name, {}).update(entry["parts"])
        pending = self._pending[reader]
        out = {}
        for name, entry in states.items():
            entry = {k: v for k, v in entry.items() if k != "parts"}
            if name in pending:
                entry["parts"] = pending.pop(name)
            out[name] = entry
        return out


class ObjectTable:
    """The recorded ``state_objects`` per row: every part's last reported pose, with an entry
    reused from the previous row when nothing in it changed, so memory grows with motion.

    Teleop's ``recording_sync.SnapshotBuilder.merge_objects`` builds the same cumulative table, but
    copies every entry every row (too much for a 10k-row rollout held in memory) and forgets the
    parts of a body while it is hidden, which the env does not report again when it reappears.
    """

    def __init__(self):
        self._entries: dict[str, dict] = {}

    def __contains__(self, name) -> bool:
        return name in self._entries

    def update(self, states: dict) -> dict:
        row = {}
        for name, entry in states.items():
            previous = self._entries.get(name)
            parts = entry.get("parts")
            if previous is not None and "parts" in previous:
                parts = {**previous["parts"], **parts} if parts else previous["parts"]
            merged = {k: v for k, v in entry.items() if k != "parts"}
            if parts:
                merged["parts"] = parts
            if previous is not None and previous == merged:
                merged = previous
            self._entries[name] = merged
            row[name] = merged
        return row


class TrialRecorder:
    """The rows of one trial, and its ``rollout.npz`` and ``trial.json``."""

    def __init__(self, trial_dir: Path, module, env, policy, provenance: dict):
        import mujoco
        from behavior_humanoid.recording import episode_io

        self._episode_io = episode_io
        self.dir = Path(trial_dir)
        self._module = module
        self._env = env
        self._policy = policy
        self._mujoco = mujoco
        self._spec = mujoco.mjtState.mjSTATE_INTEGRATION  # everything mj_step reads, warm start too
        self.provenance = provenance
        self.frames: list[dict] = []
        self._objects = ObjectTable()
        self._prompts: list[str] = []
        self._info: dict = {}
        self._joint = provenance.get("body_control") == "joint"
        self._body_key = "rollout_body_target" if self._joint else "rollout_sonic_target"
        self._columns: dict[str, list] = {
            self._body_key if name == "rollout_sonic_target" else name: [] for name in ROLLOUT_COLUMNS
        }
        self._tokens = None if self._joint else np.zeros(64, dtype=np.float32)
        self._policy_step = POLICY_HELD
        self._prompt = -1
        self._selects = self._fresh = 0
        self._started = time.perf_counter()
        self._times = dict.fromkeys(TIMINGS, 0.0)
        self._timing = False
        self._mark = time.perf_counter()
        self._bodies = None

    @contextlib.contextmanager
    def timing(self, kind: str):
        """Add the block's wall time to ``kind``. A timed block inside another one counts only
        in the outer (MuJoCo's ``render_policy_images`` calls ``render_left_policy_image``)."""
        if self._timing:
            yield
            return
        self._timing = True
        started = time.perf_counter()
        try:
            yield
        finally:
            self._timing = False
            self._mark = time.perf_counter()
            self._times[kind] += (self._mark - started) * 1e3

    def restart_clock(self) -> None:
        """Start SONIC's time after the reset, so the first row does not count the reset."""
        self._mark = time.perf_counter()

    def selected(self, action, fresh: bool) -> None:
        if not self._joint:
            latent, *_ = self._module.split_policy_action(action)
            self._tokens = np.array(latent, dtype=np.float32)
        self._policy_step = POLICY_INFERRED if fresh else POLICY_QUEUED
        self._prompt = self._prompt_index(getattr(self._policy, "prompt", None))
        self._selects += 1
        self._fresh += bool(fresh)

    def before_step(self, objects: dict, body_target, left_hand, right_hand, neck) -> None:
        # SONIC runs between the policy (or the last render) and env.step.
        if not self._joint:
            self._times["sonic"] += (time.perf_counter() - self._mark) * 1e3
        self._row(objects, body_target=body_target, left_hand=left_hand, right_hand=right_hand, neck=neck)

    def after_step(self, info) -> None:
        self._columns["rollout_time_ms"].append([self._times[name] for name in TIMINGS])
        self._times = dict.fromkeys(TIMINGS, 0.0)
        self._info = dict(info or {})
        self._policy_step = POLICY_HELD

    def _row(self, objects: dict, *, body_target=None, left_hand=None, right_hand=None, neck=None) -> None:
        index = len(self.frames)
        state = self._env.get_pos()
        flat = np.concatenate([np.asarray(state[name], dtype=np.float64).reshape(-1)
                               for name, _ in self._module.STATE_LAYOUT])
        frame = {name: flat[a:b] for name, (a, b) in self._episode_io.STATE_SLICES.items()}
        millis = int(round(float(self._env.data.time) * 1e3))
        frame.update(
            idx=index, t_state=millis, t_sim_action=millis, t_img=millis,
            state_objects=self._objects.update(objects), info=self._info,
            rgb_fresh=self._policy_step != POLICY_HELD, teleop_state="policy",
        )
        if body_target is not None:
            # A controller may reuse its command buffers on the next tick.
            frame.update(sim_action_hand_left=np.array(left_hand), sim_action_hand_right=np.array(right_hand),
                         sim_action_neck=np.array(neck))
            if self._tokens is not None:
                frame["policy_encoder_tokens"] = self._tokens
        self.frames.append(frame)
        columns = self._columns
        columns[self._body_key].append(np.zeros(29, np.float32) if body_target is None
                                       else np.array(body_target, np.float32))
        columns["rollout_policy_step"].append(self._policy_step if body_target is not None else POLICY_HELD)
        columns["rollout_prompt_index"].append(self._prompt)
        contacts = self._contacts()
        columns["rollout_contact_robot_env"].append(contacts[0])
        columns["rollout_contact_hand"].append(contacts[1])
        columns["rollout_hand_force"].append(contacts[2])
        bodies = self._body_ids()
        data = self._env.data
        columns["rollout_link_pose"].append(np.concatenate(
            [data.xpos[bodies["links"]], data.xquat[bodies["links"]]], axis=1))
        if index % KEYFRAME_TICKS == 0:
            physics = np.empty(self._mujoco.mj_stateSize(self._env.model, self._spec))
            self._mujoco.mj_getState(self._env.model, data, physics, self._spec)
            columns["rollout_kf_tick"].append(index)
            columns["rollout_kf_physics"].append(physics)

    def _prompt_index(self, prompt) -> int:
        if not prompt:
            return -1
        prompt = str(prompt)
        if prompt not in self._prompts:
            self._prompts.append(prompt)
        return self._prompts.index(prompt)

    def _body_ids(self) -> dict:
        """Robot, hand, foot and link body ids of this trial's scene, and each body's object."""
        if self._bodies is not None:
            return self._bodies
        mujoco, model = self._mujoco, self._env.model

        def body(name: str) -> int:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ValueError(f"rollout recording: the scene has no robot body {name!r}")
            return bid

        robot = np.zeros(model.nbody, dtype=bool)
        robot[[body(name) for name in self._env.get_robot_link_poses()]] = True
        hand = np.full(model.nbody, -1, dtype=np.int8)
        for side, root in enumerate(HAND_ROOTS):
            hand[body(root)] = side
        for bid in range(1, model.nbody):
            if hand[bid] < 0 and hand[model.body_parentid[bid]] >= 0:
                hand[bid] = hand[model.body_parentid[bid]]
        self._bodies = {
            "robot": robot, "hand": hand,
            "feet": np.isin(np.arange(model.nbody), [body(name) for name in FOOT_LINKS]),
            "links": np.array([body(name) for name in LINKS]),
        }
        return self._bodies

    def _contacts(self) -> tuple[int, list[str | None], list[float]]:
        """Robot-environment contact count, and each hand's touched body name and normal force."""
        model, data = self._env.model, self._env.data
        bodies = self._body_ids()
        touched: list[str | None] = [None, None]
        force = [0.0, 0.0]
        robot_env = 0
        if data.ncon:
            geoms = np.asarray(data.contact.geom[: data.ncon])
            pair = model.geom_bodyid[geoms]
            robot = bodies["robot"][pair]
            mixed = robot[:, 0] != robot[:, 1]
            robot_side = np.where(robot[:, 0], pair[:, 0], pair[:, 1])
            other_side = np.where(robot[:, 0], pair[:, 1], pair[:, 0])
            robot_env = int(np.count_nonzero(mixed & ~bodies["feet"][robot_side]))
            wrench = np.zeros(6)
            for i in np.flatnonzero(mixed & (bodies["hand"][robot_side] >= 0)):
                side = int(bodies["hand"][robot_side[i]])
                self._mujoco.mj_contactForce(model, data, int(i), wrench)
                force[side] += abs(float(wrench[0]))
                touched[side] = touched[side] or self._object_of(int(other_side[i]))
        return robot_env, touched, force

    def _object_of(self, body_id: int) -> str | None:
        """The recorded object a body belongs to: itself or its nearest named ancestor."""
        model = self._env.model
        while body_id > 0:
            name = self._mujoco.mj_id2name(model, self._mujoco.mjtObj.mjOBJ_BODY, body_id)
            if name in self._objects:
                return name
            body_id = int(model.body_parentid[body_id])
        return None

    def finish(self, objects: dict) -> None:
        """Append the last row: the state the trial ended in, with no command."""
        self._row(objects)

    def write(self, result: dict, error: str | None = None) -> dict:
        """Write rollout.npz and trial.json; return the trial's ``recording`` entry."""
        episode_io = self._episode_io
        info = {
            "version": RECORDER_VERSION,
            "task_name": self.provenance["task"],
            "encoder_mode": "joint" if self._joint else "latent",
            "rollout": {**self.provenance, "schema": SCHEMA_VERSION, "prompts": self._prompts,
                        "keyframe_ticks": KEYFRAME_TICKS, "links": list(LINKS), "timings": list(TIMINGS),
                        "physics_state": "mjSTATE_INTEGRATION",
                        "time_base": "simulated_ms"},
        }
        columns = episode_io.episode_columns(info, "", self.frames)
        names = json.loads(str(columns["meta_json"]))["object_names"]
        columns.update({REPLAY_PREFIX + k: v for k, v in (episode_io.replay_columns(self.frames) or {}).items()})
        columns.update(self._rollout_columns(names))
        self.dir.mkdir(parents=True, exist_ok=True)
        _savez_atomic(self.dir / ROLLOUT_FILE, columns)
        entry = {"path": f"{TRIALS_DIR}/{self.dir.name}", "rows": len(self.frames)}
        trial = {"result": result, "error": error, "provenance": self.provenance, "recording": entry}
        # Atomic like rollout.npz, and written after it: a trial.json is a complete record.
        tmp = self.dir / f".{TRIAL_FILE}.tmp"
        tmp.write_text(json.dumps(trial, indent=2, default=str) + "\n")
        tmp.replace(self.dir / TRIAL_FILE)
        return entry

    def _rollout_columns(self, object_names: list[str]) -> dict[str, np.ndarray]:
        columns = self._columns
        rows = len(self.frames)
        timings = columns["rollout_time_ms"] + [[0.0] * len(TIMINGS)] * (rows - len(columns["rollout_time_ms"]))
        index = {name: i for i, name in enumerate(object_names)}
        return {
            self._body_key: np.asarray(columns[self._body_key], np.float32),
            "rollout_policy_step": np.asarray(columns["rollout_policy_step"], np.int8),
            "rollout_prompt_index": np.asarray(columns["rollout_prompt_index"], np.int16),
            "rollout_contact_robot_env": np.asarray(columns["rollout_contact_robot_env"], np.uint16),
            "rollout_contact_hand": np.asarray([[index.get(n, -1) if n else -1 for n in pair]
                                                for pair in columns["rollout_contact_hand"]], np.int16),
            "rollout_hand_force": np.asarray(columns["rollout_hand_force"], np.float32),
            "rollout_link_pose": np.asarray(columns["rollout_link_pose"], np.float32),
            "rollout_time_ms": np.asarray(timings, np.float32),
            "rollout_kf_tick": np.asarray(columns["rollout_kf_tick"], np.int32),
            "rollout_kf_physics": np.asarray(columns["rollout_kf_physics"], np.float64),
        }

    def failure(self, kwargs: dict, error: str) -> dict:
        """The evaluator's result row for a trial that raised, after :meth:`finish`."""
        ticks = len(self._columns["rollout_time_ms"])  # completed env.step calls
        infos = [frame["info"] for frame in self.frames[1:]] or [{}]
        stages = [int(info.get("stage", 0) or 0) for info in infos]
        progress = [float(info.get("progress", 0.0) or 0.0) for info in infos]
        total = goal_hold = None
        with contextlib.suppress(Exception):
            total = int(self._module.total_stage_count(self._env))
        with contextlib.suppress(Exception):
            goal_hold = float(self._module.goal_hold_seconds_from_env(self._env))
        return {
            "episode": f"{kwargs['task_name']}/trial_{kwargs['trial_index']:04d}",
            "task": kwargs["task_name"], "trial_index": int(kwargs["trial_index"]),
            "seed": int(kwargs["seed"]), "success": False, "success_rate": 0.0,
            "termination_reason": CRASHED, "error": error, "ticks": ticks,
            "simulated_seconds": (self.frames[-1]["t_state"] - self.frames[0]["t_state"]) / 1e3,
            "wall_seconds": time.perf_counter() - self._started,
            "policy_updates": self._selects, "fresh_policy_chunks": self._fresh, "sonic_updates": 0 if self._joint else ticks,
            "final_stage": stages[-1], "max_stage": max(stages), "total_stages": total or 1,
            "final_progress": progress[-1], "max_progress": max(progress),
            "final_goal_success_raw": bool(infos[-1].get("goal_success_raw", False)),
            "goal_hold_required_seconds": goal_hold, "videos": None,
        }


def _savez_atomic(path: Path, columns: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **columns)
    tmp.replace(path)


#: Environment variables that are settings, not secrets: every ``BH_*`` but these.
_SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD")


def _provenance(module, cli, env, policy, trial: dict, offset: int, custom=None) -> dict:
    """What a trial ran, and everything a replay needs to rebuild it. ``trial_index`` is the
    evaluation-wide index; a parallel worker's own numbering is under ``worker``."""
    import mujoco
    from behavior_humanoid.g1 import ROBOT_VARIANT_KEY, WRIST_CAMERA_KEY

    model = env.model

    def text(name: str) -> str | None:
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, name)
        if tid < 0:
            return None
        start = model.text_adr[tid]
        return bytes(model.text_data[start:start + model.text_size[tid]]).rstrip(b"\0").decode()

    bhddl = sys.modules.get("bhddl")
    worker = {"worker": {"offset": offset, "trial_index": int(trial["trial_index"])}} if offset else {}
    return {
        "task": trial["task_name"], "trial_index": offset + int(trial["trial_index"]), **worker,
        "seed": int(trial["seed"]),
        "max_ticks": int(trial["max_ticks"]), "checkpoint": str(cli.checkpoint),
        "policy": getattr(policy, "description", type(policy).__name__),
        "renderer": "isaac",
        # Control ticks SONIC stood the robot before the first row (rollout_settle).
        "settle_ticks": int(getattr(module, "SETTLE_TICKS", 0) or 0),
        # Of those, the last ones the renderer drew before the first observation (rollout_settle).
        "settle_render_ticks": _module_settle_render_ticks(module),
        **({"custom": custom} if custom else {}),
        "body_control": custom["space"] if custom else run_layout.body_control(os.environ.get("BODY_CONTROL")),
        # The Isaac ego eyes rendered ("both": the replays' tiled path; "left": one camera).
        "eyes": getattr(module, "ISAAC_EYES", None),
        # The Isaac ego camera: per-eye size and any fovy set (policy_eval_isaac's choice).
        "ego_render": getattr(module, "ISAAC_EGO_RENDER", None),
        "texture_sets": _texture_sets(module, int(trial["seed"])),
        # Which problem<N>.bhddl of the task the simulator ran (--bhddl-problem; 0 without it).
        "bhddl_problem": _cli_problem(cli),
        # Catalog symbols renamed by the problem, {} for none, None when not compared.
        **_goal_map(env, trial["task_name"]),
        "git": {"policy": _git(REPO_ROOT), "simulator": _git(Path(module.__file__).resolve().parent),
                # bhddl can be a namespace package (no __file__); __path__ names its checkout either way.
                "bhddl": _git(Path(next(iter(bhddl.__path__))).resolve()) if bhddl is not None else None},
        # The evaluator's arguments: args.seed seeds the env's construction, `seed` its reset.
        "args": json.loads(json.dumps(vars(cli), default=str)),
        "environment": {k: v for k, v in sorted(os.environ.items())
                        if k.startswith("BH_") and not any(word in k for word in _SECRET_WORDS)},
        "scene": {"nq": int(model.nq), "nv": int(model.nv), "nbody": int(model.nbody), "ngeom": int(model.ngeom),
                  "wrist_camera": text(WRIST_CAMERA_KEY), "robot_variant": text(ROBOT_VARIANT_KEY)},
    }


def _goal_map(env, task: str) -> dict:
    """``{"goal_map": ...}``: the symbols of this repo's packaged catalog for ``task`` that the
    simulator's parsed problem renames (``language.rollout.goal_map``, identity entries left
    out), recorded for every trial, the prompt fixed or not. None when there is nothing to compare
    (no catalog, no parsed problem). Whatever goes wrong here (a goal that does not unify, one that
    is not JSON) is recorded beside it as ``goal_map_error``, never raised: it runs outside the
    trial's own error handling, and a fixed-prompt rollout does not depend on it."""
    from ..language.stage_language import DEFAULT_CATALOG_ROOT
    from ..language.rollout import goal_map, renamed

    try:
        path = DEFAULT_CATALOG_ROOT / task / "language.json"
        if not path.is_file():
            return {"goal_map": None}
        mapping = goal_map(env, _packaged_goal(path), "this repo's packaged catalog")
        return {"goal_map": None if mapping is None else renamed(mapping)}
    except Exception as error:  # noqa: BLE001 - provenance only; recorded, never raised
        return {"goal_map": None, "goal_map_error": f"{type(error).__name__}: {error}"}


@functools.lru_cache(maxsize=None)
def _packaged_goal_text(path: Path) -> str:
    return path.read_text()


def _packaged_goal(path: Path) -> dict:
    """The parts of a packaged catalog ``goal_map`` reads."""
    catalog = json.loads(_packaged_goal_text(path))
    return {key: catalog.get(key) for key in ("task_name", "goal_expression", "source")}


def _texture_sets(module, seed: int) -> dict | None:
    """The texture sets the Isaac evaluator gives the trial seeded ``seed``
    (policy_eval_isaac sets ``ISAAC_TRIAL_TEXTURES``), or None when it draws none."""
    draw = getattr(module, "ISAAC_TRIAL_TEXTURES", None)
    return dict(draw(seed)) if callable(draw) else None


@functools.lru_cache(maxsize=None)
def _git(path: Path) -> dict | None:
    """The checkout holding ``path``: its commit, and whether tracked files differ from it.

    The checkouts belong to whichever account installed them, and the accounts sharing a run
    roll it out from the same ones, so git's ownership check would refuse every other account
    ("dubious ownership") and record no commit. ``safe.directory=*`` lifts that check for
    these two read-only calls alone. It trusts nothing new: ``path`` is a checkout this job
    already runs code from."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(path), *args],
                              capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()

    with contextlib.suppress(OSError, subprocess.SubprocessError):
        return {"commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    return None


def _cli_problem(args) -> int:
    """The BHDDL problem the evaluator runs: its ``--bhddl-problem``, 0 for an evaluator without one."""
    return int(getattr(args, "bhddl_problem", 0) or 0)


def _same(key: str, recorded: dict, current: dict) -> bool:
    """Whether a kept trial's provenance ``key`` matches this run's. A record from before the
    evaluator had ``--bhddl-problem`` ran problem 0, in its ``bhddl_problem`` and in its ``args``."""
    if key == "bhddl_problem":
        return run_layout.recorded_problem(recorded) == run_layout.recorded_problem(current)
    if key == "args" and isinstance(recorded.get(key), dict) and isinstance(current.get(key), dict):
        return {"bhddl_problem": 0, **recorded[key]} == {"bhddl_problem": 0, **current[key]}
    return recorded.get(key) == current.get(key)


def _resume_requested(args) -> bool:
    """Whether ``<--out>/resume_requested.json`` asks this evaluation to keep finished trials.
    A request for different flags is refused, not ignored; one without ``--bhddl-problem`` asks
    for problem 0."""
    marker = Path(args.out).expanduser() / RESUME_FILE
    if not marker.exists():
        return False
    intent = json.loads(marker.read_text())
    asked = (int(intent["--n-tries"]), int(intent["--seed"]), Path(intent["--checkpoint"]).expanduser(),
             str(intent["--bhddl-activity"]), int(intent.get("--bhddl-problem") or 0))
    given = (int(args.n_tries), int(args.seed), Path(args.checkpoint).expanduser(), str(args.bhddl_activity),
             _cli_problem(args))
    if asked != given:
        raise ValueError(f"{marker} asks to resume (n_tries, seed, checkpoint, activity, problem) = {asked}, "
                         f"but the evaluator was started with {given}")
    return True


def _check_problem(trials, problem: int) -> None:
    for path, recorded in run_layout.recorded_values(trials, run_layout.recorded_problem):
        if recorded != problem:
            raise ValueError(f"{path.parent} ran BHDDL problem {recorded}, but this evaluation runs problem "
                             f"{problem}. Give each problem its own output directory")


def _finished(trial_dir: Path, provenance: dict) -> dict | None:
    """The result row of a trial that finished in an earlier run, or None to run it."""
    path = trial_dir / TRIAL_FILE
    if not path.exists() or not (trial_dir / ROLLOUT_FILE).exists():
        return None
    trial = json.loads(path.read_text())
    if trial["error"] is not None or trial["result"]["termination_reason"] == CRASHED:
        return None
    saved = trial["provenance"]
    differ = [key for key in SAME_TRIAL if not _same(key, saved, provenance)]
    if run_layout.recorded_solver(saved) != run_layout.recorded_solver(provenance):
        differ.append("physics solver (BH_PHYSICS_SOLVER)")
    if run_layout.rendered_ticks(saved) != run_layout.rendered_ticks(provenance):
        differ.append("settle_render_ticks")
    if run_layout.body_control(saved.get("body_control")) != run_layout.body_control(provenance.get("body_control")):
        differ.append("body_control (BODY_CONTROL)")
    if differ:
        raise ValueError(f"{trial_dir} was recorded with a different {', '.join(differ)}; "
                         "resume only the run that wrote it, or use a new output directory")
    return {**trial["result"], "recording": trial["recording"]}


def _module_settle_render_ticks(module) -> int:
    """The settle ticks the renderer draws before a trial's first observation: none without
    the evaluator's SETTLE_RENDER hook (MuJoCo) or a settle, else the last SETTLE_RENDER_TICKS."""
    if getattr(module, "SETTLE_RENDER", None) is None:
        return 0
    return min(int(getattr(module, "SETTLE_TICKS", 0) or 0), int(getattr(module, "SETTLE_RENDER_TICKS", 0) or 0))


def _check_textures_resumable(trials, draw) -> None:
    """The same refusal, before any trial reruns, for a trial whose recorded texture sets are not
    the ones this run would give it (``draw``: seed -> sets, policy_eval_isaac's
    ISAAC_TRIAL_TEXTURES; a trial's look depends on its seed alone). A run that draws per trial
    differs on every pre-2026-11-20 trial but trial 0; BHP_TRIAL_TEXTURES=0 matches them."""
    if draw is None:
        return
    for path, provenance in trials.items():
        try:
            recorded, expected = provenance.get("texture_sets"), dict(draw(int(provenance["seed"])))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # unreadable: the per-trial check rejects it with its own message
        if recorded is None:
            raise ValueError(f"{path.parent} has no recorded texture sets. Use a new output directory")
        if recorded != expected:
            raise ValueError(f"{path.parent} was recorded with other texture sets than this run gives it. "
                             "For runs before per-trial textures, set BHP_TRIAL_TEXTURES=0 "
                             "or use a new output directory")


@contextlib.contextmanager
def _patched(target, name: str, replacement):
    """Set ``target.name`` for the block. A method that came from the class is deleted again,
    not pinned as an instance attribute; a later rebinding by someone else is left alone."""
    own = name in vars(target)
    original = getattr(target, name)
    setattr(target, name, replacement)
    try:
        yield
    finally:
        if getattr(target, name) is replacement:
            if own:
                setattr(target, name, original)
            else:
                delattr(target, name)


def _stops_evaluation(error: BaseException) -> bool:
    from ..language.stage_language import StageLanguageError
    return isinstance(error, StageLanguageError)


def bind_recording(module) -> None:
    """Record every trial of the simulator evaluator ``module`` under ``<--out>/trials/``."""
    run_trial = getattr(module, "run_trial", None)
    parse_args = getattr(module, "parse_args", None)
    if run_trial is None or parse_args is None or getattr(run_trial, "_recording_bound", False):
        return
    # Every backend binds the recorder, so the settle before each trial's first observation
    # is bound here too; the recorder keeps its ticks out of the rows (recorded_reset).
    bind_settle(module)
    state = {"args": None, "resume": False, "failures": 0}

    @functools.wraps(parse_args)
    def capture_args(*args, **kwargs):
        cli = parse_args(*args, **kwargs)
        state["args"] = cli
        state["custom"] = custom_identity(cli.checkpoint, os.environ)
        state["resume"] = _resume_requested(cli)
        trials = run_layout.read_trials(cli.out)
        _check_problem(trials, _cli_problem(cli))
        if state["resume"]:
            rendered = _module_settle_render_ticks(module)
            run_layout.check_dynamics(trials, int(module.SETTLE_TICKS or 0), rendered, os.environ)
            _check_textures_resumable(trials, getattr(module, "ISAAC_TRIAL_TEXTURES", None))
            controller = run_layout.body_control(os.environ.get("BODY_CONTROL"))
            for path, recorded in run_layout.recorded_values(trials, run_layout.recorded_controller):
                run_layout.check_controller(path, recorded, controller, state["custom"])
        return cli

    @functools.wraps(run_trial)
    def trial(env, high_level_policy, *args, **kwargs):
        cli = state["args"]
        if cli is None:
            raise RuntimeError("rollout recording needs the evaluator's arguments; call main(), "
                               "which parses them through module.parse_args")
        offset = int(os.environ.get(TRIAL_OFFSET_ENV) or 0)
        trial_dir = Path(cli.out) / TRIALS_DIR / f"trial_{offset + int(kwargs['trial_index']):04d}"
        provenance = _provenance(module, cli, env, high_level_policy, kwargs, offset, state["custom"])
        kept = _finished(trial_dir, provenance) if state["resume"] else None
        if kept is not None:
            state["failures"] = 0  # a finished trial ends a run of crashes, kept or not
            print(f"[rollout_recording] trial {kwargs['trial_index']} finished in an earlier run; kept", flush=True)
            return kept
        if kwargs.get("video_paths") is not None:
            # The evaluator's (robot, third person) videos go with the trial's record.
            kwargs["video_paths"] = (trial_dir / VIDEO_FILES["robot"], trial_dir / VIDEO_FILES["third_person"])
        recorder = TrialRecorder(trial_dir, module, env, high_level_policy, provenance)
        objects = SharedObjectStates(env.get_obj_states, ("renderer", "recorder"))
        step = env.step
        select = high_level_policy.select
        reset_trial_state = module.reset_trial_state

        def recorded_get_obj_states():
            return objects("renderer")

        def recorded_step(body_target, left_hand, right_hand, neck):
            recorder.before_step(objects("recorder"), body_target, left_hand, right_hand, neck)
            with recorder.timing("step"):
                result = step(body_target, left_hand, right_hand, neck)
            recorder.after_step(result[1])
            return result

        def recorded_select(*a, **k):
            with recorder.timing("policy"):
                action, fresh = select(*a, **k)
            # A runtime may return no action when ending its trial at this state.
            # There is no executed command to record on that terminal decision.
            if action is not None:
                recorder.selected(action, fresh)
            return action, fresh

        @functools.wraps(reset_trial_state)
        def recorded_reset(*a, **k):
            # What the reset itself steps (rollout_settle: SONIC standing the robot before the
            # first observation) is not part of the trial: no rows, no timings.
            with _patched(env, "step", step):
                reset_trial_state(*a, **k)
            recorder.restart_clock()

        def timed(render):
            @functools.wraps(render)
            def wrapper(*a, **k):
                with recorder.timing("render"):
                    return render(*a, **k)
            return wrapper

        error = None
        with contextlib.ExitStack() as patches:
            patches.enter_context(_patched(env, "get_obj_states", recorded_get_obj_states))
            patches.enter_context(_patched(env, "step", recorded_step))
            patches.enter_context(_patched(high_level_policy, "select", recorded_select))
            patches.enter_context(_patched(module, "reset_trial_state", recorded_reset))
            for name in ("render_left_policy_image", "render_policy_images", "render_inference_video_frames"):
                patches.enter_context(_patched(module, name, timed(getattr(module, name))))
            try:
                result = run_trial(env, high_level_policy, *args, **kwargs)
            except Exception as exc:
                error = exc
        if error is None:
            state["failures"] = 0
            recorder.finish(objects("recorder"))
            result["recording"] = recorder.write(result)
            return result

        state["failures"] += 1
        summary = traceback.format_exception_only(type(error), error)[-1].strip()
        failed = None
        try:
            recorder.finish(objects("recorder"))
            failed = recorder.failure(kwargs, summary)
            failed["recording"] = recorder.write(
                failed, "".join(traceback.format_exception(type(error), error, error.__traceback__)))
        except Exception:
            print(f"[rollout_recording] trial {kwargs['trial_index']} raised ({summary}) and could not be "
                  f"recorded:\n{traceback.format_exc()}", flush=True)
            failed = None
        # Raised here, outside any handler, the trial's own exception keeps its traceback and context.
        if failed is not None and _stops_evaluation(error):
            print(f"[rollout_recording] trial {kwargs['trial_index']}: evaluation stopped by a language "
                  f"error (recorded; a resume reruns this seed and stops again until it is fixed): {summary}",
                  flush=True)
            raise error
        if failed is None or state["failures"] >= MAX_CONSECUTIVE_FAILURES:
            raise error
        print(f"[rollout_recording] trial {kwargs['trial_index']} crashed ({state['failures']} in a row); "
              f"recorded, not counted as an attempt, rerun with RESUME=1: {summary}", flush=True)
        return failed

    trial._recording_bound = True
    module.parse_args = capture_args
    module.run_trial = trial
