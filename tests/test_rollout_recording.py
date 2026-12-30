"""rollout_recording: one rollout.npz per trial, driven through the simulator's real run_trial."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "src"), *sys.path]):
    from behavior_humanoid_policy.rollout import recording as rr


# A robot (pelvis, head, wrists with a palm under the left one, feet on the floor), a free cup the
# left palm touches for TOUCH ticks, and a cabinet whose door part swings during DOOR ticks.
SCENE = """
<mujoco>
  <option timestep="0.02"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="pelvis" pos="0 0 0.599">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="head_link" pos="0 0 0.3"><geom type="sphere" size="0.05"/></body>
      <body name="left_wrist_yaw_link" pos="0.3 0.2 0">
        <geom type="sphere" size="0.03"/>
        <body name="left_hand_palm_link" pos="0.05 0 0"><geom type="sphere" size="0.03"/></body>
      </body>
      <body name="right_wrist_yaw_link" pos="0.3 -0.2 0"><geom type="sphere" size="0.03"/></body>
      <body name="left_ankle_roll_link" pos="0 0.1 -0.55"><geom type="box" size="0.05 0.05 0.05"/></body>
      <body name="right_ankle_roll_link" pos="0 -0.1 -0.55"><geom type="box" size="0.05 0.05 0.05"/></body>
    </body>
    <body name="cup_1" pos="0.6 0.2 0.599">
      <freejoint name="cup_free"/>
      <geom type="box" size="0.03 0.03 0.03"/>
    </body>
    <body name="cabinet_1" pos="2 0 0.5">
      <geom type="box" size="0.2 0.2 0.5"/>
      <body name="cabinet_1_door" pos="0.2 0 0">
        <joint name="cabinet_1_hinge" type="hinge" axis="0 0 1"/>
        <geom type="box" size="0.01 0.2 0.4" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
ROBOT = ("pelvis", "head_link", "left_wrist_yaw_link", "left_hand_palm_link", "right_wrist_yaw_link",
         "left_ankle_roll_link", "right_ankle_roll_link")
TOUCH = range(20, 40)
DOOR = range(11, 16)
TICKS = 60
POLICY_EVERY = 5  # 10 Hz policy on the 50 Hz control tick


def door_angle(t: int) -> float:
    return 0.05 * float(np.clip(t - 10, 0, 5))


def body_id(model, name: str) -> int:
    import mujoco

    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def joint_qpos(model, name: str) -> int:
    import mujoco

    return int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])


def load_fresh_evaluator(test):
    with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
        from test_simulator_contract import simulator_evaluator

    module = test.enterContext(simulator_evaluator())
    # These tests script the env by tick from the reset, so the settle that bind_recording
    # adds (rollout_settle) is off here; SettleTest turns it on.
    module.SETTLE_TICKS = 0
    return module


class FakeEnv:
    """The BHDDLEnv surface run_trial and the recorder use, over a scripted MuJoCo scene. Like the
    real env, get_obj_states reports the door part only when it moved since the previous call."""

    def __init__(self, module):
        import mujoco

        self.mujoco = mujoco
        self.module = module
        self.model = mujoco.MjModel.from_xml_string(SCENE)
        self.data = mujoco.MjData(self.model)
        self.step_count = 0
        self.episode_start_step = 0
        self.commands = []
        self._door_last = None
        self.cup, self.door = body_id(self.model, "cup_1"), body_id(self.model, "cabinet_1_door")
        self.cup_qpos, self.hinge_qpos = joint_qpos(self.model, "cup_free"), joint_qpos(self.model, "cabinet_1_hinge")
        self.robot = ROBOT

    @property
    def tick(self) -> int:
        return self.step_count - self.episode_start_step

    def _pose(self) -> None:
        t, d = self.tick, self.data
        d.qpos[:] = self.model.qpos0
        d.qvel[:] = 0
        d.qpos[0] = 0.001 * t
        d.qpos[self.cup_qpos] = 0.001 * t + (0.4 if t in TOUCH else 0.6)
        d.qpos[self.hinge_qpos] = door_angle(t)
        d.time = 0.02 * t
        self.mujoco.mj_forward(self.model, d)

    def reset(self) -> None:
        self.episode_start_step = self.step_count
        self._door_last = None  # parts snap back: the next report is full, as in TaskEnv
        self._pose()

    def step(self, body_action, left_hand, right_hand, neck):
        self.commands.append((np.array(body_action), np.array(left_hand), np.array(right_hand), np.array(neck)))
        self.step_count += 1
        self._pose()
        return False, {"success": False, "stage": int(self.tick >= 30), "progress": self.tick / TICKS,
                       "goal_success_raw": False}

    def get_pos(self) -> dict:
        state = {name: np.full(size, 0.01 * self.tick) for name, size in self.module.STATE_LAYOUT}
        state["root_pos"], state["root_rot"] = self.data.qpos[0:3].copy(), self.data.qpos[3:7].copy()
        return state

    def get_obj_states(self) -> dict:
        d = self.data
        a = self.cup_qpos
        cabinet = {"joint_positions": {"cabinet_1_hinge": float(d.qpos[self.hinge_qpos])}}
        door = {"position": d.xpos[self.door].tolist(), "quaternion": d.xquat[self.door].tolist()}
        if door != self._door_last:
            cabinet["parts"] = {"cabinet_1_door": door}
            self._door_last = door
        return {
            "cup_1": {"position": d.xpos[self.cup].tolist(), "quaternion": d.xquat[self.cup].tolist(),
                      "linear_velocity": d.qvel[a - 1:a + 2].tolist(), "angular_velocity": [0.0] * 3},
            "cabinet_1": cabinet,
        }

    def get_robot_link_poses(self) -> dict:
        return {name: {} for name in self.robot}


class FakeSonic:
    """SONIC's surface: the body target is the first 29 latent values, so the test knows it."""

    def reset(self):
        self.latent = None

    def set_tokens(self, latent):
        self.latent = np.asarray(latent, np.float32)

    def compute_observation(self, state):
        return np.zeros(4, np.float32)

    def __call__(self, observation):
        import torch

        return torch.from_numpy(self.latent[None, :29].copy())

    def process_action(self, values):
        return values


class FakePolicy:
    """Action k is all k; every second action starts a fresh chunk; the prompt switches after 3."""

    description = "fake policy"

    def __init__(self, raise_at: int | None = None, error: Exception | None = None):
        import torch

        self.torch = torch
        self.raise_at = raise_at
        self.error = error
        self.prompt = None

    def reset(self):
        self.calls = 0

    def select(self, image, state):
        assert image.shape == (224, 224, 3) and state.shape == (48,)
        if self.calls == self.raise_at:
            raise self.error or RuntimeError("policy exploded")
        self.prompt = "Pick up the cup." if self.calls < 3 else "Put the cup down."
        action, fresh = np.full(80, float(self.calls), np.float32), self.calls % 2 == 0
        self.calls += 1
        return action, fresh


def door_pose(model, angle):
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[joint_qpos(model, "cabinet_1_hinge")] = angle
    mujoco.mj_forward(model, data)
    return data.xquat[body_id(model, "cabinet_1_door")].copy()


class GoalMapProvenanceTest(unittest.TestCase):
    """provenance.goal_map: the packaged catalog's symbols the live problem renames, recorded for
    every trial regardless of the checkpoint's prompt."""

    def problem(self, goal):
        top = goal[1:] if goal[0] == "and" else [goal]
        return types.SimpleNamespace(_conditions=types.SimpleNamespace(goal_conditions=top, definition=1))

    def test_every_trial_records_the_renaming(self):
        from behavior_humanoid_policy.language.stage_language import DEFAULT_CATALOG_ROOT

        goal = json.loads((DEFAULT_CATALOG_ROOT / "heat_meal_box" / "language.json").read_text())["goal_expression"]
        live = json.loads(json.dumps(goal).replace('"meal_box.n.01_1"', '"hld_meal_box_002.n.01_1"'))
        self.assertEqual(rr._goal_map(self.problem(live), "heat_meal_box"),
                         {"goal_map": {"meal_box.n.01_1": "hld_meal_box_002.n.01_1"}})
        self.assertEqual(rr._goal_map(self.problem(goal), "heat_meal_box"), {"goal_map": {}})  # problem 0
        # Nothing to compare: no parsed problem, or no packaged catalog.
        self.assertEqual(rr._goal_map(types.SimpleNamespace(), "heat_meal_box"), {"goal_map": None})
        self.assertEqual(rr._goal_map(self.problem(goal), "fake_task"), {"goal_map": None})
        # A goal that does not unify is recorded, never raised: a fixed prompt does not depend on it.
        other = rr._goal_map(self.problem(goal[:-1]), "heat_meal_box")
        self.assertIsNone(other["goal_map"])
        self.assertIn("differs from the one this repo's packaged catalog was written for", other["goal_map_error"])
        # Nor anything unexpected: a goal that is not JSON is recorded too, the trial goes on.
        odd = rr._goal_map(self.problem([object()]), "heat_meal_box")
        self.assertIsNone(odd["goal_map"])
        self.assertTrue(odd["goal_map_error"].startswith("TypeError: "), odd)


class SharedObjectStatesTest(unittest.TestCase):
    def test_each_reader_gets_every_part_reported_since_its_last_read(self):
        stream = iter([
            {"door": {"joint_positions": {"j": 0.0}, "parts": {"a": 1, "b": 1}}},
            {"door": {"joint_positions": {"j": 0.1}, "parts": {"a": 2}}},
            {"door": {"joint_positions": {"j": 0.2}}},
            {"door": {"joint_positions": {"j": 0.3}, "parts": {"b": 3}}},
        ])
        shared = rr.SharedObjectStates(lambda: next(stream), ("renderer", "recorder"))
        self.assertEqual(shared("renderer"), {"door": {"joint_positions": {"j": 0.0}, "parts": {"a": 1, "b": 1}}})
        self.assertEqual(shared("renderer"), {"door": {"joint_positions": {"j": 0.1}, "parts": {"a": 2}}})
        # The recorder never read before: both reports are folded into its first read.
        self.assertEqual(shared("recorder"), {"door": {"joint_positions": {"j": 0.2}, "parts": {"a": 2, "b": 1}}})
        self.assertEqual(shared("recorder"), {"door": {"joint_positions": {"j": 0.3}, "parts": {"b": 3}}})


class ObjectTableTest(unittest.TestCase):
    def test_parts_accumulate_and_unchanged_entries_are_shared(self):
        table = rr.ObjectTable()
        first = table.update({"door": {"parts": {"a": 1, "b": 1}}, "cup": {"position": [0, 0, 0]}})
        second = table.update({"door": {}, "cup": {"position": [0, 0, 0]}})
        third = table.update({"door": {"parts": {"a": 2}}, "cup": {"position": [0, 0, 1]}})
        self.assertEqual(second["door"], {"parts": {"a": 1, "b": 1}})
        self.assertIs(second["door"], first["door"])
        self.assertIs(second["cup"], first["cup"])
        self.assertEqual(third["door"], {"parts": {"a": 2, "b": 1}})
        self.assertEqual(third["cup"], {"position": [0, 0, 1]})
        self.assertIn("door", table)
        self.assertNotIn("floor", table)


simulator_test = unittest.skipUnless(
    os.environ.get("BHP_TEST_BH_ROOT"), "set BHP_TEST_BH_ROOT to a trusted simulator checkout")


@simulator_test
class RecordedTrialTest(unittest.TestCase):
    def setUp(self):
        self.module = load_fresh_evaluator(self)
        self.renderer_reads = []

        def render_left_policy_image(env):
            # As the Isaac bridge does: read the object stream to place the scene's prims.
            self.renderer_reads.append((env.tick, env.get_obj_states()))
            return np.zeros((224, 224, 3), np.uint8)

        self.module.render_left_policy_image = render_left_policy_image
        self.render = render_left_policy_image
        self.reset_trial_state = self.module.reset_trial_state
        rr.bind_recording(self.module)
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.module.parse_args(["--checkpoint", str(self.out / "ckpt"), "--bhddl-activity", "fake_task",
                                "--out", str(self.out), "--seed", "7"])
        self.env = FakeEnv(self.module)

    def tearDown(self):
        self.tmp.cleanup()

    def run_trial(self, policy, trial_index=0, max_ticks=TICKS):
        return self.module.run_trial(
            self.env, policy, FakeSonic(), self.module.FractionalTickScheduler(10, 50),
            task_name="fake_task", trial_index=trial_index, seed=7 + trial_index, max_ticks=max_ticks)

    def load(self, trial_index=0):
        trial_dir = self.out / rr.TRIALS_DIR / f"trial_{trial_index:04d}"
        with np.load(trial_dir / rr.ROLLOUT_FILE) as z:
            columns = {key: z[key] for key in z.files}
        return columns, json.loads((trial_dir / rr.TRIAL_FILE).read_text())

    def test_trial_is_recorded_as_a_teleop_episode_plus_rollout_columns(self):
        from behavior_humanoid.recording import episode_io

        policy = FakePolicy()
        result = self.run_trial(policy)
        columns, trial = self.load()
        rows = TICKS + 1
        self.assertEqual(result["recording"], {"path": "trials/trial_0000", "rows": rows})
        self.assertEqual(trial["result"]["termination_reason"], "max_ticks")
        self.assertIsNone(trial["error"])

        # The patches are gone and the bound names are back.
        for name in ("step", "get_obj_states"):
            self.assertNotIn(name, vars(self.env))
        self.assertNotIn("select", vars(policy))
        self.assertIs(self.module.render_left_policy_image, self.render)
        self.assertIs(self.module.reset_trial_state, self.reset_trial_state)

        # The three column groups, and nothing else.
        teleop = {k: v for k, v in columns.items() if not k.startswith(("replay_", "rollout_"))}
        replay = {k[len(rr.REPLAY_PREFIX):]: v for k, v in columns.items() if k.startswith(rr.REPLAY_PREFIX)}
        self.assertEqual({k for k in columns if k.startswith("rollout_")}, set(rr.ROLLOUT_COLUMNS))
        for key in [*episode_io.STATE_SLICES, "sim_action_hand_left", "policy_encoder_tokens", "object_states",
                    "object_present", "idx", "t_state", "info_stage", "has_rgb"]:
            self.assertEqual(len(teleop[key]), rows, key)
        meta = json.loads(str(teleop["meta_json"]))
        self.assertEqual(meta["info"]["version"], rr.RECORDER_VERSION)
        recorded = meta["info"]["rollout"]
        self.assertEqual((recorded["seed"], recorded["args"]["seed"], recorded["schema"]), (7, 7, rr.SCHEMA_VERSION))
        self.assertEqual(recorded["args"]["bhddl_activity"], "fake_task")
        self.assertEqual((recorded["renderer"], recorded["time_base"]), ("isaac", "simulated_ms"))
        self.assertEqual(recorded["scene"], {"nq": self.env.model.nq, "nv": self.env.model.nv,
                                             "nbody": self.env.model.nbody, "ngeom": self.env.model.ngeom,
                                             "wrist_camera": None, "robot_variant": None})
        self.assertTrue(all(name.startswith("BH_") for name in recorded["environment"]))
        self.assertEqual(set(recorded["git"]["policy"]), {"commit", "dirty"})
        self.assertEqual(recorded["prompts"], ["Pick up the cup.", "Put the cup down."])

        # Existing episode readers load the teleop and replay columns unchanged.
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / episode_io.DATA_FILENAME, **teleop)
            np.savez(Path(tmp) / episode_io.REPLAY_FILENAME, **replay)
            episode = episode_io.load_episode(tmp)
            self.assertEqual(episode.n_frames, rows)
            objects = [episode.frames[k]["state_objects"] for k in range(rows)]
        # Every row has the door where it was at that tick, though the renderer's reads took the
        # env's report of the move at ticks 15 (a policy tick) away from the recorder.
        for k in range(rows):
            np.testing.assert_allclose(objects[k]["cabinet_1"]["parts"]["cabinet_1_door"]["quaternion"],
                                       door_pose(self.env.model, door_angle(k)), atol=1e-6, err_msg=f"row {k}")
        # ... and the renderer still saw the door move.
        door = None
        for tick, states in self.renderer_reads:
            door = (states["cabinet_1"].get("parts") or {}).get("cabinet_1_door", door)
            np.testing.assert_allclose(door["quaternion"], door_pose(self.env.model, door_angle(tick)), atol=1e-6)
        self.assertEqual([tick for tick, _ in self.renderer_reads], list(range(0, TICKS, POLICY_EVERY)))

        # Row k: the state before step k and the command step k executed; the last row has none.
        np.testing.assert_allclose(teleop["state_root_qpos"][:, 0], 0.001 * np.arange(rows))
        np.testing.assert_allclose(teleop["state_body"][:, 0], 0.01 * np.arange(rows))
        held = (np.arange(TICKS) // POLICY_EVERY).astype(np.float32)
        np.testing.assert_array_equal(teleop["policy_encoder_tokens"][:TICKS, 0], held)
        np.testing.assert_array_equal(teleop["sim_action_hand_left"][:TICKS, 0], held)
        np.testing.assert_array_equal(teleop["policy_encoder_tokens"][TICKS], 0)
        np.testing.assert_array_equal(columns["rollout_sonic_target"][:TICKS, 0], held)
        np.testing.assert_array_equal(columns["rollout_sonic_target"][:TICKS], np.stack([c[0] for c in self.env.commands]))
        np.testing.assert_array_equal(teleop["info_stage"], [0] + [int(t >= 30) for t in range(1, rows)])

        steps = [rr.POLICY_HELD if k % POLICY_EVERY else
                 rr.POLICY_INFERRED if (k // POLICY_EVERY) % 2 == 0 else rr.POLICY_QUEUED for k in range(TICKS)]
        np.testing.assert_array_equal(columns["rollout_policy_step"], steps + [rr.POLICY_HELD])
        np.testing.assert_array_equal(teleop["has_rgb"], [s != rr.POLICY_HELD for s in steps] + [False])
        prompts = [0 if k // POLICY_EVERY < 3 else 1 for k in range(TICKS)]
        np.testing.assert_array_equal(columns["rollout_prompt_index"], prompts + [1])

        # Contacts: the palm (a descendant of the left wrist) touches the cup; the feet's floor
        # contacts are walking.
        touching = np.isin(np.arange(rows), list(TOUCH))
        cup = meta["object_names"].index("cup_1")
        np.testing.assert_array_equal(columns["rollout_contact_hand"][:, 0], np.where(touching, cup, -1))
        np.testing.assert_array_equal(columns["rollout_contact_hand"][:, 1], -1)
        np.testing.assert_array_equal(columns["rollout_contact_robot_env"], touching.astype(int))
        self.assertTrue(np.all(columns["rollout_hand_force"][touching, 0] > 0))
        np.testing.assert_array_equal(columns["rollout_hand_force"][~touching], 0)

        poses = columns["rollout_link_pose"]
        self.assertEqual(poses.shape, (rows, len(rr.LINKS), 7))
        np.testing.assert_allclose(poses[:, 0, :3], np.stack([0.001 * np.arange(rows), np.zeros(rows),
                                                              np.full(rows, 0.599)], 1), atol=1e-6)
        np.testing.assert_allclose(poses[:, 2, :3] - poses[:, 0, :3], np.tile([0.3, 0.2, 0.0], (rows, 1)), atol=1e-6)
        np.testing.assert_allclose(poses[:, :, 3], 1.0)

        # Timings: policy and render only on policy ticks, step on every tick, nothing on the last row.
        timings = columns["rollout_time_ms"]
        policy, render, _sonic, step = (timings[:, rr.TIMINGS.index(n)] for n in rr.TIMINGS)
        on_policy = np.arange(rows) % POLICY_EVERY == 0
        on_policy[-1] = False
        self.assertTrue(np.all(policy[on_policy] > 0) and np.all(policy[~on_policy] == 0))
        self.assertTrue(np.all(render[on_policy] > 0) and np.all(render[~on_policy] == 0))
        self.assertTrue(np.all(step[:TICKS] > 0))
        np.testing.assert_array_equal(timings[TICKS], 0)

        # Keyframes: the full physics state every KEYFRAME_TICKS rows, restorable.
        import mujoco

        np.testing.assert_array_equal(columns["rollout_kf_tick"], [0, 50])
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        restored = mujoco.MjData(self.env.model)
        for tick, physics in zip(columns["rollout_kf_tick"], columns["rollout_kf_physics"]):
            mujoco.mj_setState(self.env.model, restored, physics, spec)
            mujoco.mj_forward(self.env.model, restored)
            np.testing.assert_allclose(restored.xpos[1], poses[tick, 0, :3], atol=1e-6)
            self.assertAlmostEqual(restored.time, 0.02 * tick)

    def test_a_trial_that_raises_is_recorded_and_the_next_one_runs(self):
        failed = self.run_trial(FakePolicy(raise_at=2), trial_index=0)
        # The third action (tick 10) raised: ten steps, plus the state the trial stopped in.
        self.assertEqual(failed["termination_reason"], "exception")
        self.assertEqual(failed["error"], "RuntimeError: policy exploded")
        self.assertEqual((failed["ticks"], failed["recording"]["rows"], failed["success"]), (10, 11, False))
        self.assertEqual((failed["policy_updates"], failed["fresh_policy_chunks"]), (2, 1))
        columns, trial = self.load(0)
        self.assertIn("policy exploded", trial["error"])
        self.assertIn("Traceback", trial["error"])
        self.assertEqual(len(columns["idx"]), 11)
        for name in ("step", "get_obj_states"):
            self.assertNotIn(name, vars(self.env))

        ok = self.run_trial(FakePolicy(), trial_index=1, max_ticks=5)
        self.assertEqual(ok["termination_reason"], "max_ticks")
        # The evaluator's summary takes both rows.
        self.module.write_outputs(self.out, [failed, ok], task_name="fake_task", total_stages=1, config={},
                                  video={"enabled": False})

    def test_consecutive_raising_trials_stop_the_evaluation(self):
        for trial_index in range(rr.MAX_CONSECUTIVE_FAILURES - 1):
            self.assertEqual(self.run_trial(FakePolicy(raise_at=0), trial_index)["termination_reason"], "exception")
        with self.assertRaisesRegex(RuntimeError, "policy exploded"):
            self.run_trial(FakePolicy(raise_at=0), rr.MAX_CONSECUTIVE_FAILURES - 1)
        # Every one of them is on disk, the last too.
        for trial_index in range(rr.MAX_CONSECUTIVE_FAILURES):
            columns, trial = self.load(trial_index)
            self.assertEqual(len(columns["idx"]), 1)
            self.assertEqual(trial["result"]["termination_reason"], "exception")

    def test_a_language_error_stops_the_evaluation_at_once(self):
        from behavior_humanoid_policy.language.stage_language import StageLanguageError

        errors = (StageLanguageError("pick_grocery: role 'grocery': the simulator loaded no object"),
                  StageLanguageError("missing object names"))
        for trial_index, error in enumerate(errors):
            with self.subTest(error=type(error).__name__):
                # The first trial that raises it ends the evaluation, recorded like any crash.
                with self.assertRaises(type(error)) as raised:
                    self.run_trial(FakePolicy(raise_at=2, error=error), trial_index)
                self.assertIs(raised.exception, error)
                columns, trial = self.load(trial_index)
                self.assertEqual(len(columns["idx"]), 11)
                self.assertEqual(trial["result"]["termination_reason"], "exception")
                self.assertIn(str(error), trial["error"])

    def test_crashed_trials_are_listed_but_not_attempts(self):
        results = [self.run_trial(FakePolicy(raise_at=0 if i == 1 else None), i, max_ticks=10) for i in range(3)]
        metrics = self.module.write_outputs(self.out, results, task_name="fake_task", total_stages=1, config={},
                                            video={"enabled": False})
        aggregate = metrics["aggregate"]
        self.assertEqual((aggregate["attempts"], aggregate["crashed"], aggregate["crashed_trials"]), (2, 1, [1]))
        self.assertEqual(aggregate["termination_reasons"], {"max_ticks": 2})
        self.assertEqual([e["termination_reason"] for e in metrics["episodes"]], ["max_ticks", rr.CRASHED, "max_ticks"])
        self.assertIn("0/2 trials successful · 1 crashed, not counted", (self.out / "summary.svg").read_text())

    def resume(self, **intent):
        flags = {"--n-tries": "1", "--seed": "7", "--checkpoint": str(self.out / "ckpt"),
                 "--bhddl-activity": "fake_task", **intent}
        (self.out / rr.RESUME_FILE).write_text(json.dumps(flags))
        self.module.parse_args(["--checkpoint", str(self.out / "ckpt"), "--bhddl-activity", "fake_task",
                                "--out", str(self.out), "--seed", "7"])

    @mock.patch.dict(os.environ, POLICY_BACKEND="custom", BODY_CONTROL="sonic",
                     BHP_CUSTOM_FACTORY="external:build", BHP_ROLLOUT_WRIST="1")
    def test_custom_sonic_resume_matches_factory_and_rate_even_on_crash(self):
        rate = self.out / "ckpt" / "dataset_fps.json"
        rate.parent.mkdir()
        rate.write_text('{"fps":10}')
        self.parse()
        self.run_trial(FakePolicy(raise_at=1), max_ticks=10)
        columns, trial = self.load()
        self.assertEqual(trial["provenance"]["custom"]["hz"], 10)
        self.assertEqual(columns["policy_encoder_tokens"].shape[1], 64)
        self.assertIn("rollout_sonic_target", columns)
        self.resume()
        with mock.patch.dict(os.environ, BHP_CUSTOM_FACTORY="external:other"):
            with self.assertRaisesRegex(ValueError, "custom"):
                self.resume()
        rate.write_text('{"fps":20}')
        with self.assertRaisesRegex(ValueError, "custom"):
            self.resume()
        self.assertEqual(trial, self.load()[1])

    @mock.patch.dict(os.environ, POLICY_BACKEND="custom", BODY_CONTROL="joint",
                     BHP_CUSTOM_FACTORY="external:build", BHP_ROLLOUT_WRIST="1")
    def test_joint_records_executed_commands_without_latents_even_on_crash(self):
        class Controller(FakePolicy):
            def select(self, image, state, robot_state):
                if self.calls == self.raise_at:
                    raise RuntimeError("controller failed")
                self.calls += 1
                buffer[:] = np.arange(45) + self.calls
                return tuple(np.split(buffer, [29, 36, 43])), True

        buffer = np.zeros(45, np.float32)
        self.parse()
        for i, stop in enumerate((None, 2)):
            self.module.run_trial(
                self.env, Controller(raise_at=stop), None, self.module.FractionalTickScheduler(50, 50),
                task_name="fake_task", trial_index=i, seed=7+i, max_ticks=3)
            columns, trial = self.load(i)
            self.assertEqual(trial["result"]["termination_reason"], "max_ticks" if stop is None else rr.CRASHED)
            self.assertEqual(trial["result"]["sonic_updates"], 0)
            self.assertEqual(trial["provenance"]["custom"]["space"], "joint")
            self.assertEqual(json.loads(str(columns["meta_json"]))["info"]["encoder_mode"], "joint")
            self.assertNotIn("policy_encoder_tokens", columns)
            self.assertNotIn("rollout_sonic_target", columns)
            np.testing.assert_array_equal(columns["rollout_time_ms"][:, rr.TIMINGS.index("sonic")], 0)
            keys = ("rollout_body_target", "sim_action_hand_left", "sim_action_hand_right", "sim_action_neck")
            commands = np.concatenate([columns[k] for k in keys], axis=1)
            expected = np.arange(45) + np.arange(1, (stop or 3) + 1)[:, None]
            np.testing.assert_array_equal(commands[:-1], expected)
            np.testing.assert_array_equal(commands[-1], 0)

    def test_a_resume_reruns_only_the_crashed_trials(self):
        first = [self.run_trial(FakePolicy(raise_at=0 if i == 1 else None), i, max_ticks=10) for i in range(3)]
        self.resume()
        policies = [FakePolicy() for _ in range(3)]
        second = [self.run_trial(policy, i, max_ticks=10) for i, policy in enumerate(policies)]
        self.assertEqual((second[0], second[2]), (first[0], first[2]))  # kept as recorded
        self.assertFalse(hasattr(policies[0], "calls") or hasattr(policies[2], "calls"))  # never reset or run
        self.assertEqual(second[1]["termination_reason"], "max_ticks")
        _columns, trial = self.load(1)
        self.assertIsNone(trial["error"])
        self.assertEqual(trial["result"]["termination_reason"], "max_ticks")

    def test_a_resume_refuses_a_different_evaluation(self):
        with self.assertRaisesRegex(ValueError, "asks to resume"):
            self.resume(**{"--seed": "8"})
        self.run_trial(FakePolicy(), 0, max_ticks=10)
        self.resume()
        with self.assertRaisesRegex(ValueError, "different max_ticks"):
            self.run_trial(FakePolicy(), 0, max_ticks=20)

    def parse(self, *extra):
        return self.module.parse_args(["--checkpoint", str(self.out / "ckpt"), "--bhddl-activity", "fake_task",
                                       "--out", str(self.out), "--seed", "7", *extra])

    def test_a_trial_records_its_problem_and_no_other_problem_writes_beside_it(self):
        self.run_trial(FakePolicy(), 0, max_ticks=10)
        _columns, trial = self.load(0)
        self.assertEqual(trial["provenance"]["bhddl_problem"], 0)
        trial_json = self.out / rr.TRIALS_DIR / "trial_0000" / rr.TRIAL_FILE
        before = trial_json.read_text()
        # Not resumed, and resumed: a problem-1 evaluation refuses the directory before any trial.
        with self.assertRaisesRegex(ValueError, "ran BHDDL problem 0, but this evaluation runs problem 1"):
            self.parse("--bhddl-problem", "1")
        (self.out / rr.RESUME_FILE).write_text(json.dumps(
            {"--n-tries": "1", "--seed": "7", "--checkpoint": str(self.out / "ckpt"),
             "--bhddl-activity": "fake_task", "--bhddl-problem": "1"}))
        with self.assertRaisesRegex(ValueError, "ran BHDDL problem 0, but this evaluation runs problem 1"):
            self.parse("--bhddl-problem", "1")
        # A request for another problem than the evaluator's is refused like any other flag.
        with self.assertRaisesRegex(ValueError, r"asks to resume .* = \(1, 7, .*, 'fake_task', 1\)"):
            self.parse()
        self.assertEqual(trial_json.read_text(), before)
        # The other way round: a problem-1 trial refuses a problem-0 evaluation.
        trial = json.loads(before)
        trial["provenance"]["bhddl_problem"] = 1
        trial_json.write_text(json.dumps(trial))
        (self.out / rr.RESUME_FILE).unlink()
        with self.assertRaisesRegex(ValueError, "ran BHDDL problem 1, but this evaluation runs problem 0"):
            self.parse()
        self.parse("--bhddl-problem", "1")
        # Kept trials must have run the problem being resumed (here its record says 1, its args 0).
        (self.out / rr.RESUME_FILE).write_text(json.dumps(
            {"--n-tries": "1", "--seed": "7", "--checkpoint": str(self.out / "ckpt"),
             "--bhddl-activity": "fake_task", "--bhddl-problem": "1"}))
        self.parse("--bhddl-problem", "1")
        with self.assertRaisesRegex(ValueError, "different args"):
            self.run_trial(FakePolicy(), 0, max_ticks=10)

    def test_a_record_from_before_the_problem_flag_ran_problem_0(self):
        self.run_trial(FakePolicy(), 0, max_ticks=10)
        trial_json = self.out / rr.TRIALS_DIR / "trial_0000" / rr.TRIAL_FILE
        trial = json.loads(trial_json.read_text())
        del trial["provenance"]["bhddl_problem"], trial["provenance"]["args"]["bhddl_problem"]
        trial_json.write_text(json.dumps(trial))
        self.resume()
        policy = FakePolicy()
        kept = self.run_trial(policy, 0, max_ticks=10)
        self.assertFalse(hasattr(policy, "calls"))
        self.assertEqual(kept["recording"], trial["recording"])
        (self.out / rr.RESUME_FILE).unlink()
        with self.assertRaisesRegex(ValueError, "ran BHDDL problem 0, but this evaluation runs problem 1"):
            self.parse("--bhddl-problem", "1")

    def test_a_trial_that_cannot_be_recorded_raises_its_own_exception(self):
        with mock.patch.object(rr.TrialRecorder, "write", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "policy exploded"):
                self.run_trial(FakePolicy(raise_at=1))
        self.assertNotIn("step", vars(self.env))

    def test_a_robot_without_a_recorded_link_is_refused(self):
        self.env.robot = (*ROBOT, "ghost_link")
        with self.assertRaisesRegex(ValueError, "no robot body 'ghost_link'"):
            self.run_trial(FakePolicy())

    def test_a_parallel_worker_records_into_its_evaluation_wide_trial_directory(self):
        # The videos the evaluator would write go into the trial directory, which a worker with
        # BHP_TRIAL_OFFSET names by the trial's place in the whole evaluation.
        module = load_fresh_evaluator(self)
        seen = {}

        def run_trial(env, policy, *args, **kwargs):
            seen.update(kwargs)
            env.reset()
            return {"termination_reason": "max_ticks", "success": False}

        module.run_trial = run_trial
        rr.bind_recording(module)
        module.parse_args(["--checkpoint", str(self.out / "ckpt"), "--bhddl-activity", "fake_task",
                           "--out", str(self.out), "--seed", "7"])
        with mock.patch.dict(os.environ, {rr.TRIAL_OFFSET_ENV: "10"}):
            result = module.run_trial(self.env, FakePolicy(), task_name="fake_task", trial_index=2, seed=19,
                                      max_ticks=5, video_paths=(Path("x_robot.mp4"), Path("x_third.mp4")))
        trial_dir = self.out / rr.TRIALS_DIR / "trial_0012"
        self.assertEqual(seen["video_paths"], (trial_dir / "robot.mp4", trial_dir / "third_person.mp4"))
        self.assertEqual(result["recording"]["path"], "trials/trial_0012")
        provenance = json.loads((trial_dir / rr.TRIAL_FILE).read_text())["provenance"]
        self.assertEqual((provenance["trial_index"], provenance["worker"]), (12, {"offset": 10, "trial_index": 2}))
        self.assertTrue((trial_dir / rr.ROLLOUT_FILE).is_file())

    def test_timing_counts_a_nested_block_once(self):
        recorder = rr.TrialRecorder(self.out / "t", self.module, self.env, FakePolicy(), {"task": "fake_task"})
        clock = iter([0.0, 0.010])  # the outer block's start and end; the nested one must not read it
        with mock.patch.object(rr.time, "perf_counter", side_effect=lambda: next(clock)):
            with recorder.timing("render"):
                with recorder.timing("render"):
                    pass
        self.assertAlmostEqual(recorder._times["render"], 10.0)

    def test_binding_needs_the_parsed_arguments_and_happens_once(self):
        run_trial = self.module.run_trial
        rr.bind_recording(self.module)
        self.assertIs(self.module.run_trial, run_trial)
        module = types.SimpleNamespace(run_trial=self.module.run_trial.__wrapped__, parse_args=lambda argv=None: None)
        rr.bind_recording(module)
        with self.assertRaisesRegex(RuntimeError, "evaluator's arguments"):
            module.run_trial(self.env, FakePolicy(), task_name="fake_task", trial_index=0, seed=0, max_ticks=1)



@simulator_test
class IsaacTrialStartTest(unittest.TestCase):
    """The Isaac bridge and the recorder both rebind the evaluator's reset_trial_state; in
    production policy_eval_isaac._install runs first and the recorder wraps it per trial. Every
    recorded trial must still start the bridge afresh before its first render, or trial N's
    tick 0 is trial N-1's last frame (TaskEnv's clock keeps running across resets)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_recorded_trial_starts_the_bridge_before_its_first_render(self):
        spec = importlib.util.spec_from_file_location(
            "policy_eval_isaac_for_recording",
            Path(__file__).resolve().parents[1] / "scripts" / "policy_eval_isaac.py")
        isaac = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(isaac)
        events = []
        started_textures = []

        class Bridge:
            eyes = "left"

            def frames(self, env):
                events.append("render")
                return np.zeros((240, 848, 3), np.uint8), np.zeros((270, 480, 3), np.uint8)

            def new_trial(self, texture_sets=None):
                events.append("new_trial")
                started_textures.append(texture_sets)

        module = load_fresh_evaluator(self)
        isaac._install(module, Bridge(), texture_sets=lambda seed: {"Chair176": seed % 3 + 1})
        rr.bind_recording(module)
        module.parse_args(["--checkpoint", str(self.out / "ckpt"), "--bhddl-activity", "fake_task",
                           "--out", str(self.out), "--seed", "7"])
        env = FakeEnv(module)
        for trial_index, expected in enumerate(({"Chair176": 2}, {"Chair176": 3})):
            start = len(events)
            module.run_trial(env, FakePolicy(), FakeSonic(), module.FractionalTickScheduler(10, 50),
                             task_name="fake_task", trial_index=trial_index, seed=7 + trial_index,
                             max_ticks=5)
            self.assertEqual(events[start:start + 2], ["new_trial", "render"])
            self.assertEqual(started_textures[trial_index], expected)
            trial_dir = self.out / rr.TRIALS_DIR / f"trial_{trial_index:04d}"
            provenance = json.loads((trial_dir / rr.TRIAL_FILE).read_text())["provenance"]
            self.assertEqual(provenance["texture_sets"], expected)
        starts = [i for i, event in enumerate(events) if event == "new_trial"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[0], 0)  # nothing rendered before the first trial began



class StandingSonic(FakeSonic):
    """Like SONIC, reset leaves the standing latent in place (here: zeros)."""

    def reset(self):
        self.latent = np.zeros(64, np.float32)


class SettleUnitTest(unittest.TestCase):
    def test_settle_steps_sonic_on_its_tokens_with_still_hands(self):
        from behavior_humanoid_policy.rollout import settle as rollout_settle

        sonic = StandingSonic()
        sonic.reset()
        sonic.latent[:29] = 0.5
        sonic.set_tokens = mock.Mock()  # the settle must not change the standing latent
        steps = []
        env = types.SimpleNamespace(get_pos=lambda: {},
                                    step=lambda *a: (steps.append(a), (len(steps) == 3, {}))[1])
        self.assertEqual(rollout_settle.settle(env, sonic, 5), 3)  # the env ended the episode
        sonic.set_tokens.assert_not_called()
        body, left, right, neck = steps[0]
        np.testing.assert_array_equal(body, np.full(29, 0.5, np.float32))
        self.assertEqual((left.tolist(), right.tolist(), neck.tolist()), ([0.0] * 7, [0.0] * 7, [0.0, 0.0]))

    def test_binding_wraps_the_reset_once_and_can_be_turned_off(self):
        from behavior_humanoid_policy.rollout import settle as rollout_settle

        order = []
        module = types.SimpleNamespace(reset_trial_state=lambda env, hl, sonic, sched, *, seed: order.append(seed))
        with mock.patch.object(rollout_settle, "settle",
                               lambda env, sonic, ticks, **kw: (order.append(("settle", ticks)), ticks)[1]):
            with mock.patch.dict(os.environ, {rollout_settle.SETTLE_TICKS_ENV: "7"}):
                self.assertEqual(rollout_settle.bind_settle(module), 7)
                self.assertEqual(rollout_settle.bind_settle(module), 7)  # bound once
            module.reset_trial_state("env", "hl", "sonic", "sched", seed=3)
        self.assertEqual(order, [3, ("settle", 7)])
        self.assertEqual(module.reset_trial_state.__name__, "<lambda>")
        off = types.SimpleNamespace(reset_trial_state=print)
        with mock.patch.dict(os.environ, {rollout_settle.SETTLE_TICKS_ENV: "0"}):
            self.assertEqual(rollout_settle.bind_settle(off), 0)
        self.assertIs(off.reset_trial_state, print)
        self.assertEqual(rollout_settle.bind_settle(types.SimpleNamespace()), 0)  # nothing to wrap
        self.assertEqual(rollout_settle.settle_ticks({}), rollout_settle.DEFAULT_SETTLE_TICKS)
        with self.assertRaisesRegex(ValueError, "BHP_SETTLE_TICKS"):
            rollout_settle.settle_ticks({rollout_settle.SETTLE_TICKS_ENV: "-1"})

    def test_the_last_settle_ticks_are_rendered(self):
        from behavior_humanoid_policy.rollout import settle as rollout_settle

        sonic = StandingSonic()
        sonic.reset()
        ticks = []
        env = types.SimpleNamespace(get_pos=lambda: {}, step=lambda *a: (ticks.append(len(ticks)), (False, {}))[1])
        drawn = []
        self.assertEqual(rollout_settle.settle(env, sonic, 10, render=lambda e: drawn.append(ticks[-1]),
                                               render_last=3), 10)
        self.assertEqual(drawn, [7, 8, 9])  # after each of the last three steps
        self.assertEqual(rollout_settle.settle_render_ticks({}), rollout_settle.DEFAULT_SETTLE_RENDER_TICKS)
        self.assertEqual(rollout_settle.settle_render_ticks({rollout_settle.SETTLE_RENDER_TICKS_ENV: "0"}), 0)

    def test_the_renderer_begins_its_trial_before_the_settle(self):
        from behavior_humanoid_policy.rollout import settle as rollout_settle

        order = []
        module = types.SimpleNamespace(
            reset_trial_state=lambda env, hl, sonic, sched, *, seed: order.append(("reset", seed)),
            SETTLE_RENDER=(lambda seed: order.append(("begin", seed)), lambda env: None))
        with mock.patch.object(rollout_settle, "settle",
                               lambda env, sonic, ticks, render=None, render_last=0, body_target=None:
                               (order.append(("settle", ticks, render_last, render is not None)), ticks)[1]), \
                mock.patch.dict(os.environ, {rollout_settle.SETTLE_TICKS_ENV: "7",
                                             rollout_settle.SETTLE_RENDER_TICKS_ENV: "4"}):
            rollout_settle.bind_settle(module)
            module.reset_trial_state("env", "hl", "sonic", "sched", seed=3)
        self.assertEqual(order, [("reset", 3), ("begin", 3), ("settle", 7, 4, True)])


@simulator_test
class SettleTest(unittest.TestCase):
    """The recorder keeps the settle out of the trial: its rows start from the settled state."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def bound(self, ticks):
        module = load_fresh_evaluator(self)
        del module.SETTLE_TICKS
        module.render_left_policy_image = lambda env: np.zeros((224, 224, 3), np.uint8)
        with mock.patch.dict(os.environ, {"BHP_SETTLE_TICKS": str(ticks)}):
            rr.bind_recording(module)
        return module

    def run_one(self, module, env, resume=False):
        if resume:
            (self.out / rr.RESUME_FILE).write_text(json.dumps(
                {"--n-tries": "1", "--seed": "7", "--checkpoint": str(self.out / "ckpt"),
                 "--bhddl-activity": "fake_task"}))
        module.parse_args(["--checkpoint", str(self.out / "ckpt"), "--bhddl-activity", "fake_task",
                           "--out", str(self.out), "--seed", "7"])
        return module.run_trial(env, FakePolicy(), StandingSonic(), module.FractionalTickScheduler(10, 50),
                                task_name="fake_task", trial_index=0, seed=7, max_ticks=10)

    def test_the_rows_start_after_the_settle(self):
        module = self.bound(5)
        env = FakeEnv(module)
        result = self.run_one(module, env)
        self.assertEqual(result["ticks"], 10)                # the budget is the trial's alone
        self.assertEqual(result["recording"]["rows"], 11)   # no settle rows
        self.assertEqual(len(env.commands), 15)              # but the env stepped 5 more times
        for body, left, right, neck in env.commands[:5]:
            self.assertFalse(left.any() or right.any() or neck.any())
        trial_dir = self.out / rr.TRIALS_DIR / "trial_0000"
        with np.load(trial_dir / rr.ROLLOUT_FILE) as z:
            first_x = float(z["state_root_qpos"][0][0])
        self.assertAlmostEqual(first_x, 0.001 * 5)           # FakeEnv's x is 0.001 per tick
        provenance = json.loads((trial_dir / rr.TRIAL_FILE).read_text())["provenance"]
        self.assertEqual(provenance["settle_ticks"], 5)

    def test_malformed_controller_prevents_reusing_a_finished_trial(self):
        module = self.bound(0)
        self.run_one(module, FakeEnv(module))
        path = self.out / rr.TRIALS_DIR / "trial_0000" / rr.TRIAL_FILE
        record = json.loads(path.read_text())
        record["provenance"]["body_control"] = 123
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "BODY_CONTROL"):
            self.run_one(module, FakeEnv(module), resume=True)

    def test_a_run_with_another_settle_is_not_resumed_into(self):
        first = self.bound(5)
        self.run_one(first, FakeEnv(first))
        module = self.bound(0)
        trial_json = self.out / rr.TRIALS_DIR / "trial_0000" / rr.TRIAL_FILE
        before = trial_json.read_text()
        with self.assertRaisesRegex(ValueError, "settle_ticks=5, but this run settles 0"):
            self.run_one(module, FakeEnv(module), resume=True)
        self.assertEqual(trial_json.read_text(), before)  # refused before any trial ran


class BodyControlResumeTest(unittest.TestCase):
    def test_refuses_mixing_controllers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            trial = out / rr.TRIALS_DIR / "trial_0000"
            trial.mkdir(parents=True)
            (trial / rr.TRIAL_FILE).write_text(json.dumps({"provenance": {"settle_ticks": 0}}))
            (out / rr.RESUME_FILE).write_text(json.dumps(
                {"--n-tries": 1, "--seed": 1, "--bhddl-activity": "test", "--checkpoint": "ckpt"}))
            args = types.SimpleNamespace(out=out, n_tries=1, seed=1, bhddl_activity="test", checkpoint="ckpt")
            module = types.SimpleNamespace(parse_args=lambda: args, run_trial=lambda: None)
            rr.bind_recording(module)
            with mock.patch.dict(os.environ, clear=True):
                module.parse_args()
                os.environ["BODY_CONTROL"] = "sonic"
                module.parse_args()
                os.environ["BODY_CONTROL"] = "joint"
                with self.assertRaisesRegex(ValueError, "BODY_CONTROL=sonic, but this run uses joint"):
                    module.parse_args()
                (trial / rr.TRIAL_FILE).write_text(json.dumps({"provenance": {"settle_ticks": 0, "body_control": 123}}))
                module.parse_args()


if __name__ == "__main__":
    unittest.main()
