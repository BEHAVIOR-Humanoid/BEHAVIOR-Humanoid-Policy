"""Set BHP_TEST_BH_ROOT to run the cross-repo checks against a trusted simulator checkout."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def simulator_evaluator(root=None):
    if root is None:
        root = os.environ.get("BHP_TEST_BH_ROOT")
        if not root:
            raise unittest.SkipTest("set BHP_TEST_BH_ROOT to a trusted simulator checkout")
    root = Path(root).expanduser().resolve()
    expected = root / "behavior_humanoid/rollout/policy_eval_sync.py"
    if not expected.is_file():
        raise FileNotFoundError(expected)

    def detach_simulator_modules():
        return {name: sys.modules.pop(name) for name in tuple(sys.modules)
                if name.partition(".")[0] in {"behavior_humanoid", "bhddl"}}

    with patch.object(sys, "path", [str(root), *sys.path]), patch.dict(os.environ, BH_ROOT=str(root)):
        saved = detach_simulator_modules()
        try:
            from behavior_humanoid.rollout import policy_eval_sync
            if Path(policy_eval_sync.__file__).resolve() != expected.resolve():
                raise ImportError(f"Expected {expected}, loaded {policy_eval_sync.__file__}")
            yield policy_eval_sync
        finally:
            detach_simulator_modules()
            sys.modules.update(saved)


def robot_state(tick):
    joints = np.arange(45, dtype=np.float32) + 100 * tick
    return dict(root_pos=np.zeros(3), root_rot=np.array([1., 0., 0., 0.]),
                root_vel=np.zeros(3), root_ang_vel=np.zeros(3),
                body_pos=joints[:29], body_vel=np.zeros(29),
                left_hand_pos=joints[29:36], left_hand_vel=np.zeros(7),
                right_hand_pos=joints[36:43], right_hand_vel=np.zeros(7),
                neck_pos=joints[43:], neck_vel=np.zeros(2))


class SimulatorContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(sys, "path", [str(ROOT / "src"), *sys.path]))

    def use_simulator(self, *, needs_mujoco=False):
        self.sync = self.enterContext(simulator_evaluator())
        if needs_mujoco and not importlib.util.find_spec("mujoco"):
            self.skipTest("needs MuJoCo")
        self.sync.setup_sim_imports()

    def test_live_state_and_action_layout(self):
        self.use_simulator()
        for i in range(2):
            live = self.sync.state_103_to_policy_48(self.sync.flatten_robot_state(robot_state(i)))
            np.testing.assert_array_equal(live, np.r_[np.arange(45) + i * 100, 0, 0, -1])
            applied = np.arange(80, dtype=np.float32) + 1000 * i
            action = self.sync.split_policy_action(applied)
            self.assertEqual(tuple(map(len, action)), (64, 7, 7, 2))
            np.testing.assert_array_equal(np.concatenate(action), applied)

    def test_runtime_uses_simulator_assets_even_with_policy_bhddl_first(self):
        self.use_simulator(needs_mujoco=True)
        sim = Path(self.sync.__file__).resolve().parents[2]
        # A fresh interpreter matters here. Once imported, Python reuses the same bhddl.
        env = os.environ.copy()
        paths = [ROOT / "third_party/bhddl", sim, sim / "bhddl"]
        env.update(BH_ROOT=str(sim), PYTHONPATH=os.pathsep.join(map(str, paths)))
        probe = """
import importlib, sys, tempfile
import mujoco

entry = importlib.import_module(sys.argv[1])
if entry.__name__ == "behavior_humanoid.rollout.policy_eval_sync":
    setup = entry.setup_sim_imports
    class Ready(Exception):
        pass
    def start():
        setup()
        raise Ready
    entry.setup_sim_imports = start
    with tempfile.TemporaryDirectory() as tmp:
        entry.render_left_policy_image = lambda env: None
        entry.resolve_checkpoint_dir = lambda path: path
        entry.infer_checkpoint_hz = lambda path: 50
        args = ["--checkpoint", tmp, "--decoder", tmp, "--bhddl-activity", "make_coffee"]
        try:
            entry.main([*args, "--out", tmp])
        except Ready:
            pass
        else:
            raise AssertionError("CLI did not initialize the simulator")
from bhddl.mujoco.scene.scene import robot_xml_path
import bhddl
print(bhddl.__file__)
print(robot_xml_path("make_coffee"))
"""
        for entry in ("behavior_humanoid.rollout.policy_eval_sync", "behavior_humanoid.sim"):
            with self.subTest(entry=entry):
                output = subprocess.check_output(
                    [sys.executable, "-c", probe, entry], env=env, cwd=sim, text=True)
                package, robot = output.strip().splitlines()[-2:]
                self.assertEqual(Path(package).resolve(), (sim / "bhddl/bhddl/__init__.py").resolve())
                self.assertEqual(Path(robot).parent, sim / "assets/g1")

    def test_predicate_renames_apply_only_to_goal_heads(self):
        from behavior_humanoid_policy.language.stage_language import StageLanguageError
        from behavior_humanoid_policy.language.rollout import unify_goal

        old = ["seq", ["attach", "a", "b"], ["tape", "b"], ["close", "c"],
               ["scan", "d", "e"], ["grab", "f"]]
        new = ["seq", ["attached", "a", "b"], ["taped", "b"], ["closed", "c"],
               ["scanned", "d", "e"], ["grasped", "f"]]
        self.assertEqual(unify_goal(old, new), {})
        with self.assertRaises(StageLanguageError):
            unify_goal(["inside", "close"], ["inside", "closed"])
        with self.assertRaises(StageLanguageError):
            unify_goal(["open", "c"], ["closed", "c"])

    def test_coffee_problem_matches_the_task_catalog(self):
        self.use_simulator()
        from bhddl.activity import Conditions
        from behavior_humanoid_policy.language.stage_language import DEFAULT_CATALOG_ROOT, load_catalog
        from behavior_humanoid_policy.language.rollout import goal_map

        catalog = load_catalog(DEFAULT_CATALOG_ROOT, "make_coffee")
        conditions = Conditions("make_coffee", 0, "mujoco")
        self.assertIn(["lighting", "fix"], conditions.init_conditions)
        self.assertIn("tamper.n.01_1", goal_map(SimpleNamespace(_conditions=conditions), catalog))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_task_evaluation_through_trial_metrics(self):
        self.use_simulator(needs_mujoco=True)
        import mujoco
        import torch
        from bhddl.mujoco.task import EvalConfig, FailureConfig, FailureMonitor, TaskEvaluator
        from behavior_humanoid.sim import BHDDLEnv

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
        scene = SimpleNamespace(model=model, data=mujoco.MjData(model))

        # Only the predicate truth and actuators are scripted. Exercise the real tick clock,
        # goal hold, failure monitor, BHDDLEnv.step, run_trial and aggregate.
        class Goal(TaskEvaluator):
            def __init__(self, values):
                self._scene = scene
                self._config = EvalConfig(goal_hold_ticks=2)
                self._backend = Mock()
                self._goal_hold_start = None
                self._goal_conditions = [SimpleNamespace(children=[], evaluate=iter(values).__next__)]

            def lights(self):
                return {}

            appearance = burners = lights

        class TrialEnv(BHDDLEnv):
            def __init__(self, values, limit):
                self._scene = scene
                self._executor = Mock()
                self._evaluator = Goal(values)
                self._failure = FailureMonitor(scene, FailureConfig(max_ticks_without_goal=limit))

            def reset(self):
                self.step_count = self.episode_start_step = 0

            def get_pos(self):
                return robot_state(self.step_count)

            def goal_steps(self):
                return []

        def run(values, limit=0):
            policy = SimpleNamespace(torch=torch, reset=Mock(), select=lambda *_: (np.zeros(80), True))
            sonic = Mock(return_value=np.zeros((1, 29)))
            sonic.compute_observation.return_value = np.zeros(1)
            sonic.process_action.side_effect = np.asarray
            with patch.object(self.sync, "render_left_policy_image", return_value=np.zeros((8, 8, 3))):
                return self.sync.run_trial(TrialEnv(values, limit), policy, sonic,
                                           self.sync.FractionalTickScheduler(50, 50),
                                           task_name="fixture", trial_index=0, seed=3, max_ticks=len(values))

        raw = run([True, True])
        self.assertTrue(raw["final_goal_success_raw"])
        self.assertFalse(raw["success"])
        self.assertEqual(raw["termination_reason"], "max_ticks")
        held = run([True, False, True, True, True])
        self.assertEqual((held["success"], held["ticks"], held["termination_reason"]), (True, 5, "goal_success"))
        failed = run([False, False], limit=1)
        self.assertEqual((failed["success"], failed["termination_reason"]), (False, "timeout (1 ticks)"))
        crashed = dict(raw, termination_reason="exception", trial_index=3)
        summary = self.sync.build_metrics([raw, held, failed, crashed], task_name="fixture",
                                          total_stages=1, config={})["aggregate"]
        self.assertEqual((summary["attempts"], summary["crashed"], summary["success_rate"]), (3, 1, 1 / 3))
