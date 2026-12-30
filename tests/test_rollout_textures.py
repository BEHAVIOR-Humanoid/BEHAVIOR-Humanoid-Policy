"""Per-trial texture sets in Isaac rollouts (rollout_textures), drawn as teleop draws them."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
with mock.patch.object(sys, "path", [str(REPO / "src"), *sys.path]):
    from behavior_humanoid_policy.checkpoint.run_layout import read_trials
    from behavior_humanoid_policy.rollout import recording as rollout_recording, textures as rollout_textures


def _simulator_textures():
    """bhddl's textures.py from the simulator checkout, without importing the rest of bhddl."""
    root = Path(os.environ["BHP_TEST_BH_ROOT"]).expanduser().resolve()
    path = root / "bhddl/bhddl/mujoco/scene/textures.py"
    stubs = {"bhddl": types.ModuleType("bhddl"), "bhddl.utils": types.ModuleType("bhddl.utils")}
    stubs["bhddl"].__path__ = []
    stubs["bhddl.utils"].ASSET_ROOT = path.parents[4] / "assets"
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("bhddl.mujoco.scene.textures", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class FakeTextures(types.ModuleType):
    def __init__(self):
        super().__init__("bhddl.mujoco.scene.textures")
        self.calls = []

    def assign(self, seed, episode=0, counts=None):
        self.calls.append((seed, episode, dict(counts)))
        return {"Chair176": seed + episode}


class EvaluationTrialTest(unittest.TestCase):
    def test_a_single_process_numbers_trials_from_its_seed(self):
        self.assertEqual(rollout_textures.evaluation_trial(0, 0, 0), (0, 0))
        self.assertEqual(rollout_textures.evaluation_trial(13, 0, 0), (0, 13))
        self.assertEqual(rollout_textures.evaluation_trial(105, 100, 0), (100, 5))

    def test_a_parallel_worker_numbers_them_in_the_whole_evaluation(self):
        # parallel_rollout starts the worker at offset 10 with --seed base + 10.
        self.assertEqual(rollout_textures.evaluation_trial(10, 10, 10), (0, 10))
        self.assertEqual(rollout_textures.evaluation_trial(17, 10, 10), (0, 17))

    def test_the_draw_is_teleops_for_that_episode(self):
        fake = FakeTextures()
        with mock.patch.dict(sys.modules, {"bhddl.mujoco.scene.textures": fake}):
            draw = rollout_textures.for_process(10, 10, counts={"Chair176": 3})
            self.assertEqual(draw(12), {"Chair176": 12})
        self.assertEqual(fake.calls, [(0, 12, {"Chair176": 3})])

    def test_on_unless_turned_off(self):
        self.assertTrue(rollout_textures.enabled({}))
        self.assertFalse(rollout_textures.enabled({"BHP_TRIAL_TEXTURES": "0"}))

    def test_counts_keep_the_set_indices_when_they_do_not_run_on(self):
        # BHDDL 4bf8ca9's house rug: a count of 4 drew set 2, which no texture dir has.
        self.assertEqual(rollout_textures.as_counts([1, 2, 3]), 3)
        self.assertEqual(rollout_textures.as_counts([6, 1, 5, 4]), [1, 4, 5, 6])
        fake = FakeTextures()
        fake.inventory = lambda: {"Chair176": {"dirs": [], "sets": [1, 2, 3]},
                                  "Rug001": {"dirs": [], "sets": [1, 4, 5, 6]}}
        rollout_textures._counts.cache_clear()
        self.addCleanup(rollout_textures._counts.cache_clear)
        with mock.patch.dict(sys.modules, {"bhddl.mujoco.scene.textures": fake}):
            self.assertEqual(rollout_textures._counts(), {"Chair176": 3, "Rug001": [1, 4, 5, 6]})


@unittest.skipUnless(os.environ.get("BHP_TEST_BH_ROOT"), "set BHP_TEST_BH_ROOT to a trusted simulator checkout")
class SimulatorDrawTest(unittest.TestCase):
    """Against bhddl's own assign, with a fixed inventory (no assets needed)."""

    COUNTS = {"Chair176": 3, "GoodsShelf080": 3, "Refrigerator110": 3, "Wine039": 2}

    def setUp(self):
        self.textures = _simulator_textures()
        patch = mock.patch.dict(sys.modules, {"bhddl.mujoco.scene.textures": self.textures})
        patch.start()
        self.addCleanup(patch.stop)

    def test_trial_zero_keeps_the_look_baked_into_the_scene(self):
        draw = rollout_textures.for_process(0, 0, counts=self.COUNTS)
        self.assertEqual(draw(0), self.textures.assign(0, 0, self.COUNTS))

    def test_gapped_sets_draw_only_sets_that_exist(self):
        try:
            self.textures.assign(0, 0, {"Rug001": [1, 4, 5, 6]})
        except TypeError:
            self.skipTest("this bhddl's assign takes counts only (before 4bf8ca9)")
        draw = rollout_textures.for_process(0, 0, counts={"Rug001": [1, 4, 5, 6]})
        self.assertLessEqual({draw(seed)["Rug001"] for seed in range(40)}, {1, 4, 5, 6})
        # Sets 1..n given as a count draw what the list would.
        self.assertEqual([self.textures.assign(0, e, {"Chair176": 3}) for e in range(10)],
                         [self.textures.assign(0, e, {"Chair176": [1, 2, 3]}) for e in range(10)])

    def test_trials_differ_and_workers_draw_what_one_process_would(self):
        one = rollout_textures.for_process(0, 0, counts=self.COUNTS)
        second_worker = rollout_textures.for_process(10, 10, counts=self.COUNTS)
        looks = [one(seed) for seed in range(20)]
        self.assertGreater(len({json.dumps(look, sort_keys=True) for look in looks}), 1)
        self.assertEqual([second_worker(seed) for seed in range(10, 20)], looks[10:])

    def test_switched_off_every_trial_keeps_its_processs_baked_look(self):
        second_worker = rollout_textures.for_process(10, 10, per_trial=False, counts=self.COUNTS)
        baked = self.textures.assign(10, 0, self.COUNTS)  # TaskEnv's stamp_texture_sets(xml, 10)
        self.assertEqual([second_worker(seed) for seed in (10, 15, 19)], [baked] * 3)
        self.assertEqual(rollout_textures.process_texture_sets(10, counts=self.COUNTS), baked)


class RecordingTest(unittest.TestCase):
    def test_provenance_records_the_draw_the_renderer_got(self):
        module = types.SimpleNamespace(ISAAC_TRIAL_TEXTURES=lambda seed: {"Chair176": seed})
        self.assertEqual(rollout_recording._texture_sets(module, 4), {"Chair176": 4})
        self.assertIsNone(rollout_recording._texture_sets(types.SimpleNamespace(), 4))
        self.assertIn("texture_sets", rollout_recording.SAME_TRIAL)

    def write(self, root, name, provenance):
        path = root / rollout_recording.TRIALS_DIR / name / rollout_recording.TRIAL_FILE
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"provenance": provenance}))

    def test_resume_refuses_a_record_without_texture_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "trial_0000", {"seed": 0})
            with self.assertRaisesRegex(ValueError, "no recorded texture sets"):
                rollout_recording._check_textures_resumable(read_trials(root), lambda seed: {"Chair176": 1})
            rollout_recording._check_textures_resumable(read_trials(root), None)

    def test_resume_needs_the_sets_this_run_gives_each_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "trial_0000", {"seed": 0, "texture_sets": {"Chair176": 1}})
            self.write(root, "trial_0001", {"seed": 1, "texture_sets": {"Chair176": 1}})  # one look
            rollout_recording._check_textures_resumable(read_trials(root), lambda seed: {"Chair176": 1})
            with self.assertRaisesRegex(ValueError, "other texture sets"):
                rollout_recording._check_textures_resumable(read_trials(root), lambda seed: {"Chair176": seed + 1})


if __name__ == "__main__":
    unittest.main()
