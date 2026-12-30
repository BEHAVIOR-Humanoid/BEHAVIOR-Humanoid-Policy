"""GR00T fine-tunes can merge base checkpoint and dataset statistics."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "src"), *sys.path]):
    from behavior_humanoid_policy import train
    from behavior_humanoid_policy.checkpoint import selection as checkpoint_select
    from behavior_humanoid_policy.policy import TRAINING_CONFIGS
    from behavior_humanoid_policy.policy.gr00t import stats_merge as sm
    from language_fixture import write_task_table

UPSTREAM_ROOT = os.environ.get("BHP_TEST_GR00T_ROOT")


def write_dataset(root: Path, frames: int = 100) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000" / "episode_000000.parquet").write_bytes(b"x")
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 50, "total_frames": frames, "features": {
        "observation.state": {"shape": [3], "names": ["a", "b", "c"]}, "action": {"shape": [4]}}}))
    (root / "meta" / "modality.json").write_text(json.dumps({
        "state": {"proprio": {"start": 0, "end": 3}},
        "action": {"latent": {"start": 0, "end": 2}, "hand": {"start": 2, "end": 4}}}))
    write_task_table(root)
    stats = {
        "observation.state": {"mean": [0, 0, 0], "std": [1, 1, 1], "min": [-1, -1, 0], "max": [1, 1, 0.6],
                              "q01": [-0.5, -0.9, 0], "q99": [0.5, 0.9, 0.6], "count": [frames]},
        "action": {"mean": [0] * 4, "std": [1] * 4, "min": [-2, -2, 0, 0], "max": [2, 2, 0.7, 0.7],
                   "q01": [-1, -1, 0, 0], "q99": [1, 1, 0.7, 0.7], "count": [frames]},
        "timestamp": {"mean": [1], "std": [1], "min": [0], "max": [3], "q01": [0], "q99": [3], "count": [frames]},
    }
    (root / "meta" / "stats.json").write_text(json.dumps(stats))
    return root


def write_checkpoint(root: Path, frames: int | None = 300) -> Path:
    checkpoint = root / "run" / "train" / "exp" / "checkpoint-7000"
    checkpoint.mkdir(parents=True)
    group = lambda lo, hi, n: {"mean": [0.0] * n, "std": [1.0] * n, "min": [lo] * n, "max": [hi] * n,
                               "q01": [lo] * n, "q99": [hi] * n}
    statistics = {"other_embodiment": {}, sm.EMBODIMENT: {
        "state": {"proprio": group(-0.7, 0.2, 3)},
        "action": {"latent": group(-0.8, 0.4, 2), "hand": group(0.0, 1.74, 2)}}}
    (checkpoint / "statistics.json").write_text(json.dumps(statistics))
    if frames is not None:
        (root / "run" / "run.json").write_text(json.dumps({"dataset": {"total_frames": frames}}))
    return checkpoint


def mean_merger(per_dataset, weights):
    out = {}
    for feature in per_dataset[0]:
        a, b = (d[feature] for d in per_dataset)
        w = [x / sum(weights) for x in weights]
        out[feature] = {"min": [min(x, y) for x, y in zip(a["min"], b["min"])],
                        "max": [max(x, y) for x, y in zip(a["max"], b["max"])],
                        "q01": [min(x, y) for x, y in zip(a["q01"], b["q01"])],
                        "q99": [max(x, y) for x, y in zip(a["q99"], b["q99"])],
                        "mean": [w[0] * x + w[1] * y for x, y in zip(a["mean"], b["mean"])],
                        "std": list(a["std"])}
    return out


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.dataset = write_dataset(self.root / "dataset")
        self.checkpoint = write_checkpoint(self.root)
        if UPSTREAM_ROOT:
            self.enterContext(patch.dict(os.environ, GR00T_ROOT=UPSTREAM_ROOT))
        self.merger = None if UPSTREAM_ROOT else mean_merger

    def test_requested(self):
        for raw, want in (("", False), ("0", False), ("1", True), ("yes", True)):
            self.assertEqual(sm.requested({sm.ENV: raw}), want)
        self.assertFalse(sm.requested({}))
        with self.assertRaises(sm.StatsMergeError):
            sm.requested({sm.ENV: "maybe"})

    def test_union_of_base_and_dataset(self):
        stats, record = sm.merge(self.checkpoint, self.dataset, self.merger)
        state, action = stats["observation.state"], stats["action"]
        self.assertEqual(state["q01"], [-0.7, -0.9, -0.7])
        self.assertEqual(state["q99"], [0.5, 0.9, 0.6])
        self.assertEqual(action["q99"], [1.0, 1.0, 1.74, 1.74])
        self.assertEqual(action["min"], [-2.0, -2.0, 0.0, 0.0])
        self.assertEqual(state["count"], [400])
        self.assertEqual(stats["timestamp"]["max"], [3])        # other features as the dataset's
        self.assertEqual((record["base_frames"], record["dataset_frames"], record["weights"]), (300, 100, [300.0, 100.0]))

    @unittest.skipUnless(UPSTREAM_ROOT, "set BHP_TEST_GR00T_ROOT to a trusted Isaac-GR00T checkout")
    def test_it_is_gr00ts_own_merge(self):
        merger, upstream = sm.gr00t_merge()
        self.assertTrue(upstream["source"].endswith("sharded_mixture_dataset.py"))
        out = merger([{"g": {"mean": [0.0], "std": [1.0], "min": [-1.0], "max": [1.0], "q01": [-0.5], "q99": [0.5]}},
                      {"g": {"mean": [1.0], "std": [1.0], "min": [-2.0], "max": [3.0], "q01": [-0.9], "q99": [2.0]}}],
                     [1, 1])
        self.assertEqual((out["g"]["q01"], out["g"]["q99"], out["g"]["mean"]), ([-0.9], [2.0], [0.5]))

    def test_without_a_base_frame_count_the_weights_are_equal(self):
        (self.root / "run" / "run.json").unlink()
        _, record = sm.merge(self.checkpoint, self.dataset, self.merger)
        self.assertIsNone(record["base_frames"])
        self.assertIn("1:1", record["weights"])

    def test_prepare_writes_an_overlay_and_leaves_the_dataset_alone(self):
        before = (self.dataset / "meta" / "stats.json").read_bytes()
        output = self.root / "out" / "train"
        command = ["python", "launch_finetune.py", "--dataset-path", str(self.dataset), "--output-dir", str(output),
                   "--base-model-path", str(self.checkpoint), "--max-steps", "5"]
        new = sm.prepare(command, output, self.merger)
        overlay = output / sm.OVERLAY
        self.assertEqual(new, [*command[:3], str(overlay), *command[4:]])
        self.assertEqual((self.dataset / "meta" / "stats.json").read_bytes(), before)
        self.assertTrue((overlay / "data").is_symlink())
        self.assertTrue((overlay / "meta" / "info.json").is_symlink())
        self.assertFalse((overlay / "meta" / "stats.json").is_symlink())
        merged = json.loads((overlay / "meta" / "stats.json").read_text())
        self.assertEqual(merged["action"]["q99"], [1.0, 1.0, 1.74, 1.74])
        record = json.loads((output / sm.RECORD).read_text())
        self.assertEqual(record["base_model_path"], str(self.checkpoint))
        init = json.loads((output.parent / sm.INIT_SNAPSHOT).read_text())
        self.assertEqual((init["base_model_path"], init["stats_merged_with_base"]), (str(self.checkpoint), True))
        self.assertEqual(checkpoint_select.trained_init([output.parent]), init)
        # A requeued job rebuilds the overlay.
        self.assertEqual(sm.prepare(command, output, self.merger), new)

    def test_refusals(self):
        command = ["--dataset-path", str(self.dataset), "--base-model-path", "nvidia/GR00T-N1.7-3B"]
        with self.assertRaisesRegex(sm.StatsMergeError, "local --base-model-path"):
            sm.prepare(command, self.root / "o" / "train", self.merger)
        modality = json.loads((self.dataset / "meta" / "modality.json").read_text())
        modality["action"]["extra"] = {"start": 4, "end": 5}
        (self.dataset / "meta" / "modality.json").write_text(json.dumps(modality))
        with self.assertRaisesRegex(sm.StatsMergeError, "groups differ"):
            sm.merge(self.checkpoint, self.dataset, self.merger)


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dataset = write_dataset(self.root / "dataset")
        self.checkpoint = write_checkpoint(self.root)
        if not UPSTREAM_ROOT:
            self.enterContext(patch.object(sm, "gr00t_merge", return_value=(mean_merger, {})))

    def launch(self, environ):
        config_type = TRAINING_CONFIGS["gr00t"]
        output = Path(tempfile.mkdtemp(dir=self.root)) / "run" / "train"
        gpus = int(config_type.defaults_for(multitask=False).num_gpus or 1)
        env = {"HOME": str(self.root), "GR00T_ROOT": UPSTREAM_ROOT or "", sm.ENV: "", **environ}
        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: gpus))
        with (patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000)),
              patch.object(config_type, "preflight", lambda self, root: None),
              patch.object(train, "free_port", return_value=29500),
              patch.object(train.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run,
              patch.dict(sys.modules, torch=torch),
              patch.dict(os.environ, env, clear=True), patch("sys.stdout", io.StringIO()), self.assertRaises(SystemExit)):
            train.main(["--dataset", str(self.dataset), "--policy", "gr00t", "--output-dir", str(output),
                                "--device", "cpu", "--", "--base-model-path", str(self.checkpoint)])
        return run.call_args.args[0], output

    def test_finetune_uses_the_recipe_with_merged_statistics(self):
        command, output = self.launch({sm.ENV: "1"})
        self.assertEqual(command[command.index("--random-rotation-angle") + 1], "0")
        self.assertEqual(command[command.index("--state-dropout-prob") + 1], "0.2")   # GR00T's recipe default
        self.assertIn("--color-jitter-params", command)
        overlay = Path(command[command.index("--dataset-path") + 1])
        self.assertEqual(overlay, output.resolve() / sm.OVERLAY)
        merged = json.loads((overlay / "meta" / "stats.json").read_text())
        self.assertEqual(merged["action"]["q99"], [1.0, 1.0, 1.74, 1.74])
        self.assertEqual(merged["observation.state"]["q01"], [-0.7, -0.9, -0.7])
        init = checkpoint_select.trained_init([output.parent])
        self.assertEqual((init["base_model_path"], init["stats_merged_with_base"]), (str(self.checkpoint), True))

    def test_a_local_base_checkpoints_rotation_is_pinned_off(self):
        for environ in ({}, {sm.ENV: "1"}):
            command, _ = self.launch(environ)
            self.assertEqual([i for i, t in enumerate(command) if t == "--random-rotation-angle"],
                             [len(command) - 2])
            self.assertEqual(command[-1], "0")

    def test_rotation_pin_only_for_a_local_base_without_one(self):
        pins = TRAINING_CONFIGS["gr00t"].base_checkpoint_pins
        self.assertEqual(pins(["--base-model-path", str(self.checkpoint)]), ["--random-rotation-angle", "0"])
        self.assertEqual(pins(["--base-model-path", "nvidia/GR00T-N1.7-3B"]), [])
        self.assertEqual(pins([]), [])
        self.assertEqual(pins(["--base-model-path", str(self.checkpoint), "--random-rotation-angle", "3"]), [])

    def test_unset_leaves_the_dataset_and_records_the_init(self):
        command, output = self.launch({})
        self.assertEqual(Path(command[command.index("--dataset-path") + 1]), self.dataset.resolve())
        self.assertFalse((output / sm.OVERLAY).exists())
        init = checkpoint_select.trained_init([output.parent])
        self.assertEqual((init["base_model_path"], init["stats_merged_with_base"]), (str(self.checkpoint), False))


if __name__ == "__main__":
    unittest.main()
