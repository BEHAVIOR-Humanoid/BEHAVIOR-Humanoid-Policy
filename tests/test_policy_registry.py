"""Policy names accepted by training and rollout, independent of trainer installations."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from behavior_humanoid_policy import policy  # noqa: E402
from behavior_humanoid_policy.paths import dataset_dir  # noqa: E402
from behavior_humanoid_policy.policy.dreamzero import checkpoint as dreamzero  # noqa: E402
from behavior_humanoid_policy.policy.xr1.train_adapter import checkpoint_dir  # noqa: E402


class PolicyRegistryTest(unittest.TestCase):
    def test_training_and_rollout(self) -> None:
        # Format on disk, rollout backend, support for the shared --resume_from.
        expected = {
            "act": ("lerobot", "lerobot", True),
            "diffusion": ("lerobot", "lerobot", True),
            "pi05": ("lerobot", "lerobot", True),
            "psi0": ("psi0", "psi0", True),
            "gr00t": ("gr00t", "gr00t", True),
            "dreamzero": ("gr00t", "dreamzero", False),
            "xr1": ("xr1", "xr1", False),
        }
        self.assertEqual(set(policy.TRAINING_CONFIGS), set(expected))
        for name, (fmt, backend, resume) in expected.items():
            with self.subTest(name=name):
                self.assertEqual(policy.dataset_format(name), fmt)
                self.assertEqual(policy.rollout_backend(name), backend)
                self.assertEqual(policy.get_training_config(name).supports_resume(), resume)
        self.assertEqual(dataset_dir(Path("root"), policy.dataset_format("dreamzero"), "job"),
                         Path("root/converted_data_gr00t_lw/job"))

    def test_explicit_names_are_strict(self) -> None:
        for name in ("", "unknown", "lerobot", "ACT", "llm"):
            for lookup in (policy.dataset_format, policy.rollout_backend, policy.get_training_config):
                with self.subTest(name=name, lookup=lookup.__name__), self.assertRaises(ValueError):
                    lookup(name)

    def test_lerobot_ignores_last_and_non_decimal_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "checkpoints"
            latest = parent / "000010"
            latest.mkdir(parents=True)
            (parent / "last").symlink_to(latest.resolve())
            (parent / "²").mkdir()
            (parent / "20").touch()
            self.assertEqual(policy.act.TrainingConfig.CHECKPOINTS.latest_dir(parent), latest)

    def test_gr00t_and_psi0_eval_keep_strict_directory_discovery(self) -> None:
        for name, invalid in (("gr00t", "checkpoint-final"), ("psi0", "ckpt_bad")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / invalid).mkdir()
                with self.assertRaises(ValueError):
                    policy.training_config_type(name).CHECKPOINTS.latest_dir(Path(tmp))

    def test_dreamzero_selects_rollout_and_resume_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve()
            for name in ("checkpoint-2", "checkpoint-0010", "checkpoint-11"):
                path = run / name
                (path / "experiment_cfg").mkdir(parents=True)
                for item in ("config.json", "experiment_cfg/conf.yaml", "experiment_cfg/metadata.json",
                             "model.safetensors", "trainer_state.json", "optimizer.pt"):
                    (path / item).touch()
            (run / "checkpoint-²").touch()
            (run / "checkpoint-2/scheduler.pt").touch()
            (run / "checkpoint-11/model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "missing.safetensors"}}))
            self.assertEqual(dreamzero.dreamzero_checkpoint_dir(run), (run / "checkpoint-0010", "0010"))
            self.assertEqual(dreamzero.resume_checkpoint(run), run / "checkpoint-2")

    def test_xr1_rollout_checks_metadata_and_tokenizer_without_trainer_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve()
            checkpoint = run / "checkpoint-7"
            (checkpoint / "processor").mkdir(parents=True)
            for name in ("model_states.pt", "run_config.json", "stats.json", "processor/config.json",
                         "processor/tokenizer.json"):
                (checkpoint / name).touch()
            marker = checkpoint / "xr1_checkpoint.json"
            marker.write_text(json.dumps({"format": "bhp-xr1-v1", "action_shape": [30, 80], "state_shape": [48]}))
            self.assertEqual(checkpoint_dir(run), checkpoint)
            (checkpoint / "processor/tokenizer.json").unlink()
            with self.assertRaises(ValueError):
                checkpoint_dir(run)
            (checkpoint / "processor/tokenizer.json").touch()
            marker.write_text("{}")
            with self.assertRaises(ValueError):
                checkpoint_dir(checkpoint)

    def test_registry_and_selection_without_site_packages(self) -> None:
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from behavior_humanoid_policy import policy
from behavior_humanoid_policy.checkpoint import selection as checkpoint_select
for name in policy.TRAINING_CONFIGS:
    policy.dataset_format(name)
    policy.rollout_backend(name)
checkpoints = [checkpoint_select.Checkpoint(n, str(n)) for n in (4, 6, 10)]
assert [c.step for c in checkpoint_select.select_rollout_checkpoints(checkpoints)] == [10, 4]
""", str(SRC)], check=True)
