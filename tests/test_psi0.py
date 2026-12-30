from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.policy import (  # noqa: E402
    TRAINING_CONFIGS,
    get_training_config,
    training_config_cli_args,
)
from behavior_humanoid_policy.policy.psi0 import train_adapter as psi0  # noqa: E402
from behavior_humanoid_policy.policy._shared import SharedTrainingConfig  # noqa: E402
from behavior_humanoid_policy.train import build_train_command  # noqa: E402

FEATURE_WIDTHS = {
    "action.body_token": 64,
    "action": 14,
    "action.neck": 2,
    "observation.state": 48,
}


def flag_pairs(args: list[str]) -> dict[str, str]:
    assert len(args) % 2 == 0, f"odd number of tokens: {args}"
    for index in range(0, len(args), 2):
        assert args[index].startswith("--"), f"token {index} is not a flag: {args[index]!r}"
    return {args[index]: args[index + 1] for index in range(0, len(args), 2)}


def write_psi0_dataset(
    root: Path,
    *,
    version: str = "v2.0",
    fps: int = 50,
    widths: dict[str, int] | None = None,
    stats: bool = True,
) -> Path:
    widths = widths or FEATURE_WIDTHS
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(
        json.dumps({"codebase_version": version, "fps": fps,
                    "features": {"observation.images.egocentric": {"dtype": "video"},
                                 "observation.images.wrist_left": {"dtype": "video"},
                                 "observation.images.wrist_right": {"dtype": "video"},
                                 **{key: {"dtype": "float32", "shape": [width]}
                                    for key, width in FEATURE_WIDTHS.items()}}}),
        encoding="utf-8"
    )
    if stats:
        payload = {
            key: {name: [0.0] * width for name in ("mean", "std", "min", "max", "q01", "q99")}
            for key, width in widths.items()
        }
        (meta / "stats_psi0.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


class RegistrationTest(unittest.TestCase):
    def setUp(self) -> None:
        # Recipes default to an epoch count, so building a command reads the dataset size.
        # These tests check argv only; the epoch arithmetic is covered in test_epochs.py.
        for config_type in TRAINING_CONFIGS.values():
            patcher = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_registered_with_its_own_trainer(self) -> None:
        self.assertIn("psi0", TRAINING_CONFIGS)
        self.assertIsInstance(get_training_config("psi0"), psi0.TrainingConfig)
        self.assertEqual(psi0.TrainingConfig.TRAINER, "psi0")
        self.assertEqual(SharedTrainingConfig.TRAINER, "lerobot")

    def test_recipe_args_are_still_strict_pairs(self) -> None:
        """The pair invariant holds for the RECIPE's output even though the final
        command carries 1- and 3-token args: finalize_args runs after this."""
        pairs = flag_pairs(training_config_cli_args("psi0"))
        self.assertEqual(pairs["--model.action-dim"], "80")
        self.assertEqual(pairs["--model.odim"], "48")
        self.assertEqual(pairs["--model.action-chunk-size"], "50")
        self.assertEqual(pairs["--train.train_batch_size"], "288")
        self.assertEqual(pairs["--train.max_training_steps"], "5000")
        self.assertEqual(pairs["--train.gradient_accumulation_steps"], "4")
        self.assertEqual(pairs["--data.num_workers"], "8")
        # Without a validation split, enabling evaluation would score the training set.
        self.assertEqual(pairs["--train.validation_steps"], "0")
        self.assertEqual(pairs["--wandb.project"], "behavior-humanoid-policy")
        # Shared knobs are renamed, never emitted under their lerobot names.
        self.assertNotIn("--batch_size", pairs)
        self.assertNotIn("--steps", pairs)
        self.assertNotIn("--policy.type", pairs)

    def test_wrist_views_cannot_be_overridden(self) -> None:
        for override in (["--data.transform.repack.image-keys", "observation.images.egocentric"],
                         ["--data.transform.repack.image_keys=observation.images.egocentric"]):
            with self.subTest(override=override), self.assertRaises(ValueError):
                build_train_command(Path("/tmp/data"), policy="psi0",
                                    output_dir=Path("/tmp/out"), extra_args=override)

    def test_worker_override_reaches_upstream_data_config(self) -> None:
        args = ["--data.num_workers", "17"]
        command = build_train_command(Path("/tmp/data"), policy="psi0",
                                      output_dir=Path("/tmp/out"), extra_args=args)
        self.assertEqual(command.count("--data.num_workers"), 1)
        self.assertEqual(command[command.index("--data.num_workers") + 1], "17")
        for value in [0, -1]:
            with self.assertRaises(ValueError):
                psi0.TrainingConfig(num_workers=value).validate()

    def test_unsupported_shared_fields_are_never_emitted(self) -> None:
        emitted = set(flag_pairs(training_config_cli_args("psi0")))
        for name, flag in psi0.TrainingConfig.SHARED_FLAGS.items():
            if flag is None:
                self.assertNotIn(f"--{name}", emitted)

    def test_suppressed_fields_default_to_none(self) -> None:
        defaults = {item.name: item for item in fields(psi0.TrainingConfig)}
        for name, flag in psi0.TrainingConfig.SHARED_FLAGS.items():
            if flag is None:
                with self.subTest(field=name):
                    self.assertIsNone(getattr(psi0.TrainingConfig(), name))
                    self.assertIn(name, defaults)

    def test_torchrun_uses_the_requested_process_count(self) -> None:
        for value in (None, "1", "2", "4"):
            # This checks torchrun sizing independently of any sibling checkout.
            env = {"PSI0_PYTHON": sys.executable}
            if value:
                env["PSI0_NPROC_PER_NODE"] = value
            with self.subTest(count=value), patch.dict("os.environ", env, clear=True):
                self.assertIn(f"--nproc_per_node={value or 4}", psi0.TrainingConfig.executable())


class InterpreterTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.python = self.root / ".venv/bin/python"
        self.env = {"PSI0_ROOT": str(self.root), "CONDA_EXE": "/conda/bin/conda"}

    def test_launcher_uses_selected_python_even_with_stale_torchrun(self) -> None:
        self.python.parent.mkdir(parents=True)
        self.python.symlink_to(sys.executable)
        self.python.with_name("torchrun").write_text("#!/missing/python\n")
        for override in ("", sys.executable):
            env = {**self.env, "PSI0_PYTHON": override}
            with self.subTest(override=override), patch.dict("os.environ", env, clear=True):
                self.assertEqual(
                    psi0.TrainingConfig.executable()[:3],
                    [override or str(self.python), "-m", "torch.distributed.run"],
                )

    def test_launcher_uses_checkout_even_when_conda_is_available(self) -> None:
        with patch.dict("os.environ", self.env, clear=True):
            self.assertEqual(psi0.psi0_python(), self.python)
            self.python.parent.mkdir(parents=True)
            self.python.symlink_to(self.root / "deleted-python")
            with self.assertRaisesRegex(ValueError, r"\.venv/bin/python"):
                psi0.psi0_python()
            with patch.dict("os.environ", {"PSI0_PYTHON": sys.executable}):
                self.assertEqual(psi0.psi0_python(), Path(sys.executable))

    def run_setup(self, **env: str) -> subprocess.CompletedProcess[str]:
        (self.root / ".git").mkdir()
        return subprocess.run(
            ["bash", str(Path(psi0.__file__).with_name("setup_env.sh"))],
            env={**self.env, "PSI0_HOME": str(self.root / "home"), "PATH": f"{self.root}:/usr/bin:/bin", **env},
            capture_output=True, text=True, timeout=10,
        )

    def assert_setup_refused(self, error: str) -> None:
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(error, result.stderr)

    def test_setup_preserves_broken_python_link(self) -> None:
        self.python.parent.mkdir(parents=True)
        self.python.symlink_to(self.root / "deleted-python")
        self.assert_setup_refused(".venv/bin/python")
        self.assertEqual(self.python.readlink(), self.root / "deleted-python")

    def test_setup_and_launcher_refuse_non_executable_python(self) -> None:
        self.python.parent.mkdir(parents=True)
        self.python.touch(mode=0o600)
        with patch.dict("os.environ", self.env, clear=True), self.assertRaisesRegex(ValueError, "executable"):
            psi0.psi0_python()
        self.assert_setup_refused(".venv/bin/python")

    def test_setup_refuses_dreamzero_checkout_before_patching(self) -> None:
        (self.root / ".bhp-dreamzero-pin").touch()
        self.assert_setup_refused("DreamZero")

    def test_interrupted_sync_keeps_the_selected_base_and_resumes_in_place(self) -> None:
        self.python.parent.mkdir(parents=True)
        for tool, body in (
            (self.python, '[[ "$2" == *version_info* ]]'),
            (self.root / "git", "exit 0"),
            (self.root / "uv", 'echo "$1 $UV_PYTHON ${UV_PROJECT_ENVIRONMENT:-local}"; exit 17'),
        ):
            tool.write_text("#!/bin/bash\n" + body + "\n")
            tool.chmod(0o700)
        result = self.run_setup(UV_PROJECT_ENVIRONMENT="/unrelated")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertIn(f"sync {self.python} local", result.stdout)


class FinalizeArgsTest(unittest.TestCase):
    def test_true_boolean_collapses_to_one_token(self) -> None:
        self.assertEqual(psi0.TrainingConfig.finalize_args(["--model.rtc", "true"]), ["--model.rtc"])

    def test_false_boolean_negates_the_last_segment(self) -> None:
        self.assertEqual(
            psi0.TrainingConfig.finalize_args(["--model.rtc", "false"]), ["--model.no-rtc"]
        )
        self.assertEqual(
            psi0.TrainingConfig.finalize_args(["--data.transform.field.normalize-state", "false"]),
            ["--data.transform.field.no-normalize-state"],
        )

    def test_tuple_expands_to_separate_tokens(self) -> None:
        self.assertEqual(
            psi0.TrainingConfig.finalize_args(["--data.transform.model.resize.size", "[240,320]"]),
            ["--data.transform.model.resize.size", "240", "320"],
        )
        self.assertEqual(
            psi0.TrainingConfig.finalize_args(["--train.lr_scheduler_kwargs.betas", "[0.95,0.999]"]),
            ["--train.lr_scheduler_kwargs.betas", "0.95", "0.999"],
        )

    def test_scalars_pass_through(self) -> None:
        self.assertEqual(
            psi0.TrainingConfig.finalize_args(["--model.odim", "48"]), ["--model.odim", "48"]
        )

    def test_recipe_round_trip(self) -> None:
        """Every emitted pair survives finalize_args as flag-or-flag-plus-values."""
        finalized = psi0.TrainingConfig.finalize_args(training_config_cli_args("psi0"))
        self.assertIn("--model.no-rtc", finalized)  # rtc defaults off, as in their own 80-D recipe
        self.assertIn("--data.transform.field.normalize-state", finalized)
        index = finalized.index("--data.transform.model.resize.size")
        self.assertEqual(finalized[index + 1 : index + 3], ["224", "224"])
        index = finalized.index("--data.transform.model.center_crop.size")
        self.assertEqual(finalized[index + 1 : index + 3], ["224", "224"])


class ValidateTest(unittest.TestCase):
    def test_rejects_inconsistent_dims(self) -> None:
        cases = {
            "action_dim": {"action_dim": 78},
            "odim": {"odim": 43},
            "chunk": {"action_chunk_size": 30},
            "exec_horizon": {"action_exec_horizon": 60},
            "norm": {"action_norm_type": "zscore"},
            "parallel": {"data_parallel": "horovod"},
        }
        for name, kwargs in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                psi0.TrainingConfig(**kwargs).validate()

    def test_max_delay_only_constrained_when_rtc_is_on(self) -> None:
        psi0.TrainingConfig(max_delay=99).validate()  # rtc off: unread
        with self.assertRaises(ValueError):
            psi0.TrainingConfig(rtc=True, max_delay=50).validate()


class BuildCommandTest(unittest.TestCase):
    def setUp(self) -> None:
        # Recipes default to an epoch count, so building a command reads the dataset size.
        # These tests check argv only; the epoch arithmetic is covered in test_epochs.py.
        for config_type in TRAINING_CONFIGS.values():
            patcher = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
            patcher.start()
            self.addCleanup(patcher.stop)

    def build(self, **kwargs):
        params = dict(
            dataset_root=Path("/data/psi0/pick_grocery_from_left_shelf_to_cart"),
            policy="psi0",
            device="cuda",
            output_dir=Path("/out/run"),
            job_name="psi0-run",
        )
        params.update(kwargs)
        return build_train_command(**params)

    def test_targets_psi0s_own_trainer(self) -> None:
        command = self.build()
        self.assertEqual(command[:3], [str(psi0.psi0_python()), "-m", "torch.distributed.run"])
        script = next(token for token in command if token.endswith("scripts/train.py"))
        # The config module is a BARE POSITIONAL and must be argv[1] after train.py:
        # scripts/train.py imports psi.config.train.<sys.argv[1]> before tyro parses.
        self.assertEqual(command[command.index(script) + 1], psi0.CONFIG_MODULE)
        self.assertNotIn("--policy.type", command)
        self.assertNotIn("--dataset.repo_id", command)

    def test_splits_dataset_root_into_root_dir_and_repo_id(self) -> None:
        command = self.build()
        self.assertEqual(command[command.index("--data.root_dir") + 1], "/data/psi0")
        self.assertEqual(
            command[command.index("--data.train_repo_ids") + 1], "pick_grocery_from_left_shelf_to_cart"
        )

    def test_stat_path_is_absolute(self) -> None:
        """SonicActionStateTransform resolves stat_path ITSELF (it is not an
        ActionStateTransform, so LerobotDataConfig.load_stats skips it), and a miss is
        silent until the first batch."""
        command = self.build()
        stat_path = command[command.index("--data.transform.field.stat-path") + 1]
        self.assertTrue(Path(stat_path).is_absolute())
        self.assertTrue(stat_path.endswith("pick_grocery_from_left_shelf_to_cart/meta/stats_psi0.json"))

    def test_explicit_override_replaces_the_recipe_pair_once(self) -> None:
        command = self.build(extra_args=["--train.train_batch_size", "8"])
        self.assertEqual(command.count("--train.train_batch_size"), 1)
        self.assertEqual(command[command.index("--train.train_batch_size") + 1], "8")

    def test_one_token_override_suppresses_the_recipe_flag(self) -> None:
        """A hand-typed 1-token boolean must not be rewritten, and must still win."""
        command = self.build(extra_args=["--model.rtc"])
        self.assertIn("--model.rtc", command)
        self.assertNotIn("--model.no-rtc", command)

    def test_unrelated_val_directory_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "task"
            (root / "meta").mkdir(parents=True)
            (Path(tmp) / "task_val" / "meta").mkdir(parents=True)
            for manifest in (None, {"split": "train", "val_output": None, "val_fraction": 0}):
                if manifest is not None:
                    (root / "conversion_manifest.json").write_text(json.dumps(manifest))
                command = self.build(dataset_root=root)
                self.assertNotIn("--data.val_repo_ids", command)
                self.assertNotIn("task_val", command)

    def test_moved_split_is_held_out_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task")
            val = write_psi0_dataset(Path(tmp) / "task_val")
            common = dict(input="/source", val_output="/old/task_val", split_id="run1", val_fraction=0.1)
            for directory, split in ((root, "train"), (val, "val")):
                manifest = dict(common, split=split, output=f"/old/{directory.name}")
                (directory / "conversion_manifest.json").write_text(json.dumps(manifest))
            for holdout, expected in (("0", ["task", "task_val"]), ("1", ["task"])):
                with self.subTest(holdout=holdout), patch.dict("os.environ", PSI0_HOLDOUT_VAL=holdout):
                    command = self.build(dataset_root=root)
                    start = command.index("--data.train_repo_ids") + 1
                    end = command.index("--data.val_repo_ids")
                    self.assertEqual(command[start:end], expected)
                    self.assertEqual(command[end + 1], "task_val")

    def test_declared_val_split_must_belong_to_this_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task")
            val = write_psi0_dataset(Path(tmp) / "task_val")
            common = dict(input="/source", val_output=str(val), split_id="new", val_fraction=0.1)
            train = dict(common, split="train", output=str(root))
            (root / "conversion_manifest.json").write_text(json.dumps(train))
            with self.assertRaises(ValueError):
                self.build(dataset_root=root)
            paired = dict(common, split="val", output=str(val))
            for change in (dict(split_id="old"), dict(input="/other"), dict(val_fraction=0.2),
                           dict(split="train"), dict(val_output="/another/task_val")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    (val / "conversion_manifest.json").write_text(json.dumps({**paired, **change}))
                    self.build(dataset_root=root)


class PreflightTest(unittest.TestCase):
    def test_accepts_a_good_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task")
            psi0.check_dataset(root, action_dim=80, odim=48)

    def test_rejects_a_v3_dataset_by_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task", version="v3.0")
            with self.assertRaisesRegex(ValueError, "v3.0 datasets"):
                psi0.check_dataset(root, action_dim=80, odim=48)

    def test_rejects_missing_stats_with_the_silent_failure_explained(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task", stats=False)
            with self.assertRaisesRegex(ValueError, "SILENTLY"):
                psi0.check_dataset(root, action_dim=80, odim=48)

    def test_rejects_a_missing_wrist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task")
            path = root / "meta/info.json"
            info = json.loads(path.read_text())
            del info["features"]["observation.images.wrist_left"]
            path.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "wrist_left"):
                psi0.check_dataset(root, action_dim=80, odim=48)

    def test_rejects_wrong_column_width(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            widths = dict(FEATURE_WIDTHS)
            widths["observation.state"] = 43
            root = write_psi0_dataset(Path(tmp) / "task", widths=widths)
            with self.assertRaisesRegex(ValueError, "43-D, expected 48-D"):
                psi0.check_dataset(root, action_dim=80, odim=48)

    def test_rejects_a_missing_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            widths = {k: v for k, v in FEATURE_WIDTHS.items() if k != "action.neck"}
            root = write_psi0_dataset(Path(tmp) / "task", widths=widths)
            with self.assertRaisesRegex(ValueError, "action.neck"):
                psi0.check_dataset(root, action_dim=80, odim=48)

    def test_missing_checkout_is_reported_before_anything_else(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_psi0_dataset(Path(tmp) / "task")
            with patch.dict("os.environ", {"PSI0_ROOT": str(Path(tmp) / "absent")}):
                with self.assertRaisesRegex(ValueError, "no .* checkout"):
                    psi0.TrainingConfig().preflight(root)


if __name__ == "__main__":
    unittest.main()
