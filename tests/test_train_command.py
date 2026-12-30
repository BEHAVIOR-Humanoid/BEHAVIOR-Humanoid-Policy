from __future__ import annotations

import contextlib
import io
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from language_fixture import write_task_table
from behavior_humanoid_policy.data.schema import LANGUAGE_POLICIES
from behavior_humanoid_policy.policy import (  # noqa: E402
    TRAINING_CONFIGS,
    get_training_config,
    training_config_cli_args,
)
from behavior_humanoid_policy.policy.pi05 import train_adapter as pi05  # noqa: E402
from behavior_humanoid_policy.policy._shared import policy_cli_args  # noqa: E402
from behavior_humanoid_policy.train import (
    EPOCHS_FLAG,
    drop_overridden,
    merge_config_args,
    resolve_checkpoint_interval,
    resolve_epochs,
    with_derived_wandb_project,
    wandb_project_for,  # noqa: E402
    build_train_command,
)


LEROBOT_POLICIES = sorted(
    name for name, config in TRAINING_CONFIGS.items()
    if getattr(config, "TRAINER", "lerobot") == "lerobot"
)
"""Recipes whose argv is a ``lerobot-train`` command.

The strict ``(flag, value)`` pair invariant below is a property of *draccus*, lerobot's
parser -- not of this repo. A recipe with a different TRAINER builds a command for a
different program: ``psi0`` targets tyro, which spells booleans as one token and tuples
as n, and carries no ``--dataset.repo_id`` at all. Gating on the declared TRAINER rather
than on a name blocklist keeps the invariant automatic for every future lerobot recipe.
The pair invariant still holds for every recipe's own ``training_config_cli_args``
output; see ``tests/test_psi0.py``.
"""


def flag_pairs(args: list[str]) -> dict[str, str]:
    """Recipe args must be strict (flag, value) pairs -- merge_config_args depends on it."""
    assert len(args) % 2 == 0, f"odd number of tokens: {args}"
    for index in range(0, len(args), 2):
        assert args[index].startswith("--"), f"token {index} is not a flag: {args[index]!r}"
    return {args[index]: args[index + 1] for index in range(0, len(args), 2)}


_MODULE_CONTEXT = contextlib.ExitStack()


def setUpModule() -> None:
    """Recipes default to an epoch count, so building a command reads the dataset size.

    Every test here checks argv; the epoch arithmetic is covered in test_epochs.py.
    """
    from behavior_humanoid_policy.policy import TRAINING_CONFIGS

    home = _MODULE_CONTEXT.enter_context(tempfile.TemporaryDirectory())
    _MODULE_CONTEXT.enter_context(patch.dict(os.environ, HOME=home))
    for key in tuple(os.environ):
        if key == "BHP_WANDB_CREDENTIAL_FILE" or key.startswith("WANDB_"):
            del os.environ[key]
    for config_type in TRAINING_CONFIGS.values():
        frames = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
        _MODULE_CONTEXT.enter_context(frames)


def tearDownModule() -> None:
    _MODULE_CONTEXT.close()


def write_dataset(root: Path, *, action_dim: int = 80, state_dim: int = 48, quantiles: bool = True,
                  exact: bool = True) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "fps": 50,
                "total_frames": 1000,
                "features": {
                    **{f"observation.images.{k}": {"dtype": "video"} for k in ("left", "wrist_left", "wrist_right")},
                    "action": {"dtype": "float32", "shape": [action_dim]},
                    "observation.state": {"dtype": "float32", "shape": [state_dim]},
                }
            }
        ),
        encoding="utf-8",
    )
    stat_keys = ["mean", "std", "min", "max"] + (["q01", "q99"] if quantiles else [])
    (meta / "stats.json").write_text(
        json.dumps({key: {"count": [1000], **{name: [0.0] * dim for name in stat_keys}}
                    for key, dim in (("observation.state", state_dim), ("action", action_dim))}),
        encoding="utf-8",
    )
    if quantiles and exact:
        # What lerobot_stats.write_exact_stats records after recomputing stats.json.
        digest = hashlib.sha256((meta / "stats.json").read_bytes()).hexdigest()
        (meta / "stats_provenance.json").write_text(json.dumps(
            {"version": 1, "exact_features": ["action", "observation.state"], "stats_sha256": digest}))
    return root


class TrainingEntryPointTest(unittest.TestCase):
    def test_bhp_train_loads_the_public_launcher(self):
        import tomllib
        from importlib.metadata import EntryPoint

        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        scripts = tomllib.loads(project.read_text())["project"]["scripts"]
        entry = EntryPoint("bhp-train", scripts["bhp-train"], "console_scripts")
        self.assertIs(entry.load(), train_module().main)

    def test_help_groups_the_training_options(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exit_:
            train_module().main(["--help"])
        self.assertEqual(exit_.exception.code, 0)
        common, advanced = output.getvalue().split("Common options:")[1].split("Advanced options:")
        for section, expected in (
            (common, {"--policy", "--dataset", "--output-dir", "--num-gpus", "--batch-size",
                      "--steps", "--epochs", "--resume-from", "--wandb"}),
            (advanced, {"--device", "--slurm", "--save-every", "--seed", "--job-name", "--dry-run"}),
        ):
            self.assertEqual({line.split()[0] for line in section.splitlines() if line.startswith("  --")}, expected)

    def test_removed_options_are_rejected_before_the_separator(self):
        parser = train_module().build_parser()
        for option in ("--dataset-repo-id", "--dataset-revision", "--dataset_repo_id", "--dataset_revision",
                       "--policy_type", "--dataset_dir", "--output_dir", "--job_name", "--dry_run"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exit_:
                    parser.parse_args([option] if option == "--dry_run" else [option, "act"])
                self.assertEqual(exit_.exception.code, 2)


class TrainingOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from v3_fixture import LeRobotDataset, write_v3

        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.pi05_data = write_v3(folder / "v3") if LeRobotDataset is not None else None

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        dataset = write_dataset(self.tmp / "dataset")
        self.args = ["--dataset", str(dataset), "--device", "cuda"]
        self.enterContext(patch.dict(os.environ, {
            "PSI0_NPROC_PER_NODE": "", "DREAMZERO_NPROC_PER_NODE": "",
            "CUDA_VISIBLE_DEVICES": "2,5", "GR00T_STATS_MERGE_WITH_BASE": "0",
        }))
        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2))
        self.enterContext(patch.dict(sys.modules, torch=torch))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.trainer = self.enterContext(patch("subprocess.run", return_value=SimpleNamespace(returncode=0)))

    def launch(self, policy, *options):
        args = self.args.copy()
        if policy == "pi05":
            if self.pi05_data is None:
                self.skipTest("pi05 requires a LeRobot v3.0 dataset")
            args[1] = str(self.pi05_data)
        elif policy in LANGUAGE_POLICIES:
            version = {"gr00t": "v2.1", "dreamzero": "v2.1", "psi0": "v2.0", "xr1": "bhp-xr1-v1"}
            write_task_table(Path(args[1]), version=version[policy])
        self.trainer.reset_mock()
        output = self.tmp / policy
        with patch.object(TRAINING_CONFIGS[policy], "preflight"), self.assertRaises(SystemExit) as exit_:
            train_module().main([*args, "--policy", policy, "--output-dir", str(output), *options])
        self.assertEqual(exit_.exception.code, 0, sys.stderr.getvalue())
        self.trainer.assert_called_once()
        self.assertFalse((output / "training_stage_language.json").exists())
        self.assertFalse(output.with_name(f".{output.name}.language").exists())
        return self.trainer.call_args.args[0]

    def assert_options(self, command, expected):
        for flag, value in expected.items():
            actual = [command[i + 1] if token == flag else token.split("=", 1)[1]
                      for i, token in enumerate(command) if token == flag or token.startswith(flag + "=")]
            self.assertEqual(actual, [value], flag)

    def test_common_options_reach_each_trainer_once(self):
        shared = {"--steps": "2345", "--batch_size": "5", "--save_freq": "73", "--seed": "0"}
        lerobot = {**shared, "--num_processes": "2"}
        for policy, values in (
            ("act", lerobot), ("diffusion", lerobot), ("pi05", lerobot),
            ("xr1", {**shared, "--num_gpus": "2", "--nproc_per_node": "2"}),
            ("psi0", {"--train.max_training_steps": "2345", "--train.train_batch_size": "5",
                      "--train.checkpointing_steps": "73", "--seed": "0", "--nproc_per_node": "2"}),
            ("gr00t", {"--max-steps": "2345", "--global-batch-size": "10", "--save-steps": "73",
                       "--num-gpus": "2", "--nproc_per_node": "2"}),
            ("dreamzero", {"max_steps": "2345", "per_device_train_batch_size": "5",
                           "save_steps": "73", "seed": "0", "--nproc_per_node": "2"}),
        ):
            with self.subTest(policy=policy):
                options = ["--num-gpus", "2", "--batch-size", "5", "--steps", "2345", "--save-every", "73"]
                if policy != "gr00t":
                    options += ["--seed", "0"]
                command = self.launch(policy, *options)
                self.assertEqual(self.trainer.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2,5")
                self.assert_options(command, values)

    def test_wandb_and_loader_defaults_and_overrides_reach_each_trainer(self):
        lerobot = ("--num_workers", "--wandb.enable", "false", "true")
        for policy, (workers, logger, off, on) in (
            ("act", lerobot), ("diffusion", lerobot), ("pi05", lerobot),
            ("xr1", ("--num_workers", "--wandb_enable", "false", "true")),
            ("psi0", ("--data.num_workers", "--log.report_to", "None", "wandb")),
            ("dreamzero", ("training_args.dataloader_num_workers", "report_to", "none", "wandb")),
        ):
            with self.subTest(policy=policy):
                default = self.launch(policy, "--num-gpus", "1")
                self.assert_options(default, {logger: off, workers: "8"})
                override = self.launch(policy, "--num-gpus", "1", "--", f"{logger}={on}", f"{workers}=2")
                self.assert_options(override, {logger: on, workers: "2"})

        # GR00T uses a single tyro switch for each polarity.
        default = self.launch("gr00t", "--num-gpus", "1")
        self.assertIn("--no-use-wandb", default)
        self.assertNotIn("--use-wandb", default)
        self.assert_options(default, {"--dataloader-num-workers": "8"})
        override = self.launch("gr00t", "--num-gpus", "1", "--", "--use-wandb", "--dataloader-num-workers=2")
        self.assertIn("--use-wandb", override)
        self.assertNotIn("--no-use-wandb", override)
        self.assert_options(override, {"--dataloader-num-workers": "2"})

    def test_wandb_opt_in_and_offline_mode_reach_every_trainer(self):
        lerobot = ({"--wandb.enable": "true"}, "--wandb.mode")
        trainers = {
            "act": lerobot, "diffusion": lerobot, "pi05": lerobot,
            "gr00t": ({}, None),
            "dreamzero": ({"report_to": "wandb"}, None),
            "psi0": ({"--log.report_to": "wandb"}, None),
            "xr1": ({"--wandb_enable": "true"}, "--wandb_mode"),
        }
        self.assertEqual(set(trainers), set(TRAINING_CONFIGS))
        for policy, (enabled, mode_flag) in trainers.items():
            for mode in (None, "offline"):
                with self.subTest(policy=policy, mode=mode), patch.dict(os.environ):
                    os.environ.pop("WANDB_MODE", None)
                    if mode:
                        os.environ["WANDB_MODE"] = mode
                    command = self.launch(policy, "--wandb", "--num-gpus", "1")
                    self.assert_options(command, enabled)
                    if policy == "gr00t":
                        self.assertEqual(command.count("--use-wandb"), 1)
                        self.assertNotIn("--no-use-wandb", command)
                    if mode and mode_flag:
                        self.assert_options(command, {mode_flag: mode})
                    self.assertEqual(self.trainer.call_args.kwargs["env"].get("WANDB_MODE"), mode)

    def test_native_mode_does_not_turn_wandb_dryrun_into_online_logging(self):
        with patch.dict(os.environ, WANDB_MODE="dryrun"):
            self.assert_options(self.launch("act", "--wandb", "--num-gpus", "1"), {"--wandb.mode": "offline"})
            self.assert_options(self.launch("xr1", "--wandb", "--num-gpus", "1"), {"--wandb_mode": "offline"})

    def test_explicit_native_wandb_mode_takes_precedence(self):
        with patch.dict(os.environ, WANDB_MODE="online"):
            command = self.launch("act", "--wandb", "--num-gpus", "1", "--", "--wandb.mode=offline")
        self.assert_options(command, {"--wandb.enable": "true", "--wandb.mode": "offline"})

    def test_slurm_forwards_offline_wandb_to_lerobot(self):
        with patch.dict(os.environ, DATA_ROOT=str(self.tmp), WANDB_MODE="offline"):
            command = self.launch("act", "--slurm", "--wandb")
        self.assert_options(command[command.index("--") + 1:], {"--wandb.enable": "true", "--wandb.mode": "offline"})
        self.assertEqual(self.trainer.call_args.kwargs["env"]["WANDB_MODE"], "offline")

    def test_slurm_forwards_the_download_root_to_the_job(self):
        root = self.tmp / "download"
        for task in ("Office/coffee", "Supermarket/mop"):
            meta = root / task / "meta"
            meta.mkdir(parents=True)
            (meta / "info.json").write_text('{"codebase_version":"v3.0","total_frames":24}')
        self.args = ["--dataset", str(root)]
        with patch.dict(os.environ, DATA_ROOT=str(self.tmp)):
            command = self.launch("act", "--slurm", "--steps", "2345")
        self.assertEqual(command[0], "sbatch")
        self.assertEqual(self.trainer.call_args.kwargs["env"]["DATASET_DIR"], str(root))
        self.assert_options(command[command.index("--") + 1:], {"--steps": "2345"})

    def test_gpu_override_only_affects_the_current_invocation(self):
        for policy, flag, two_gpus, one_gpu in (
            ("psi0", "--train.max_training_steps", "3000", "5000"),
            ("dreamzero", "max_steps", "5000", "10000"),
        ):
            with self.subTest(policy=policy):
                key = f"{policy.upper()}_NPROC_PER_NODE"
                os.environ[key] = "1"
                options = ["--epochs", "0.5", "--batch-size", "5"]
                override = self.launch(policy, "--num-gpus=2", *options)
                self.assert_options(override, {"--nproc_per_node": "2", flag: two_gpus})
                self.assertEqual(self.trainer.call_args.kwargs["env"][key], "2")
                inherited = self.launch(policy, *options)
                self.assert_options(inherited, {"--nproc_per_node": "1", flag: one_gpu})

    def test_gr00t_accumulation_changes_steps_but_not_the_global_batch(self):
        command = self.launch("gr00t", "--num-gpus", "2", "--batch-size", "5", "--epochs", "0.5",
                              "--", "--gradient-accumulation-steps=2")
        self.assert_options(command, {"--global-batch-size": "10", "--max-steps": "3000"})
        native = self.launch("gr00t", "--num-gpus", "2", "--epochs", "0.5", "--", "--global-batch-size=10")
        self.assert_options(native, {"--global-batch-size": "10", "--max-steps": "5000"})

    def test_dreamzero_records_the_command_and_rejects_changed_noise_on_retry(self):
        from behavior_humanoid_policy.policy.dreamzero.checkpoint import LORA_TARGETS

        os.environ["BHP_STATE_NOISE"] = "0.125"
        command = self.launch("dreamzero", "--num-gpus", "2", "--steps", "100",
                              "--", "action_head_cfg.config.lora_rank=8")
        path = self.tmp / "dreamzero" / "dreamzero_run_metadata.json"
        original = path.read_bytes()
        saved = json.loads(original)
        self.assertEqual(saved["command"], command)
        self.assertEqual(saved["training"]["lora_rank"], 8)
        self.assertEqual(saved["training"]["lora_target_modules"], LORA_TARGETS)
        self.assertNotIn("task_prompts", saved)
        self.assertEqual(saved["state_noise_normalized_std"], 0.125)
        self.launch("dreamzero", "--steps", "101")
        self.assertEqual(path.read_bytes(), original)

        os.environ["BHP_STATE_NOISE"] = "0.25"
        with self.assertRaisesRegex(ValueError, "BHP_STATE_NOISE"):
            self.launch("dreamzero", "--steps", "102")
        self.trainer.assert_not_called()
        self.assertEqual(path.read_bytes(), original)

    def test_pi05_action_init_selects_the_same_base_for_training_and_the_snapshot(self):
        command = self.launch("pi05", "--num-gpus", "2", "--steps", "2345", "--", "--action_init", "new_expert")
        snapshot = json.loads((self.tmp / "pi05.pi05_init.json").read_text())
        self.assertEqual(snapshot["action_init"], "new_expert")
        self.assertTrue(snapshot["pretrained_path"].endswith("checkpoints/pi05_base_a80_newexpert"))
        self.assert_options(command, {"--policy.pretrained_path": snapshot["pretrained_path"], "--steps": "2345"})
        self.assertNotIn("--action_init", command)

    def test_invalid_and_duplicate_options_do_not_launch(self):
        for options in (
            ["--num-gpus", "0"], ["--batch-size", "-1"], ["--steps", "0"], ["--save-every", "0"],
            ["--epochs", "0"], ["--epochs", "nan"], ["--epochs", "inf"], ["--seed", "-1"],
            ["--resume-from", ""], ["--steps", "100", "--epochs", "2"], ["--steps", "100", "--steps=200"],
            ["--policy", "dreamzero", "--epochs", "2", "--", "max_steps=10"],
            ["--policy", "xr1", "--resume-from", "previous", "--", "--resume=other"],
        ):
            with self.subTest(options=options):
                with self.assertRaises(SystemExit) as exit_:
                    train_module().main([*self.args, "--output-dir", str(self.tmp / "out"), *options])
                self.assertEqual(exit_.exception.code, 2)
        self.trainer.assert_not_called()

    def test_gpu_preflight_rejects_more_than_the_visible_devices(self):
        with self.assertRaises(SystemExit) as exit_:
            train_module().main([*self.args, "--policy", "act", "--output-dir", str(self.tmp / "out"),
                                 "--num-gpus", "3", "--steps", "2345"])
        self.assertNotEqual(exit_.exception.code, 0)
        self.trainer.assert_not_called()

    def test_only_standard_conversion_manifests_reach_training(self):
        manifest = self.tmp / "dataset" / "conversion_manifest.json"
        for layout in ("rgb", "replay", "videos"):
            manifest.write_text(json.dumps({"embodiment": "behavior_humanoid", "camera_layout": layout}))
            self.launch("act", "--num-gpus", "1", "--steps", "2000")
        self.trainer.reset_mock()
        for data in ({"embodiment": "other"}, {"camera_layout": "other"}):
            manifest.write_text(json.dumps(data))
            for policy in TRAINING_CONFIGS:
                with self.subTest(data=data, policy=policy), self.assertRaisesRegex(ValueError, "unsupported training"):
                    build_train_command(manifest.parent, policy=policy, device="cpu")
            with self.assertRaises(SystemExit) as error:
                train_module().main([*self.args, "--policy", "act", "--slurm", "--dry-run"])
            self.assertEqual(error.exception.code, 2)
        self.trainer.assert_not_called()

    def test_unsupported_resume_records_are_checked_before_launch(self):
        run = self.tmp / "old run"
        checkpoint = run / "checkpoints" / "000010"
        (checkpoint / "pretrained_model").mkdir(parents=True)
        (checkpoint / "pretrained_model/train_config.json").write_text("{}")
        (checkpoint / "training_state").mkdir()
        (checkpoint / "training_state/training_step.json").write_text('{"step": 10}')
        name = "sim2real_regularization.json"
        for record in (run / name, self.tmp / f"{run.name}.{name}"):
            record.write_text('{"enabled": true}')
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "unsupported training profile"):
                build_train_command(self.tmp / "dataset", policy="act", extra_args=["--resume_from", str(checkpoint)])
            with self.assertRaises(SystemExit) as error:
                train_module().main([*self.args, "--policy", "act", "--resume-from", str(checkpoint),
                                     "--slurm", "--dry-run"])
            self.assertEqual(error.exception.code, 2)
            record.unlink()
        self.trainer.assert_not_called()
        (self.tmp / f"another.{name}").write_text('{"enabled": true}')
        (self.tmp / f"{run.name}.{name}").write_text('{"enabled": false}')
        self.assertIn("--resume=true", self.launch("act", "--resume-from", str(checkpoint), "--num-gpus", "1"))

    def test_a_copied_checkpoint_cannot_silently_change_training(self):
        checkpoint = self.tmp / "copy"
        (checkpoint / "pretrained_model").mkdir(parents=True)
        config = checkpoint / "pretrained_model/train_config.json"
        config.write_text(json.dumps({"dataset": {"image_transforms": {"tfs": {"s2r_crop": {}}}}}))
        (checkpoint / "run_config.json").write_text('{"sim2real_regularization": {}}')
        for policy, extra in (
            ("act", ["--resume_from", str(checkpoint), "--batch_size", "8"]),
            ("act", ["--resume=true", f"--config_path={config}"]),
            ("xr1", ["--resume", str(checkpoint)]),
        ):
            with self.subTest(policy=policy, extra=extra), self.assertRaisesRegex(ValueError, "unsupported training profile"):
                build_train_command(self.tmp / "dataset", policy=policy, extra_args=extra)

    def test_native_resume_and_automatic_retry_reject_unsupported_runs(self):
        run = self.tmp / "old"
        checkpoint = run / "experiment/checkpoint-10"
        checkpoint.mkdir(parents=True)
        (run / "sim2real_regularization.json").write_text('{"enabled": true}')
        with self.assertRaisesRegex(ValueError, "unsupported training profile"):
            build_train_command(self.tmp / "dataset", policy="gr00t", job_name="experiment", output_dir=run)
        with self.assertRaisesRegex(ValueError, "unsupported training profile"):
            build_train_command(self.tmp / "dataset", policy="psi0",
                                extra_args=["--train.resume_from_checkpoint", str(checkpoint)])

    def test_psi0_resume_matches_saved_ranks_to_the_requested_gpus(self):
        checkpoint = self.tmp / "old run" / "checkpoints" / "ckpt_10"
        checkpoint.mkdir(parents=True)
        for rank in range(2):
            (checkpoint / f"random_states_{rank}.pkl").touch()
        os.environ["PSI0_NPROC_PER_NODE"] = "1"
        write_task_table(self.tmp / "dataset", version="v2.0")
        command = self.launch("psi0", "--num-gpus", "2", "--resume-from", str(checkpoint))
        self.assert_options(command, {"--train.resume_from_checkpoint": str(checkpoint), "--nproc_per_node": "2"})

    def test_gr00t_resume_stages_optimizer_shards_for_the_requested_gpus(self):
        checkpoint = self.tmp / "old run" / "checkpoint-10"
        shards = checkpoint / "global_step10"
        shards.mkdir(parents=True)
        (checkpoint / "trainer_state.json").write_text('{"global_step": 10}')
        for rank in range(2):
            (shards / f"{rank}_optim_states.pt").touch()
        write_task_table(self.tmp / "dataset")
        self.launch("gr00t", "--job-name", "continued", "--num-gpus", "2", "--resume-from", str(checkpoint))
        resumed = self.tmp / "gr00t" / "continued" / checkpoint.name
        self.assertEqual((resumed / "trainer_state.json").read_text(), '{"global_step": 10}')
        self.assertEqual(len(list((resumed / shards.name).glob("*optim_states.pt"))), 2)


class TrainCommandTest(unittest.TestCase):
    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    @patch("behavior_humanoid_policy.train.resolve_device", return_value="cuda")
    def test_builds_local_lerobot_command(self, _device, _which) -> None:
        command = build_train_command(
            dataset_root=Path("/tmp/my_dataset"),
            policy="diffusion",
            device="auto",
            output_dir=Path("/tmp/out"),
            extra_args=["--", "--steps", "10"],
        )

        self.assertEqual(command[0], "/usr/bin/bhp-noisy-train")
        self.assertIn("--dataset.repo_id", command)
        self.assertIn("local/my_dataset", command)
        self.assertIn("--policy.type", command)
        self.assertIn("diffusion", command)
        self.assertIn("--policy.push_to_hub", command)
        self.assertIn("false", command)
        self.assertIn("--policy.horizon", command)
        self.assertEqual(command[command.index("--policy.horizon") + 1], "64")
        self.assertEqual(command[command.index("--policy.drop_n_last_frames") + 1], "31")
        self.assertEqual(command[-4:], ["--steps", "10", "--save_freq", "2"])

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_explicit_args_override_recipe_without_duplicate_flags(self, _which) -> None:
        command = build_train_command(
            dataset_root=Path("/tmp/my_dataset"),
            policy="diffusion",
            device="cpu",
            output_dir=Path("/tmp/out"),
            extra_args=["--steps", "25", "--policy.horizon=32"],
        )

        self.assertEqual(command.count("--steps"), 1)
        self.assertEqual(command[command.index("--steps") + 1], "25")
        self.assertNotIn("--policy.horizon", command)
        self.assertIn("--policy.horizon=32", command)

    def test_policy_configs_are_separate_and_validated(self) -> None:
        diffusion = get_training_config("diffusion")
        act = get_training_config("act")

        self.assertEqual(diffusion.horizon, 64)
        # horizon - n_action_steps - n_obs_steps + 1 = 64 - 32 - 2 + 1
        self.assertEqual(diffusion.drop_n_last_frames, 31)
        self.assertEqual(act.chunk_size, 60)
        self.assertIn("--policy.chunk_size", training_config_cli_args("act"))

        with self.assertRaisesRegex(ValueError, "No training config"):
            get_training_config("unknown")


class WandbStorageTest(unittest.TestCase):
    def test_lerobot_disables_wandb_and_model_artifacts_but_keeps_checkpoints(self):
        for name in LEROBOT_POLICIES:
            with self.subTest(policy=name):
                pairs = flag_pairs(training_config_cli_args(name))
                self.assertEqual(pairs["--wandb.enable"], "false")
                self.assertEqual(pairs["--wandb.disable_artifact"], "true")
                self.assertEqual(pairs["--save_checkpoint"], "true")

    def test_custom_trainers_do_not_receive_lerobot_artifact_flag(self):
        for name in set(TRAINING_CONFIGS) - set(LEROBOT_POLICIES):
            with self.subTest(policy=name):
                args = training_config_cli_args(name)
                self.assertFalse(any("disable_artifact" in arg for arg in args))

    def test_all_trainers_disable_inherited_transformers_model_uploads(self):
        for name, config in TRAINING_CONFIGS.items():
            with self.subTest(policy=name):
                env = {"WANDB_LOG_MODEL": "checkpoint", "WANDB_MODE": "online"}
                result = config.run_env(env)
                self.assertEqual(result["WANDB_LOG_MODEL"], "false")
                self.assertEqual(result["WANDB_MODE"], "online")
                self.assertEqual(env["WANDB_LOG_MODEL"], "checkpoint")


class Pi05RecipeTest(unittest.TestCase):
    def test_overrides_replace_the_recipe_flags_once(self):
        extra = ["--steps", "1000", "--policy.max_action_dim", "96"]
        merged = merge_config_args(training_config_cli_args("pi05"), extra)
        pairs = flag_pairs(merged)
        self.assertEqual(pairs["--steps"], "1000")
        self.assertEqual(pairs["--policy.max_action_dim"], "96")
        self.assertEqual(merged.count("--steps"), 1)
        self.assertEqual(merged.count("--policy.max_action_dim"), 1)

    def test_registered(self) -> None:
        self.assertIn("pi05", TRAINING_CONFIGS)
        self.assertIsInstance(get_training_config("pi05"), pi05.TrainingConfig)

    def test_recipe_cli_args(self) -> None:
        pairs = flag_pairs(training_config_cli_args("pi05"))

        # The dimensions this whole experiment turns on.
        self.assertEqual(pairs["--policy.max_action_dim"], "80")
        self.assertEqual(pairs["--policy.max_state_dim"], "48")
        # fp32 weights (trained under bf16 autocast) with gradient checkpointing; end to end
        # (nothing frozen) by default.
        self.assertEqual(pairs["--policy.dtype"], "float32")
        self.assertEqual(pairs["--policy.train_expert_only"], "false")
        self.assertEqual(pairs["--policy.freeze_vision_encoder"], "false")
        self.assertEqual(pairs["--policy.gradient_checkpointing"], "true")
        self.assertEqual(pairs["--policy.chunk_size"], "50")
        self.assertEqual(pairs["--policy.optimizer_betas"], "[0.9,0.95]")
        # Re-defaulted shared fields stay TOP-LEVEL, not --policy.*.
        self.assertEqual(pairs["--batch_size"], "128")
        self.assertEqual(pairs["--steps"], "30000")
        self.assertEqual(pairs["--wandb.project"], "behavior-humanoid-policy")
        self.assertNotIn("--policy.batch_size", pairs)
        # Weights come from the baked local checkpoint, never --policy.path.
        # The default action_init's base: fresh projections, pretrained expert and VLM.
        self.assertTrue(pairs["--policy.pretrained_path"].endswith("checkpoints/pi05_base_a80_newproj"))
        # Consumed by the launcher (build_train_command), so recipe pairs carry it here only.
        self.assertEqual(pairs["--action_init"], "new_projections")
        self.assertNotIn("--policy.path", pairs)

    def test_scratch_mode_drops_pretrained_flag(self) -> None:
        args = policy_cli_args(pi05.TrainingConfig(pretrained_path=None))
        self.assertNotIn("--policy.pretrained_path", flag_pairs(args))

    def test_validate_rejects_bad_values(self) -> None:
        cases = {
            "dtype": {"dtype": "float16"},
            "n_action_steps": {"n_action_steps": 60},  # > chunk_size 50
            "max_action_dim": {"max_action_dim": 0},
            "tokenizer_max_length": {"tokenizer_max_length": 10},
            "decay_lr": {"scheduler_decay_lr": 1.0},  # > optimizer_lr
        }
        for name, kwargs in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                pi05.TrainingConfig(**kwargs).validate()

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    @patch("behavior_humanoid_policy.train.resolve_device", return_value="cuda")
    def test_build_train_command_and_overrides(self, _device, _which) -> None:
        command = build_train_command(
            dataset_root=Path("/tmp/my_dataset"),
            policy="pi05",
            device="auto",
            output_dir=Path("/tmp/out"),
            extra_args=["--policy.max_action_dim=96"],
        )

        self.assertIn("--policy.type", command)
        self.assertEqual(command[command.index("--policy.type") + 1], "pi05")
        self.assertNotIn("--policy.path", command)
        # The recipe pair is dropped in favour of the explicit override.
        self.assertNotIn("--policy.max_action_dim", command)
        self.assertIn("--policy.max_action_dim=96", command)


MULTI_GPU = ["accelerate", "launch", "--num_processes", "2", "--mixed_precision", "no", "train.py"]


class Pi05PrecisionTest(unittest.TestCase):
    """fp32 weights + bf16 autocast: a bf16-stored weight loses every update below half a
    bf16 step (at lr 2.5e-5, any weight above ~0.013), so pi0.5 keeps its weights fp32."""

    def test_autocast_follows_the_effective_dtype(self) -> None:
        recipe = pi05.TrainingConfig
        self.assertEqual(recipe.mixed_precision(training_config_cli_args("pi05")), "bf16")
        self.assertEqual(recipe.mixed_precision(["--policy.dtype", "bfloat16"]), "no")
        self.assertEqual(recipe.mixed_precision(["--policy.dtype=bfloat16"]), "no")
        for policy in ("act", "diffusion"):
            self.assertEqual(TRAINING_CONFIGS[policy].mixed_precision(training_config_cli_args(policy)), "no")

    @patch("behavior_humanoid_policy.train.resolve_device", return_value="cuda")
    def test_the_launch_carries_the_mode(self, _device) -> None:
        def build(policy, *extra):
            with patch("behavior_humanoid_policy.train.lerobot_executable",
                       side_effect=lambda *_a, **_k: list(MULTI_GPU)):
                command = build_train_command(dataset_root=Path("/tmp/my_dataset"), policy=policy,
                                              output_dir=Path("/tmp/out"), extra_args=list(extra))
            return command[command.index("--mixed_precision") + 1]

        self.assertEqual(build("pi05"), "bf16")
        self.assertEqual(build("pi05", "--policy.dtype", "bfloat16"), "no")  # the old behaviour
        self.assertEqual(build("act"), "no")

    def test_accelerate_autocasts_and_fp32_weights_take_small_updates(self) -> None:
        import os
        import torch
        try:
            from accelerate import Accelerator
            from accelerate.state import AcceleratorState
        except ImportError:
            self.skipTest("needs accelerate")
        with patch.dict(os.environ, {"ACCELERATE_MIXED_PRECISION": "bf16"}):
            AcceleratorState._reset_state(True)
            try:
                accelerator = Accelerator(cpu=True)
                self.assertEqual(accelerator.mixed_precision, "bf16")  # what main() relies on, one GPU
                layer = torch.nn.Linear(4, 4, bias=False)
                torch.nn.init.constant_(layer.weight, 0.02)
                optimizer = torch.optim.AdamW(layer.parameters(), lr=2.5e-5, weight_decay=0.0)
                layer, optimizer = accelerator.prepare(layer, optimizer)
                for _ in range(10):
                    with accelerator.autocast():
                        # prepare() hands outputs back in fp32; the matmul itself ran in bf16.
                        self.assertTrue(torch.is_autocast_enabled("cpu"))
                        self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
                        out = layer(torch.ones(2, 4))
                    accelerator.backward(out.float().sum())
                    optimizer.step()
                    optimizer.zero_grad()
                weight = accelerator.unwrap_model(layer).weight
                self.assertEqual(weight.dtype, torch.float32)
                self.assertTrue(torch.allclose(weight, torch.full_like(weight, 0.02 - 10 * 2.5e-5), atol=1e-6))
                # The same ten updates on a bf16-stored weight round away entirely.
                bf16 = torch.full((4, 4), 0.02, dtype=torch.bfloat16)
                for _ in range(10):
                    bf16 = bf16 - 2.5e-5
                self.assertTrue(torch.equal(bf16, torch.full((4, 4), 0.02, dtype=torch.bfloat16)))
            finally:
                AcceleratorState._reset_state(True)


class Pi05CompactProjectionTest(unittest.TestCase):
    def test_widen_and_reinitialize_real_safetensors_to_78_columns(self):
        try:
            import torch
            from safetensors.torch import load_file, save_file
            from behavior_humanoid_policy.policy.pi05 import prepare_base
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "model.safetensors"
            width = 16
            save_file({"action_in_proj.weight": torch.ones(width, 32),
                       "action_in_proj.bias": torch.ones(width),
                       "action_out_proj.weight": torch.ones(32, width),
                       "action_out_proj.bias": torch.ones(32)}, str(path))
            prepare_base.widen_action_head(path, 78)
            header, _, offset = prepare_base.read_header(path)
            prepare_base.overwrite_tensors(path, prepare_base.fresh_tensors(header, "new_projections", 0),
                                           header, offset)
            tensors = load_file(path)
            self.assertEqual(tuple(tensors["action_in_proj.weight"].shape), (width, 78))
            self.assertEqual(tuple(tensors["action_out_proj.weight"].shape), (78, width))
            self.assertEqual(tuple(tensors["action_out_proj.bias"].shape), (78,))
            self.assertTrue(torch.count_nonzero(tensors["action_in_proj.weight"][:, 32:]) > 0)
            self.assertTrue(torch.count_nonzero(tensors["action_out_proj.weight"][32:]) > 0)


class Pi05PreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = write_dataset(Path(self._tmp.name) / "ds")
        self.addCleanup(self._tmp.cleanup)

    def test_dataset_dims_accepts_matching_dataset(self) -> None:
        pi05.check_dataset_dims(self.root, 80, 48)

    def test_dataset_dims_rejects_narrow_action_head(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_action_dim=32 does not match"):
            pi05.check_dataset_dims(self.root, 32, 48)

    def test_dataset_dims_rejects_oversized_state_dim(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_state_dim=64 does not match"):
            pi05.check_dataset_dims(self.root, 80, 64)

    def test_pi05_uses_the_datasets_projection_width(self) -> None:
        compact = write_dataset(Path(self._tmp.name) / "compact", action_dim=78, state_dim=46)
        command = build_train_command(
            compact, policy="pi05", device="cpu", output_dir=Path(self._tmp.name) / "run",
            extra_args=["--steps", "2000"])
        pairs = flag_pairs(command[command.index("--dataset.repo_id"):])
        self.assertEqual(pairs["--policy.max_action_dim"], "78")
        self.assertEqual(pairs["--policy.max_state_dim"], "46")
        self.assertTrue(pairs["--policy.pretrained_path"].endswith("pi05_base_a78_newproj"))

    def test_dataset_dims_rejects_padded_action_head(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_action_dim=96 does not match"):
            pi05.check_dataset_dims(self.root, 96, 48)

    def test_quantile_stats_required(self) -> None:
        pi05.check_quantile_stats(self.root)
        bare = write_dataset(Path(self._tmp.name) / "bare", quantiles=False)
        with self.assertRaisesRegex(ValueError, "q01"):
            pi05.check_quantile_stats(bare)

    def test_quantile_stats_validate_with_and_without_a_recorded_digest(self) -> None:
        published = write_dataset(Path(self._tmp.name) / "published", exact=False)
        pi05.check_quantile_stats(published)
        path = published / "meta/stats.json"
        original = json.loads(path.read_text())
        for field, invalid in (("count", [3]), ("q01", [0]), ("q99", [1] * 80),
                               ("max", [float("nan")] * 80), ("max", [2] * 80)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                path.write_text(json.dumps({**original, "action": {**original["action"], field: invalid}}))
                pi05.check_quantile_stats(published)
        stats = self.root / "meta" / "stats.json"
        stats.write_text(stats.read_text().replace("0.0", "1.0", 1))
        with self.assertRaisesRegex(ValueError, "changed after"):
            pi05.check_quantile_stats(self.root)

    def test_processor_steps_must_resolve_in_the_installed_lerobot(self) -> None:
        """A registry name LeRobot lacks only fails after the 3.6B model has loaded."""
        registry = types.SimpleNamespace(names={"tokenizer_processor", "delta_actions_processor"})

        def get(name):
            if name not in registry.names:
                raise KeyError(name)

        processor = types.ModuleType("lerobot.processor")
        processor.ProcessorStepRegistry = types.SimpleNamespace(get=get)
        modules = {"lerobot": types.ModuleType("lerobot"), "lerobot.processor": processor,
                   "lerobot.policies": types.ModuleType("lerobot.policies"),
                   "lerobot.policies.pi05": types.ModuleType("lerobot.policies.pi05"),
                   "lerobot.policies.pi05.processor_pi05": types.ModuleType("processor_pi05")}
        ckpt = Path(self._tmp.name) / "ckpt"
        ckpt.mkdir()
        (ckpt / "policy_preprocessor.json").write_text(json.dumps({"steps": [
            {"registry_name": "tokenizer_processor"}, {"registry_name": "relative_actions_processor"}]}))
        with patch.dict(sys.modules, modules):
            self.assertEqual(pi05.unresolved_processor_steps(ckpt),
                             ["policy_preprocessor.json:relative_actions_processor"])
            (ckpt / "policy_preprocessor.json").write_text(json.dumps({"steps": [
                {"registry_name": "tokenizer_processor"}, {"registry_name": "delta_actions_processor"}]}))
            self.assertEqual(pi05.unresolved_processor_steps(ckpt), [])
        self.assertEqual(pi05.PROCESSOR_ALIASES["relative_actions_processor"], "delta_actions_processor")

    def test_pretrained_source_requires_bake_marker(self) -> None:
        incomplete = Path(self._tmp.name) / "ckpt"
        incomplete.mkdir()
        (incomplete / "model.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "policy.pi05.prepare_base"):
            pi05.check_pretrained_source(str(incomplete), max_action_dim=80, tokenizer_max_length=300)

    def test_pretrained_source_catches_silent_drift(self) -> None:
        baked = Path(self._tmp.name) / "baked"
        baked.mkdir()
        (baked / "model.safetensors").touch()
        (baked / "policy_preprocessor.json").write_text(
            json.dumps({"steps": [{"registry_name": "tokenizer_processor", "config": {"max_length": 200}}]}),
            encoding="utf-8",
        )
        (baked / pi05.PROVENANCE_FILENAME).write_text(
            json.dumps({"max_action_dim": 80, "action_init": "new_projections"}), encoding="utf-8")

        # The baked max_length is what takes effect at runtime, so drift must be loud.
        with self.assertRaisesRegex(ValueError, "max_length=200"):
            pi05.check_pretrained_source(str(baked), max_action_dim=80, tokenizer_max_length=300)
        with self.assertRaisesRegex(ValueError, "baked with max_action_dim=80"):
            pi05.check_pretrained_source(str(baked), max_action_dim=96, tokenizer_max_length=200)

    def test_other_policies_have_a_noop_preflight(self) -> None:
        for policy in ("diffusion", "act"):
            with self.subTest(policy):
                self.assertIsNone(get_training_config(policy).preflight(self.root))

    @patch("behavior_humanoid_policy.train.subprocess.run")
    def test_dry_run_skips_preflight(self, mock_run) -> None:
        from behavior_humanoid_policy import train

        def explode(_dataset_root):
            raise AssertionError("preflight must not run for --dry-run")

        with patch.object(pi05.TrainingConfig, "preflight", explode):
            train.main(
                ["--dataset", str(self.root), "--policy", "pi05", "--dry-run"]
            )
        mock_run.assert_not_called()


class LocalDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    @patch("behavior_humanoid_policy.train.resolve_device", return_value="cuda")
    def test_local_mode_output_is_unchanged(self, _device, _which) -> None:
        command = build_train_command(
            dataset_root=Path("/tmp/my_dataset"),
            policy="diffusion",
            device="auto",
            output_dir=Path("/tmp/out"),
        )

        self.assertEqual(
            command[:11],
            [
                "/usr/bin/bhp-noisy-train",
                "--dataset.repo_id",
                "local/my_dataset",
                "--dataset.root",
                str(Path("/tmp/my_dataset").resolve()),
                "--policy.type",
                "diffusion",
                "--policy.device",
                "cuda",
                "--policy.push_to_hub",
                "false",
            ],
        )

    @patch("behavior_humanoid_policy.train.subprocess.run")
    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_pi05_leaves_lerobots_output_dir_absent(self, _which, run) -> None:
        train = train_module()
        from v3_fixture import write_v3

        dataset = write_v3(self.tmp / "ds")
        (dataset / "conversion_manifest.json").unlink()
        (dataset / "meta/stats_provenance.json").unlink()
        before = {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
        output = self.tmp / "run" / "train"
        seen: dict[str, bool] = {}

        def lerobot_train(*_args, **_kwargs):
            seen["output_exists"] = output.exists()
            return types.SimpleNamespace(returncode=0)

        run.side_effect = lerobot_train
        with patch.object(pi05.TrainingConfig, "preflight") as preflight:
            try:
                train.main(["--dataset", str(dataset), "--policy", "pi05",
                            "--output-dir", str(output)])
            except SystemExit as exit_:
                self.assertIn(exit_.code, (0, None))

        preflight.assert_called_once_with(dataset.resolve())
        self.assertIs(seen.get("output_exists"), False)
        self.assertEqual({p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}, before)
        self.assertFalse((output.parent / ".train.language").exists())
        self.assertFalse((output.parent / "training_stage_language.json").exists())
        self.assertNotIn("BHP_LANGUAGE", run.call_args.kwargs["env"])

    @patch("behavior_humanoid_policy.train.subprocess.run")
    def test_model_output_cannot_write_into_the_input_dataset(self, run):
        from v3_fixture import write_v3

        dataset = write_v3(self.tmp / "data")
        alias = self.tmp / "alias"
        alias.symlink_to(dataset, target_is_directory=True)
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as exc, contextlib.redirect_stderr(stderr):
            train_module().main(["--policy", "pi05", "--dataset", str(dataset),
                                 "--output-dir", str(alias / "run" / "train")])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("outside the input dataset", stderr.getvalue())
        self.assertFalse((dataset / "run").exists())
        run.assert_not_called()

    @patch("behavior_humanoid_policy.train.subprocess.run")
    def test_language_option_is_removed_for_all_policies(self, run) -> None:
        for policy in TRAINING_CONFIGS:
            for mode in ("full_task", "substage"):
                stderr = io.StringIO()
                with (self.subTest(policy=policy, mode=mode), self.assertRaises(SystemExit) as exc,
                      contextlib.redirect_stderr(stderr)):
                    train_module().main(["--dataset", str(self.tmp / "ds"), "--policy", policy,
                                         "--output-dir", str(self.tmp / "train"), "--language", mode])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--language", stderr.getvalue())
        run.assert_not_called()

    @patch("behavior_humanoid_policy.train.subprocess.run")
    def test_no_launch_on_invalid_plain_v3_instruction_or_frame_index(self, run):
        from v3_fixture import write_v3
        import pyarrow as pa
        import pyarrow.parquet as pq

        for fault in ("text", "index"):
            with self.subTest(fault=fault):
                dataset = write_v3(self.tmp / fault, instruction="make_coffee" if fault == "text" else None)
                (dataset / "conversion_manifest.json").unlink()
                (dataset / "meta/stats_provenance.json").unlink()
                if fault == "index":
                    path = next((dataset / "data").glob("*/*.parquet"))
                    table = pq.read_table(path)
                    column = table.schema.get_field_index("task_index")
                    pq.write_table(table.set_column(column, "task_index", pa.array([1] * len(table))), path)
                with self.assertRaises(SystemExit) as err, contextlib.redirect_stderr(io.StringIO()):
                    train_module().main(["--dataset", str(dataset), "--policy", "pi05",
                                         "--output-dir", str(self.tmp / "train")])
                self.assertEqual(err.exception.code, 2)
                run.assert_not_called()


class JobNameTest(unittest.TestCase):
    RUN_ID = "pick_up_box_from_workstation_to_shelf__diffusion__20260831-035931"

    def head(self, job_name: str) -> list[str]:
        """The fixed block, ahead of the recipe args. Frozen on purpose."""
        return [
            "/usr/bin/bhp-noisy-train",
            "--dataset.repo_id",
            "local/my_dataset",
            "--dataset.root",
            str(Path("/tmp/my_dataset").resolve()),
            "--policy.type",
            "diffusion",
            "--policy.device",
            "cpu",
            "--policy.push_to_hub",
            "false",
            "--output_dir",
            str(Path("/tmp/out").resolve()),
            "--job_name",
            job_name,
        ]

    def tail(self, job_name: str) -> list[str]:
        """The recipe tail as the launcher composes it: --epochs becomes steps and a save interval."""
        config = TRAINING_CONFIGS["diffusion"].defaults_for(multitask=False)
        sized = resolve_checkpoint_interval(config, resolve_epochs(config, [], Path("/tmp/my_dataset")))
        recipe = drop_overridden(
            with_derived_wandb_project(policy_cli_args(config), "diffusion", job_name), [EPOCHS_FLAG])
        return merge_config_args(recipe, sized)

    def build(self, **kwargs) -> list[str]:
        return build_train_command(
            dataset_root=Path("/tmp/my_dataset"),
            policy="diffusion",
            device="cpu",
            output_dir=Path("/tmp/out"),
            **kwargs,
        )

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_omitting_it_reproduces_todays_command_byte_for_byte(self, _which) -> None:
        expected = self.head("out") + self.tail("out")
        for command in (self.build(), self.build(job_name=None)):
            self.assertEqual(command[:len(self.head("out"))], self.head("out"))
            self.assertEqual(len(command), len(expected))
            differing = [i for i, (a, b) in enumerate(zip(command, expected)) if a != b]
            # Only the project may differ, and only because it embeds the current time.
            self.assertTrue(
                all(command[i - 1] == "--wandb.project" for i in differing), differing)

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_explicit_job_name_replaces_the_output_dir_name(self, _which) -> None:
        command = self.build(job_name=self.RUN_ID)
        self.assertEqual(command, self.head(self.RUN_ID) + self.tail(self.RUN_ID))
        self.assertEqual(command[command.index("--job_name") + 1], self.RUN_ID)
        self.assertEqual(command.count("--job_name"), 1)

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_only_the_job_name_and_its_derived_project_move(self, _which) -> None:
        """Two tokens track the run id: the wandb RUN name and the wandb PROJECT.

        The project is derived from the run id's timestamp so a project, a run
        directory and a SLURM job all carry the same stamp. Nothing else may shift.
        """
        default = self.build()
        overridden = self.build(job_name=self.RUN_ID)
        self.assertEqual(len(default), len(overridden))
        differing = [i for i, (a, b) in enumerate(zip(default, overridden)) if a != b]
        self.assertEqual(
            differing,
            [default.index("--job_name") + 1, default.index("--wandb.project") + 1])
        self.assertEqual(overridden[default.index("--wandb.project") + 1],
                         "behavior-humanoid-policy-pick_up_box_from_workstation_to_shelf-diffusion-20260831-035931")

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_blank_job_name_falls_back_to_the_output_dir_name(self, _which) -> None:
        for blank in ("", "   ", None):
            with self.subTest(blank=blank):
                self.assertEqual(self.build(job_name=blank), self.build())

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_pair_invariant_holds_with_the_override_present(self, _which) -> None:
        # Two tokens, never --job_name=value: merge_config_args and flag_pairs
        # both walk the command in strides of 2.
        for policy in LEROBOT_POLICIES:
            for job_name in (None, self.RUN_ID):
                with self.subTest(policy=policy, job_name=job_name):
                    command = build_train_command(
                        policy=policy,
                        device="cpu",
                        output_dir=Path("/tmp/out"),
                        extra_args=["--", "--steps", "10"],
                        dataset_root=Path("/tmp/my_dataset"),
                        job_name=job_name,
                    )
                    pairs = flag_pairs(command[1:])
                    self.assertEqual(pairs["--job_name"], job_name or "out")
                    self.assertEqual(pairs["--steps"], "10")
                    self.assertFalse(
                        any(token.startswith("--job_name=") for token in command)
                    )

    @patch("behavior_humanoid_policy.train.lerobot_executable", side_effect=lambda *_a, **_k: ["/usr/bin/bhp-noisy-train"])
    def test_cli_passes_the_explicit_or_default_run_name(self, _which) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = write_dataset(Path(tmp) / "task")
            for options, expected in (([], "out"), (["--job-name", self.RUN_ID], self.RUN_ID)):
                with self.subTest(options=options), contextlib.redirect_stdout(io.StringIO()) as buffer:
                    train_module().main([
                        "--dataset", str(dataset), "--policy", "act", "--output-dir", str(Path(tmp) / "out"),
                        "--dry-run", *options,
                    ])
                    echoed = buffer.getvalue().split()
                    self.assertEqual(echoed[echoed.index("--job_name") + 1], expected)


def train_module():
    from behavior_humanoid_policy import train

    return train


if __name__ == "__main__":
    unittest.main()


class WandbProjectTest(unittest.TestCase):
    RUN_ID = "mop_supermarket_floor__act__20260913-051220"

    def test_policy_and_run_stamp(self) -> None:
        self.assertEqual(wandb_project_for("act", self.RUN_ID),
                         "behavior-humanoid-policy-mop_supermarket_floor-act-20260913-051220")
        self.assertEqual(wandb_project_for("diffusion", self.RUN_ID),
                         "behavior-humanoid-policy-mop_supermarket_floor-diffusion-20260913-051220")

    def test_two_runs_of_one_policy_are_separate_projects(self) -> None:
        first = wandb_project_for("act", "t__act__20260913-051220")
        second = wandb_project_for("act", "t__act__20260914-090000")
        self.assertNotEqual(first, second)

    def test_hand_run_output_dir_stamp_is_accepted(self) -> None:
        """default_output_dir stamps with an underscore; run_ids use a dash."""
        self.assertEqual(wandb_project_for("act", "my_dataset_act_20260913_051220"),
                         "behavior-humanoid-policy-act-20260913-051220")

    def test_no_stamp_falls_back_to_now(self) -> None:
        got = wandb_project_for("act", "out")
        self.assertTrue(got.startswith("behavior-humanoid-policy-act-"), got)
        self.assertRegex(got, r"-\d{8}-\d{6}$")

    def test_only_the_recipe_flag_is_rewritten(self) -> None:
        args = ["--steps", "100", "--wandb.project", "old-name", "--batch_size", "64"]
        got = with_derived_wandb_project(args, "act", self.RUN_ID)
        self.assertEqual(got[3], "behavior-humanoid-policy-mop_supermarket_floor-act-20260913-051220")
        self.assertEqual(got[:3] + got[4:], args[:3] + args[4:])

    def test_gr00ts_dashed_flag_is_rewritten_too(self) -> None:
        args = ["--wandb-project", "old-name"]
        self.assertEqual(with_derived_wandb_project(args, "gr00t", self.RUN_ID),
                         ["--wandb-project", "behavior-humanoid-policy-mop_supermarket_floor-gr00t-20260913-051220"])

    def test_two_tasks_of_one_policy_are_separate_projects(self) -> None:
        """The point of including the task: one policy trained on two tasks no longer
        dumps both sets of curves into a single project."""
        self.assertNotEqual(
            wandb_project_for("act", "mop_supermarket_floor__act__20260913-051220"),
            wandb_project_for("act", "checkout_grocery__act__20260913-051220"))

    def test_a_very_long_task_trims_the_task_not_the_stamp(self) -> None:
        """wandb caps a project name at 128 chars. The stamp and policy are what make
        the name unique, so a truncated stamp would collide across runs."""
        got = wandb_project_for("diffusion", "x" * 200 + "__diffusion__20260913-051220")
        self.assertLessEqual(len(got), 128)
        self.assertTrue(got.endswith("-diffusion-20260913-051220"), got)
        self.assertTrue(got.startswith("behavior-humanoid-policy-x"), got[:40])

    def test_the_longest_real_task_fits_comfortably(self) -> None:
        longest = "pick_grocery_from_refrigerator_low_level_to_cart"
        got = wandb_project_for("diffusion", f"{longest}__diffusion__20260913-051220")
        self.assertLess(len(got), 128)
        self.assertIn(longest, got)
