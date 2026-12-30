"""``epochs``: training length as passes over the dataset, turned into each trainer's steps."""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.policy._shared import round_up_to_thousands  # noqa: E402
from behavior_humanoid_policy.policy import TRAINING_CONFIGS, act, gr00t, pi05, psi0, xr1  # noqa: E402
from behavior_humanoid_policy.policy._shared import dataset_total_frames  # noqa: E402
from behavior_humanoid_policy.train import (  # noqa: E402
    EPOCHS_FLAG,
    build_train_command,
    resolve_checkpoint_interval,
    resolve_epochs,
)

#: The pick_grocery_from_left_shelf_to_cart wrist dataset: 200 episodes x 29.4154 s x 50 fps.
FRAMES = 294_154
RELEASE_VIEWS = ("left", "right", "wrist_left", "wrist_right")
WRIST_VIEWS = ("left", "wrist_left", "wrist_right")

#: Examples per optimizer step for every recipe at its plain field defaults (``recipe()``), with
#: no GPU-count env set. See run_effective_batch for actual training runs.
DEFAULT_EFFECTIVE_BATCH = {
    "act": 512,  # per GPU, one GPU
    "diffusion": 384,  # per GPU, one GPU
    "pi05": 128,  # per GPU, one H200
    "gr00t": 256,  # global batch x accumulation 1
    "psi0": 288 * 2 * 4,  # per GPU x PSI0_NPROC_PER_NODE default 2 x accumulation 4
    "dreamzero": 1 * 4 * 1,  # per device x num_gpus 4 x accumulation 1
    "xr1": 32 * 2 * 2,  # per GPU x 2 GPUs x accumulation 2
}

GPU_ENV = ("PSI0_NPROC_PER_NODE", "DREAMZERO_NPROC_PER_NODE", "PSI0_HOLDOUT_VAL")

#: Default training length per recipe: 60 epochs for ACT, 100 for Diffusion, 20 for VLA fine-tuning,
#: 15 for XR1 single-task, and DreamZero still counts steps.
DEFAULT_EPOCHS = {"act": 60.0, "diffusion": 100.0, "pi05": 20.0, "gr00t": 20.0, "psi0": 20.0,
                  "xr1": 15.0, "dreamzero": None}


def run_effective_batch(name: str) -> int:
    """Examples per step of a single-task run: the recipe's H200 config."""
    return TRAINING_CONFIGS[name].defaults_for(multitask=False).effective_batch()


def write_dataset(root: Path, frames: int = FRAMES, *, views: tuple[str, ...] = RELEASE_VIEWS) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    features = {f"observation.images.{view}": {"dtype": "video", "shape": [224, 224, 3]} for view in views}
    (root / "meta" / "info.json").write_text(
        json.dumps({"total_frames": frames, "features": features, "fps": 50}), encoding="utf-8"
    )
    return root


def expected_steps(epochs: float, frames: int, batch: int) -> int:
    return round_up_to_thousands(math.ceil(epochs * frames / batch))


class EpochsTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = write_dataset(self.tmp / "ds")
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in GPU_ENV:
            os.environ.pop(name, None)
        # resolve_epochs logs its arithmetic to stderr for the Slurm log.
        quiet = patch("sys.stderr", io.StringIO())
        quiet.start()
        self.addCleanup(quiet.stop)


class ResolveEpochsTest(EpochsTestCase):
    def test_recipe_default_epochs(self) -> None:
        self.assertEqual(set(DEFAULT_EPOCHS), set(TRAINING_CONFIGS))
        for name, config_type in TRAINING_CONFIGS.items():
            with self.subTest(policy=name):
                self.assertEqual(config_type().epochs, DEFAULT_EPOCHS[name])

    def test_default_epochs_size_the_run(self) -> None:
        for name, config_type in TRAINING_CONFIGS.items():
            with self.subTest(policy=name):
                config = config_type()
                args = resolve_epochs(config, ["--seed", "3"], self.root)
                if DEFAULT_EPOCHS[name] is None:
                    self.assertEqual(args, ["--seed", "3"])
                    continue
                steps_flag = config_type.flag_for("steps")
                self.assertEqual(args[:2], ["--seed", "3"])
                self.assertEqual(args[args.index(steps_flag) + 1],
                                 str(expected_steps(DEFAULT_EPOCHS[name], FRAMES, config.effective_batch())))

    def test_explicit_steps_win_over_default_epochs(self) -> None:
        for name in ("act", "gr00t", "psi0", "xr1"):
            with self.subTest(policy=name):
                config_type = TRAINING_CONFIGS[name]
                args = [config_type.flag_for("steps"), "1234"]
                self.assertEqual(resolve_epochs(config_type(), list(args), self.root), args)

    def test_effective_batch_matches_each_trainer(self) -> None:
        self.assertEqual(set(DEFAULT_EFFECTIVE_BATCH), set(TRAINING_CONFIGS))
        for name, batch in DEFAULT_EFFECTIVE_BATCH.items():
            with self.subTest(policy=name):
                config = TRAINING_CONFIGS[name]()
                self.assertEqual(config.effective_batch(), batch)
                steps_flag = type(config).flag_for("steps")
                args = resolve_epochs(config, [EPOCHS_FLAG, "10"], self.root)
                self.assertEqual(args[:2], [steps_flag, str(expected_steps(10, FRAMES, batch))])

    def test_overrides_change_the_effective_batch(self) -> None:
        cases = [
            ("act", ["--batch_size", "128"], {}, 128),
            ("gr00t", ["--gradient-accumulation-steps", "2"], {}, 512),
            ("xr1", ["--num_gpus=4"], {}, 32 * 4 * 2),
            ("psi0", [], {"PSI0_NPROC_PER_NODE": "4"}, 288 * 4 * 4),
            ("dreamzero", ["per_device_train_batch_size=2"], {"DREAMZERO_NPROC_PER_NODE": "2"}, 2 * 2),
        ]
        for name, overrides, env, batch in cases:
            with self.subTest(policy=name), patch.dict(os.environ, env):
                config = TRAINING_CONFIGS[name]()
                args = resolve_epochs(config, [*overrides, EPOCHS_FLAG, "3"], self.root)
                self.assertEqual(args[-1], str(expected_steps(3, FRAMES, batch)))
                self.assertEqual(args[: len(overrides)], overrides)

    def test_wrist_recipe_sizes_the_run_by_its_own_effective_batch(self) -> None:
        # The wrist recipe is the shared H200 config (992 per GPU on 4 GPUs) at the plain epochs.
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        config = act.TrainingConfig.for_dataset(wrist)
        self.assertEqual((config.batch_size, config.num_gpus, config.epochs), (992, 4, act.TrainingConfig().epochs))
        args = resolve_epochs(config, [EPOCHS_FLAG, "10"], wrist)
        self.assertEqual(args, ["--steps", str(expected_steps(10, FRAMES, 992 * 4))])

    def test_fractional_epochs_round_up(self) -> None:
        args = resolve_epochs(act.TrainingConfig(), ["--epochs=0.5"], self.root)
        self.assertEqual(args, ["--steps", str(math.ceil(0.5 * FRAMES / 512))])

    def test_explicit_epochs_win_over_the_recipe_default(self) -> None:
        config = replace(act.TrainingConfig(), epochs=2.0)
        self.assertEqual(resolve_epochs(config, [], self.root)[1], str(expected_steps(2, FRAMES, 512)))
        self.assertEqual(
            resolve_epochs(config, [EPOCHS_FLAG, "4"], self.root)[1], str(expected_steps(4, FRAMES, 512))
        )

    def test_epochs_and_steps_together_are_refused(self) -> None:
        for name, steps_flag in (("act", "--steps"), ("gr00t", "--max-steps"), ("psi0", "--train.max_training_steps")):
            with self.subTest(policy=name), self.assertRaisesRegex(ValueError, "not both"):
                resolve_epochs(TRAINING_CONFIGS[name](), [EPOCHS_FLAG, "5", steps_flag, "100"], self.root)

    def test_bad_epochs_are_refused(self) -> None:
        for args, message in (([EPOCHS_FLAG], "needs a value"), ([EPOCHS_FLAG, "0"], "positive"),
                              ([EPOCHS_FLAG, "-2"], "positive")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                resolve_epochs(act.TrainingConfig(), args, self.root)

    def test_pi05_decay_follows_the_derived_steps(self) -> None:
        steps = str(expected_steps(10, FRAMES, 128))
        args = resolve_epochs(pi05.TrainingConfig(), [EPOCHS_FLAG, "10"], self.root)
        self.assertEqual(args, ["--steps", steps, "--policy.scheduler_decay_steps", steps])
        # An explicit decay length is the user's, not the launcher's.
        args = resolve_epochs(
            pi05.TrainingConfig(), ["--policy.scheduler_decay_steps", "50000", EPOCHS_FLAG, "10"], self.root
        )
        self.assertEqual(args, ["--policy.scheduler_decay_steps", "50000", "--steps", steps])

    def test_pi05_warmup_longer_than_the_run_is_refused(self) -> None:
        tiny = write_dataset(self.tmp / "tiny", frames=1_000)
        with self.assertRaisesRegex(ValueError, "warmup"):
            resolve_epochs(pi05.TrainingConfig(), [EPOCHS_FLAG, "1"], tiny)

    def test_psi0_counts_the_val_split_it_trains_on(self) -> None:
        root = write_dataset(self.tmp / "psi0" / "task", frames=900)
        val = write_dataset(self.tmp / "psi0" / "task_val", frames=100)
        self.assertEqual(psi0.TrainingConfig.training_frames(root), 900)
        for directory, split in ((root, "train"), (val, "val")):
            manifest = dict(input="/v3", output=str(directory), val_output=str(val), split=split)
            (directory / "conversion_manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(psi0.TrainingConfig.training_frames(root), 1_000)
        with patch.dict(os.environ, {"PSI0_HOLDOUT_VAL": "1"}):
            self.assertEqual(psi0.TrainingConfig.training_frames(root), 900)

    def test_psi0_rejects_overlapping_legacy_splits(self) -> None:
        root = write_dataset(self.tmp / "psi0" / "task", frames=900)
        val = write_dataset(self.tmp / "psi0" / "task_val", frames=100)
        for directory, split in ((root, "train"), (val, "val")):
            manifest = dict(input="/v3", output=str(directory), val_output=str(val), split=split,
                            episodes=[{"source_episode_index": 8}])
            (directory / "conversion_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            psi0.TrainingConfig.training_frames(root)

    def test_dataset_without_total_frames_is_an_error(self) -> None:
        empty = self.tmp / "empty"
        (empty / "meta").mkdir(parents=True)
        (empty / "meta" / "info.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "total_frames"):
            dataset_total_frames(empty)
        with self.assertRaises(FileNotFoundError):
            dataset_total_frames(self.tmp / "missing")


class CommandTest(EpochsTestCase):
    def test_lerobot_commands_reject_either_missing_wrist(self) -> None:
        for missing in ("wrist_left", "wrist_right"):
            views = tuple(view for view in RELEASE_VIEWS if view != missing)
            root = write_dataset(self.tmp / missing, views=views)
            for policy in ("act", "diffusion", "pi05"):
                with self.subTest(policy=policy, missing=missing), self.assertRaisesRegex(ValueError, missing):
                    build_train_command(root, policy=policy, device="cpu", output_dir=self.tmp / policy)

    def test_explicit_step_batch_and_save_overrides_reach_each_trainer_once(self) -> None:
        for name in ("act", "diffusion", "pi05", "gr00t", "psi0", "xr1"):
            with self.subTest(policy=name):
                flag = TRAINING_CONFIGS[name].flag_for
                values = {flag("steps"): "250", flag("batch_size"): "32", flag("save_freq"): "2500"}
                if flag("log_freq"):
                    values[flag("log_freq")] = "8"
                if name == "xr1":
                    values["--resource_report_dir"] = str(self.tmp / "report")
                command = build_train_command(
                    self.root, policy=name, device="cpu", output_dir=self.tmp / name,
                    extra_args=[token for pair in values.items() for token in pair],
                )
                for key, value in values.items():
                    self.assertEqual(command.count(key), 1, key)
                    self.assertEqual(command[command.index(key) + 1], value)

    def test_epochs_reach_every_trainer_as_its_steps_flag(self) -> None:
        for name, config_type in TRAINING_CONFIGS.items():
            with self.subTest(policy=name):
                extra = [EPOCHS_FLAG, "10"]
                command = build_train_command(
                    self.root, policy=name, device="cpu", output_dir=self.tmp / f"out-{name}", extra_args=extra
                )
                self.assertFalse(any("epochs" in token for token in command), command)
                steps = str(expected_steps(10, FRAMES, run_effective_batch(name)))
                flag = config_type.flag_for("steps")
                if name == "dreamzero":  # Hydra key=value tokens
                    self.assertEqual([t for t in command if t.startswith("max_steps=")], [f"max_steps={steps}"])
                else:
                    self.assertEqual(command.count(flag), 1)
                    self.assertEqual(command[command.index(flag) + 1], steps)

    def test_a_recipe_default_epochs_is_never_sent_to_the_trainer(self) -> None:
        @dataclass(frozen=True)
        class EpochAct(act.TrainingConfig):
            epochs: float | None = 2.0

        with patch.dict(TRAINING_CONFIGS, {"act": EpochAct}):
            command = build_train_command(self.root, policy="act", device="cpu", output_dir=self.tmp / "out")
        self.assertNotIn(EPOCHS_FLAG, command)
        self.assertEqual(command.count("--steps"), 1)
        batch = EpochAct.defaults_for(multitask=False).effective_batch()
        self.assertEqual(command[command.index("--steps") + 1], str(expected_steps(2, FRAMES, batch)))


class NonLerobotWristDefaultsTest(EpochsTestCase):

    PSI0_EXPECTED = {"batch_size": "400", "gradient_accumulation_steps": "2",
                          "num_workers": "8", "learning_rate": "0.000118"}
    PSI0_FLAGS = {"batch_size": "--train.train_batch_size",
                  "gradient_accumulation_steps": "--train.gradient_accumulation_steps",
                  "num_workers": "--data.num_workers", "learning_rate": "--train.learning_rate"}

    def command(self, root: Path, extra: list[str] | None = None) -> list[str]:
        return build_train_command(root, policy="psi0", device="cpu", output_dir=self.tmp / "out",
                                   extra_args=extra or [])

    def values(self, command: list[str]) -> dict[str, str]:
        for flag in self.PSI0_FLAGS.values():
            self.assertEqual(command.count(flag), 1, flag)
        return {name: command[command.index(flag) + 1] for name, flag in self.PSI0_FLAGS.items()}

    def test_extra_right_eye_does_not_change_the_h200_recipe(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        release = self.values(self.command(self.root))
        self.assertEqual(release, self.PSI0_EXPECTED)
        self.assertEqual(release, self.values(self.command(wrist)))

    def test_wrist_epochs_use_the_wrist_effective_batch(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        config = psi0.TrainingConfig.for_dataset(wrist)
        self.assertEqual(config.effective_batch(), 400 * 4 * 2)  # per GPU x 4 GPUs x accumulation 2
        command = self.command(wrist, [EPOCHS_FLAG, "10"])
        flag = "--train.max_training_steps"
        self.assertEqual(command.count(flag), 1)
        self.assertEqual(command[command.index(flag) + 1], str(expected_steps(10, FRAMES, 400 * 4 * 2)))

    def test_explicit_override_still_wins_on_a_wrist_dataset(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        values = self.values(self.command(wrist, ["--train.train_batch_size", "48"]))
        self.assertEqual(values["batch_size"], "48")


class CheckpointIntervalTest(EpochsTestCase):
    """Every run saves CHECKPOINTS_PER_RUN checkpoints: the interval is ceil(steps / 5)."""

    def test_interval_is_a_fifth_of_the_steps(self) -> None:
        for name, config_type in TRAINING_CONFIGS.items():
            with self.subTest(policy=name):
                save_flag = config_type.flag_for("save_freq")
                steps_flag = config_type.flag_for("steps")
                args = resolve_checkpoint_interval(config_type(), [steps_flag, "4405"])
                self.assertEqual(args, [steps_flag, "4405", save_flag, str(math.ceil(4405 / 5))])

    def test_interval_follows_the_recipe_steps_when_none_are_passed(self) -> None:
        config = act.TrainingConfig()
        args = resolve_checkpoint_interval(config, [])
        self.assertEqual(args, ["--save_freq", str(round_up_to_thousands(math.ceil(config.steps / 5)))])

    def test_explicit_interval_is_kept(self) -> None:
        self.assertEqual(resolve_checkpoint_interval(act.TrainingConfig(), ["--save_freq", "500"]),
                         ["--save_freq", "500"])

    def test_built_command_saves_five_times_over_the_epoch_steps(self) -> None:
        for name in ("act", "gr00t", "psi0", "xr1"):
            with self.subTest(policy=name):
                command = build_train_command(self.root, policy=name, device="cpu", output_dir=self.tmp / name)
                if name == "act":
                    steps_flag, save_flag = "--steps", "--save_freq"
                else:
                    config_type = TRAINING_CONFIGS[name]
                    steps_flag, save_flag = config_type.flag_for("steps"), config_type.flag_for("save_freq")
                self.assertEqual(command.count(save_flag), 1)
                steps = expected_steps(DEFAULT_EPOCHS[name], FRAMES, run_effective_batch(name))
                self.assertEqual(command[command.index(steps_flag) + 1], str(steps))
                self.assertEqual(command[command.index(save_flag) + 1], str(round_up_to_thousands(math.ceil(steps / 5))))

    def test_trainers_keep_all_five(self) -> None:
        self.assertEqual(gr00t.TrainingConfig().save_total_limit, 5)
        self.assertEqual(psi0.TrainingConfig().max_checkpoints_to_keep, 5)
        self.assertEqual(xr1.TrainingConfig().save_total_limit, 5)


class Gr00tWristDefaultsTest(EpochsTestCase):

    GR00T_EXPECTED = {"num_gpus": "4", "batch_size": "1536",
                          "learning_rate": "0.000122", "num_workers": "8"}
    GR00T_FLAGS = {"num_gpus": "--num-gpus", "batch_size": "--global-batch-size",
                   "learning_rate": "--learning-rate", "num_workers": "--dataloader-num-workers"}

    def command(self, root: Path, extra: list[str] | None = None) -> list[str]:
        return build_train_command(root, policy="gr00t", device="cpu", output_dir=self.tmp / "out",
                                   extra_args=extra or [])

    def values(self, command: list[str]) -> dict[str, str]:
        for flag in self.GR00T_FLAGS.values():
            self.assertEqual(command.count(flag), 1, flag)
        return {name: command[command.index(flag) + 1] for name, flag in self.GR00T_FLAGS.items()}

    def test_extra_right_eye_does_not_change_the_h200_recipe(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        release = self.values(self.command(self.root))
        self.assertEqual(release, self.GR00T_EXPECTED)
        self.assertEqual(release, self.values(self.command(wrist)))

    def test_wrist_epochs_use_the_wrist_global_batch(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        self.assertEqual(gr00t.TrainingConfig.for_dataset(wrist).effective_batch(), 1536)  # global batch
        command = self.command(wrist, [EPOCHS_FLAG, "10"])
        self.assertEqual(command.count("--max-steps"), 1)
        self.assertEqual(command[command.index("--max-steps") + 1], str(expected_steps(10, FRAMES, 1536)))

    def test_explicit_override_still_wins_on_a_wrist_dataset(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        self.assertEqual(self.values(self.command(wrist, ["--global-batch-size", "96"]))["batch_size"], "96")


class Xr1WristDefaultsTest(EpochsTestCase):
    """XR1 runs through the same non-lerobot path; a wrist dataset gets the shared H200 config."""

    def command(self, root: Path, extra: list[str] | None = None) -> list[str]:
        return build_train_command(root, policy="xr1", device="cpu", output_dir=self.tmp / "out",
                                   extra_args=extra or [])

    def value(self, command: list[str], flag: str) -> str:
        self.assertEqual(command.count(flag), 1, flag)
        return command[command.index(flag) + 1]

    def test_wrist_dataset_gets_the_wrist_config(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        command = self.command(wrist)
        for flag, expected in (("--num_gpus", "4"), ("--batch_size", "64"), ("--gradient_accumulation_steps", "1"),
                               ("--learning_rate", "2.8e-05"), ("--min_learning_rate", "7e-06")):
            with self.subTest(flag=flag):
                self.assertEqual(self.value(command, flag), expected)

    def test_extra_right_eye_does_not_change_the_h200_config(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        release, wrist_command = self.command(self.root), self.command(wrist)
        for flag in ("--num_gpus", "--batch_size", "--gradient_accumulation_steps",
                     "--learning_rate", "--min_learning_rate"):
            with self.subTest(flag=flag):
                self.assertEqual(self.value(release, flag), self.value(wrist_command, flag))

    def test_wrist_epochs_use_the_wrist_effective_batch(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        self.assertEqual(xr1.TrainingConfig.for_dataset(wrist).effective_batch(), 64 * 4 * 1)
        command = self.command(wrist, [EPOCHS_FLAG, "5"])
        self.assertEqual(self.value(command, "--steps"), str(expected_steps(5, FRAMES, 64 * 4 * 1)))

    def test_explicit_override_still_wins_on_a_wrist_dataset(self) -> None:
        wrist = write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        self.assertEqual(self.value(self.command(wrist, ["--batch_size", "8"]), "--batch_size"), "8")


if __name__ == "__main__":
    unittest.main()


class ResumeTest(EpochsTestCase):
    """--resume_from continues a LeRobot checkpoint into a new output directory."""

    def checkpoint(self, step: int = 25_000) -> Path:
        ckpt = self.tmp / "old" / "checkpoints" / f"{step:06d}"
        (ckpt / "pretrained_model").mkdir(parents=True)
        (ckpt / "pretrained_model" / "train_config.json").write_text("{}")
        (ckpt / "training_state").mkdir()
        (ckpt / "training_state" / "training_step.json").write_text(json.dumps({"step": step}))
        return ckpt

    def command(self, extra: list[str], policy: str = "act", root: Path | None = None) -> list[str]:
        dataset = root or write_dataset(self.tmp / "wrist", views=WRIST_VIEWS)
        return build_train_command(dataset, policy=policy, device="cpu",
                                   output_dir=self.tmp / "new", extra_args=extra)

    def test_resume_continues_into_the_new_output_dir_to_the_epoch_target(self) -> None:
        ckpt = self.checkpoint(2_000)  # before the 60-epoch target of 5000 steps
        (ckpt / "pretrained_model" / "train_config.json").write_text(
            json.dumps({"num_workers": 16, "wandb": {"enable": True}}))
        command = self.command(["--resume_from", str(ckpt)])
        value = lambda flag: command[command.index(flag) + 1]
        # LeRobot's resume check only reads the "--config_path=<path>" form.
        self.assertIn(f"--config_path={ckpt / 'pretrained_model' / 'train_config.json'}", command)
        self.assertNotIn("--config_path", command)
        self.assertIn("--resume=true", command)
        self.assertEqual(value("--output_dir"), str(self.tmp / "new"))
        steps = expected_steps(DEFAULT_EPOCHS["act"], FRAMES, 992 * 4)  # ACT wrist: 992 per GPU on 4 GPUs
        self.assertEqual(value("--steps"), str(steps))
        self.assertEqual(value("--save_freq"), str(round_up_to_thousands(math.ceil(steps / 5))))
        self.assertEqual(value("--wandb.enable"), "false")
        self.assertEqual(value("--num_workers"), "8")
        self.assertIn("--wandb.run_id", command)
        for flag in ("--policy.type", "--batch_size", "--dataset.root", "--resume_from", EPOCHS_FLAG):
            self.assertNotIn(flag, command)  # the saved config supplies the recipe

    def test_train_file_resumes_a_language_policy(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src"

        ckpt = self.checkpoint(1)
        result = subprocess.run(
            [sys.executable, str(src / "behavior_humanoid_policy" / "train.py"),
             "--policy", "pi05", "--device", "cpu", "--dataset", str(self.root),
             "--output-dir", str(self.tmp / "new"),
             "--dry-run", "--", "--resume_from", str(ckpt)],
            env=dict(os.environ, PYTHONPATH=str(src)), cwd=self.tmp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"--config_path={ckpt / 'pretrained_model' / 'train_config.json'}", result.stdout)
        self.assertIn("--resume=true", result.stdout)

    def test_resume_logs_into_the_wandb_run_the_checkpoint_recorded(self) -> None:
        ckpt = self.checkpoint(2_000)
        (ckpt / "pretrained_model" / "train_config.json").write_text(json.dumps({"wandb": {"run_id": "abc123xy"}}))
        command = self.command(["--resume_from", str(ckpt), "--wandb.enable", "true", "--num_workers", "2"])
        self.assertEqual(command[command.index("--wandb.enable") + 1], "true")
        self.assertEqual(command[command.index("--num_workers") + 1], "2")
        self.assertEqual(command[command.index("--wandb.run_id") + 1], "abc123xy")
        # An older checkpoint without a recorded id still gets a fresh one.
        (ckpt / "pretrained_model" / "train_config.json").write_text("{}")
        command = self.command(["--resume_from", str(ckpt)])
        self.assertNotEqual(command[command.index("--wandb.run_id") + 1], "abc123xy")

    def test_target_must_be_past_the_checkpoint(self) -> None:
        ckpt = self.checkpoint()
        with self.assertRaisesRegex(ValueError, "past the checkpoint"):
            self.command(["--resume_from", str(ckpt), "--steps", "20000"])

    def test_a_directory_without_training_state_is_refused(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.command(["--resume_from", str(self.tmp)])

    def test_a_recipe_without_resume_support_refuses_it(self) -> None:
        # XR1 continues through its own --resume; GR00T and Psi0 take resume_from.
        with self.assertRaisesRegex(ValueError, "not supported by xr1"):
            self.command(["--resume_from", str(self.checkpoint())], policy="xr1")
