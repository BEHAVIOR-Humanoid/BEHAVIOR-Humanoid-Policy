from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.policy import (  # noqa: E402
    TRAINING_CONFIGS, act, diffusion, dreamzero, gr00t, pi05, policy_cli_args, psi0, xr1,
)
from behavior_humanoid_policy.policy._shared import arg_value  # noqa: E402


@contextmanager
def recipe_file(policy):
    recipe = policy.TrainingConfig.RECIPE
    source = files(policy).joinpath("train.yaml")
    with tempfile.TemporaryDirectory() as tmp, patch.dict(vars(recipe)):
        recipe.__dict__.pop("values", None)
        path = Path(tmp) / "train.yaml"
        path.write_bytes(source.read_bytes())
        with patch("behavior_humanoid_policy.policy._recipe.files", return_value=path.parent):
            yield path


class TrainingRecipesTest(unittest.TestCase):
    def test_all_recipes_validate_in_both_modes(self):
        for name, cls in TRAINING_CONFIGS.items():
            for multitask in (False, True):
                with self.subTest(policy=name, multitask=multitask):
                    cls.defaults_for(multitask=multitask).validate()

    def test_yaml_edits_reach_each_native_trainer(self):
        from behavior_humanoid_policy.train import build_train_command

        lerobot = ("--batch_size", "--policy.optimizer_lr", "--save_freq")
        flags = {
            act: lerobot, diffusion: lerobot, pi05: lerobot,
            gr00t: ("--global-batch-size", "--learning-rate", "--save-steps"),
            psi0: ("--train.train_batch_size", "--train.learning_rate", "--train.checkpointing_steps"),
            xr1: ("--batch_size", "--learning_rate", "--save_freq"),
            dreamzero: ("--per_device_train_batch_size", "--training_args.learning_rate", "--save_steps"),
        }
        self.assertEqual({module.TrainingConfig for module in flags}, set(TRAINING_CONFIGS.values()))
        for module, (batch, lr, save) in flags.items():
            name = module.__name__.split(".")[-1]
            with self.subTest(policy=name), recipe_file(module) as path:
                data = yaml.safe_load(path.read_text())
                data["training"]["batch_size"] = 16
                lr_key = "optimizer_lr" if "optimizer_lr" in data["training"] else "learning_rate"
                data["training"][lr_key] = 6.75e-5
                data["multitask"]["save_freq"] = 777
                path.write_text(yaml.safe_dump(data))
                root = path.parent / "dataset"
                (root / "meta").mkdir(parents=True)
                features = {f"observation.images.{k}": {"dtype": "video"} for k in ("left", "wrist_left", "wrist_right")}
                (root / "meta/info.json").write_text(json.dumps({"total_frames": 320000, "fps": 50, "features": features}))
                (root / "conversion_manifest.json").write_text(json.dumps({
                    "episodes": [{"activity": "make_coffee"}, {"activity": "wash_toilet"}],
                }))
                command = build_train_command(root, policy=name, device="cuda", output_dir=path.parent / "out")
                self.assertEqual(arg_value(command, batch), "16")
                self.assertEqual(float(arg_value(command, lr)), 6.75e-5)
                self.assertEqual(arg_value(command, save), "777")

    def test_file_values_overrides_and_python_defaults(self):
        with recipe_file(act) as path:
            data = yaml.safe_load(path.read_text())
            data["training"].update(batch_size=24, optimizer_lr="3e-5", num_gpus=1)
            data["multitask"].update(batch_size=16, save_freq=300)
            path.write_text(yaml.safe_dump(data))
            single = act.TrainingConfig.for_dataset(None)
            multi = act.TrainingConfig.defaults_for(multitask=True)
            self.assertEqual((single.effective_batch(), multi.effective_batch()), (24, 16))
            self.assertEqual(multi.save_freq, 300)
            args = policy_cli_args(multi)
            self.assertEqual(float(args[args.index("--policy.optimizer_lr") + 1]), 3e-5)
            self.assertEqual(single.with_arg_overrides(["--batch_size", "4"]).batch_size, 4)
            self.assertEqual(act.TrainingConfig().batch_size, 512)
            self.assertEqual(replace(single, batch_size=5).batch_size, 5)
        self.assertEqual(act.TrainingConfig.for_dataset(None).batch_size, 992)

    def test_sequence_fields_are_immutable(self):
        self.assertEqual(diffusion.TrainingConfig().down_dims, (512, 1024, 2048))
        self.assertEqual(pi05.TrainingConfig().optimizer_betas, (0.9, 0.95))

    def test_dreamzero_noise_reaches_trainer_environment(self):
        with recipe_file(dreamzero) as path:
            data = yaml.safe_load(path.read_text())
            data["training"]["state_noise"] = 0.12
            path.write_text(yaml.safe_dump(data))
            env = dreamzero.TrainingConfig.run_env
            self.assertEqual(env({})["BHP_STATE_NOISE"], "0.12")
            self.assertEqual(env({"BHP_STATE_NOISE": "0.07"})["BHP_STATE_NOISE"], "0.07")

    def test_invalid_fields_identify_the_recipe_and_setting(self):
        for policy, field, value in (
            (act, "batch_size", True),
            (act, "batc_size", 12),
            (act, "resume_from", "/tmp/old-run"),
            (act, "optimizer_lr", float("inf")),
            (pi05, "optimizer_betas", [0.9]),
            (pi05, "action_init", "invalid"),
        ):
            with self.subTest(field=field), recipe_file(policy) as path:
                data = yaml.safe_load(path.read_text())
                data["training"][field] = value
                path.write_text(yaml.safe_dump(data))
                with self.assertRaisesRegex(ValueError, rf"train.yaml: training\.{field}"):
                    policy.TrainingConfig()

    def test_duplicate_missing_and_unsafe_yaml_rejected(self):
        for content, error in (
            ("training: {}\ntraining: {}\n", "duplicate key"),
            ("training: {}\nmultitask: {}\nconstructor: {}\n", "missing training keys"),
            ("!!python/tuple [1, 2]", "constructor"),
        ):
            with self.subTest(content=content), recipe_file(act) as path:
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, error):
                    act.TrainingConfig()
