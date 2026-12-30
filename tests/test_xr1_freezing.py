from dataclasses import asdict
import itertools
from pathlib import Path
import unittest

from behavior_humanoid_policy.policy import training_config_cli_args
from behavior_humanoid_policy.policy.xr1 import TrainingConfig
from behavior_humanoid_policy.policy.xr1.model import freeze_backbones, validate_freeze_resume
from behavior_humanoid_policy.policy.xr1.trainer import parse_args


FLAGS = ("freeze_language_backbone", "freeze_vision_encoder")


class FreezeConfigTests(unittest.TestCase):
    def test_freeze_flags_roundtrip_through_the_training_command(self):
        for language, vision in itertools.product((False, True), repeat=2):
            overrides = dict(zip(FLAGS, (language, vision)))
            command = TrainingConfig.build_command(
                dataset_root=Path("/dataset"),
                output_dir=Path("/output"), job_name="fixture",
                recipe_args=training_config_cli_args("xr1"),
                extra_args=[token for name, value in overrides.items()
                            for token in ("--" + name, str(value).lower())],
            )
            _, recipe = parse_args(command[command.index("--dataset"):])
            for name, value in overrides.items():
                self.assertIs(getattr(recipe, name), value)
                self.assertIs(asdict(recipe)[name], value)

    def test_end_to_end_10k_defaults_match_training_cli(self):
        expected = dict(steps=10_000, batch_size=32, num_gpus=2,
                        gradient_accumulation_steps=2, num_workers=8, prefetch_factor=4, save_freq=2_000,
                        save_total_limit=5, wandb_enable=False,
                        freeze_language_backbone=False, freeze_vision_encoder=False)
        command = TrainingConfig.build_command(
            dataset_root=Path("/dataset"),
            output_dir=Path("/output"), job_name="fixture",
            recipe_args=training_config_cli_args("xr1"), extra_args=[],
        )
        _, recipe = parse_args(command[command.index("--dataset"):])
        for name, value in expected.items():
            self.assertEqual(getattr(TrainingConfig(), name), value, name)
            self.assertEqual(getattr(recipe, name), value, name)
        self.assertEqual(recipe.batch_size * recipe.num_gpus *
                         recipe.gradient_accumulation_steps * recipe.steps, 1_280_000)

    def test_resume_requires_same_freeze_settings(self):
        validate_freeze_resume({}, TrainingConfig(
            freeze_language_backbone=False, freeze_vision_encoder=False))
        for language, vision in itertools.product((False, True), repeat=2):
            recipe = TrainingConfig(**dict(zip(FLAGS, (language, vision))))
            validate_freeze_resume(asdict(recipe), recipe)
            for name in FLAGS:
                changed = {**asdict(recipe), name: not getattr(recipe, name)}
                with self.assertRaisesRegex(ValueError, f"change {name}"):
                    validate_freeze_resume(changed, recipe)
            if language or vision:
                with self.assertRaisesRegex(ValueError, "optimizer state is incompatible"):
                    validate_freeze_resume({}, recipe)


class FreezeGradientTests(unittest.TestCase):
    def test_independent_freezes_preserve_robot_gradients_and_checkpoint_keys(self):
        import torch
        from torch import nn

        # Same module boundaries as the pinned XR1; intentionally tiny and CPU-only.
        for language, vision in itertools.product((False, True), repeat=2):
            with self.subTest(language=language, vision=vision):
                model = nn.Module()
                model.vlm = nn.Module()
                model.vlm.model = nn.Module()
                model.vlm.model.language_model = nn.Sequential(nn.Linear(3, 3))
                model.vlm.model.language_model.embedding = nn.Embedding(4, 3)
                model.vlm.model.language_model.embedding.requires_grad_(False)
                model.vlm.model.visual = nn.Linear(3, 3)
                model.vlm.lm_head = nn.Linear(3, 3)
                model.state_projector_choice = nn.Linear(3, 3)
                model.action_output_layer = nn.Linear(3, 1)
                with torch.no_grad():
                    for p in model.parameters():
                        p.fill_(0.1)
                before = {k: v.clone() for k, v in model.state_dict().items()}
                report = freeze_backbones(model,
                    freeze_language_backbone=language, freeze_vision_encoder=vision)
                self.assertEqual(before.keys(), model.state_dict().keys())
                for name, p in model.named_parameters():
                    expected = not (
                        ".embedding." in name
                        or (language and ("language_model" in name or "lm_head" in name))
                        or (vision and ".visual." in name)
                    )
                    self.assertEqual(p.requires_grad, expected, name)
                    self.assertTrue(torch.equal(p, before[name]), name)
                self.assertEqual(report["trainable_parameters"], sum(
                    p.numel() for p in model.parameters() if p.requires_grad))
                self.assertEqual(report["total_parameters"], sum(p.numel() for p in model.parameters()))
                optimizer = torch.optim.SGD(
                    [p for p in model.parameters() if p.requires_grad], lr=0.01)
                inputs = torch.ones(2, 3)
                hidden = model.vlm.model.language_model[0](
                    model.state_projector_choice(inputs) + model.vlm.model.visual(inputs))
                loss = model.action_output_layer(hidden).square().mean()
                loss.backward()
                # No no_grad/detach: robot input projections train even with both frozen.
                self.assertGreater(model.state_projector_choice.weight.grad.abs().sum().item(), 0)
                self.assertGreater(model.action_output_layer.weight.grad.abs().sum().item(), 0)
                if not vision:
                    self.assertGreater(model.vlm.model.visual.weight.grad.abs().sum().item(), 0)
                optimizer.step()
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertIsNone(p.grad, name)
                        self.assertTrue(torch.equal(p, before[name]), name)
                self.assertFalse(torch.equal(model.state_projector_choice.weight,
                    before["state_projector_choice.weight"]))
                model.load_state_dict(before, strict=True)


if __name__ == "__main__":
    unittest.main()
