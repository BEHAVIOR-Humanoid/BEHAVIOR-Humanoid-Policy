import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import nn
from safetensors.torch import load_file, load_model, save_model

from behavior_humanoid_policy import train
from behavior_humanoid_policy.policy import TRAINING_CONFIGS, get_training_config
from behavior_humanoid_policy.policy._shared import ema_env
from behavior_humanoid_policy.train import build_train_command
from behavior_humanoid_policy.training.ema import (
    EMA, EMA_SHADOW, EMA_STATE, RAW_WEIGHTS, EmaSettings, install_lerobot_ema, settings_from_env,
)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 3)
        self.bn = nn.BatchNorm1d(4)
        self.head = nn.Linear(4, 3)
        self.frozen = nn.Linear(3, 3)
        self.frozen.requires_grad_(False)

    def forward(self, x):
        y = self.bn(self.conv(x)).mean(-1)
        return self.frozen(self.head(y))


def perturb(model, scale=0.1):
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * scale)


class ScheduleTest(unittest.TestCase):
    def test_decay_matches_the_reference_formula(self):
        """Diffusion Policy's EMAModel schedule (diffusion_policy/model/diffusion/ema_model.py)."""
        settings = EmaSettings()
        # At k = n**4 the default decay is exactly 1 - 1/n**3 until it hits the cap.
        for step, expected in ((0, 0), (1, 0), (16, 7 / 8), (256, 63 / 64), (10_000, 0.999),
                               (215_444, 0.9999), (10**7, 0.9999)):
            self.assertEqual(settings.decay(step), expected, step)
        for step in (2, 3, 10, 999, 215_443):
            self.assertAlmostEqual(settings.decay(step), 1 - step ** (-3 / 4), places=15)

        delayed = EmaSettings(max_decay=0.999, min_decay=0.1, power=2 / 3, inv_gamma=3.0, update_after_step=5)
        self.assertEqual([delayed.decay(k) for k in range(7)], [0.0] * 7)
        for step in range(7, 400, 7):
            self.assertAlmostEqual(delayed.decay(step), 1 - (3 / (step - 3)) ** (2 / 3), places=14)
        clipped = EmaSettings(max_decay=0.7, min_decay=0.4, power=0.5, inv_gamma=3.0, update_after_step=5)
        self.assertEqual([clipped.decay(k) for k in (6, 9, 15, 51)], [0.0, 0.4, 0.5, 0.7])

    def test_constant_decay_when_power_is_none(self):
        constant = EmaSettings(max_decay=0.99, power=None)
        self.assertEqual([constant.decay(s) for s in (0, 1, 100)], [0.99, 0.99, 0.99])
        delayed = EmaSettings(max_decay=0.99, power=None, update_after_step=2)
        self.assertEqual([delayed.decay(s) for s in (0, 1, 2, 3)], [0.0, 0.0, 0.99, 0.99])

    def test_settings_from_env(self):
        self.assertIsNone(settings_from_env({}))
        self.assertIsNone(settings_from_env({"BHP_EMA": "0"}))
        env = ema_env(get_training_config("diffusion"))
        self.assertEqual(settings_from_env(env).as_dict(), EmaSettings().as_dict())
        # pi0.5's fields, were it switched on, describe openpi's constant 0.99.
        pi05_on = ema_env(type(get_training_config("pi05"))(ema=True))
        self.assertEqual(settings_from_env(pi05_on).as_dict()["power"], None)
        self.assertEqual(settings_from_env(pi05_on).decay(0), 0.99)
        for bad in ({"BHP_EMA": "1", "BHP_EMA_MAX_DECAY": "1.0"}, {"BHP_EMA": "1", "BHP_EMA_POWER": "-1"}):
            with self.assertRaises(ValueError):
                settings_from_env(bad)


class UpdateTest(unittest.TestCase):
    def test_update_matches_reference_on_a_tiny_model(self):
        torch.manual_seed(0)
        model = Tiny()
        ema = EMA(model, EmaSettings())
        decays = [0.0] + [1 - k ** (-3 / 4) for k in range(1, 30)]
        history = []
        for decay in decays:
            perturb(model, scale=0.01)
            history.append({name: p.detach().clone() for name, p in model.named_parameters()})
            self.assertEqual(ema.step(model), decay)

        weights = [(1 - decay) * math.prod(decays[i + 1:]) for i, decay in enumerate(decays)]
        for name, param in model.named_parameters():
            if name.startswith(("bn.", "frozen.")):
                self.assertTrue(torch.equal(ema.shadow[name], param), name)
            else:
                expected = sum(w * state[name].double() for w, state in zip(weights, history))
                torch.testing.assert_close(ema.shadow[name], expected.float(), rtol=0, atol=1e-7)
            self.assertEqual(ema.shadow[name].dtype, torch.float32)
        self.assertEqual(ema.optimization_step, 30)
        # It averaged: the shadow differs from the live head weights.
        self.assertFalse(torch.equal(ema.shadow["head.weight"], model.head.weight))

    def test_batchnorm_and_frozen_parameters_are_copied(self):
        torch.manual_seed(1)
        model = Tiny()
        ema = EMA(model, EmaSettings(power=None, max_decay=0.9))
        perturb(model)
        model.bn.running_mean.add_(1.0)
        ema.step(model)
        for name in ("bn.weight", "bn.bias", "frozen.weight", "frozen.bias"):
            self.assertTrue(torch.equal(ema.shadow[name], dict(model.named_parameters())[name]), name)
        self.assertFalse(torch.equal(ema.shadow["conv.weight"], model.conv.weight))
        # Buffers are not shadowed: swapping in keeps the live running stats.
        self.assertNotIn("bn.running_mean", ema.shadow)
        raw = model.conv.weight.detach().clone()
        shadow = ema.shadow["conv.weight"].clone()
        backup = ema.swap_into(model)
        self.assertTrue(torch.equal(model.bn.running_mean, torch.ones(4)))
        self.assertTrue(torch.equal(model.conv.weight, shadow))
        ema.restore(model, backup)
        self.assertTrue(torch.equal(model.conv.weight, raw))
        self.assertTrue(torch.equal(ema.shadow["conv.weight"], shadow))
        # bf16 parameters are cast from the fp32 shadow and copied back.
        model.to(torch.bfloat16)
        raw = model.conv.weight.detach().clone()
        backup = ema.swap_into(model)
        self.assertTrue(torch.equal(model.conv.weight, shadow.to(torch.bfloat16)))
        ema.restore(model, backup)
        self.assertTrue(torch.equal(model.conv.weight, raw))
        self.assertEqual(ema.shadow["conv.weight"].dtype, torch.float32)

    def test_fp32_shadow_of_bf16_parameters(self):
        model = Tiny().to(torch.bfloat16)
        ema = EMA(model, EmaSettings())
        self.assertTrue(all(t.dtype == torch.float32 for t in ema.shadow.values()))


class FakeTrainer:
    """The three functions of lerobot.scripts.lerobot_train that training_ema wraps."""

    def __init__(self):
        self.saved_pretrained = []

    @staticmethod
    def update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator,
                      lr_scheduler=None, lock=None, rabc_weights_provider=None):
        optimizer.zero_grad()
        loss = policy(batch).pow(2).mean()
        loss.backward()
        optimizer.step()
        return train_metrics, None

    @staticmethod
    def save_checkpoint(checkpoint_dir, step, cfg, policy, optimizer, scheduler=None,
                        preprocessor=None, postprocessor=None):
        (checkpoint_dir / "pretrained_model").mkdir(parents=True, exist_ok=True)
        save_model(policy, str(checkpoint_dir / "pretrained_model" / "model.safetensors"))
        (checkpoint_dir / "training_state").mkdir(parents=True, exist_ok=True)
        torch.save(optimizer.state_dict(), checkpoint_dir / "training_state" / "optimizer.pt")
        (checkpoint_dir / "training_state" / "training_step.json").write_text(json.dumps({"step": step}))

    @staticmethod
    def load_training_state(checkpoint_dir, optimizer, scheduler):
        optimizer.load_state_dict(torch.load(checkpoint_dir / "training_state" / "optimizer.pt"))
        return json.loads((checkpoint_dir / "training_state" / "training_step.json").read_text())["step"], \
            optimizer, scheduler


ACCELERATOR = SimpleNamespace(is_main_process=True, unwrap_model=lambda model: model)


def batches(n, seed=5):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(8, 2, 6, generator=generator) for _ in range(n)]


def run(trainer, model, optimizer, data, *, start=0, resume=None):
    """LeRobot's train loop, reduced to what the hooks see."""
    step = start
    if resume is not None:
        step, optimizer, _ = trainer.load_training_state(resume, optimizer, None)
    for batch in data:
        trainer.update_policy(None, model, batch, optimizer, 0.0, accelerator=ACCELERATOR)
        step += 1
    return step


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = EmaSettings(power=0.75)

    def make(self, seed=3):
        torch.manual_seed(seed)
        model = Tiny()
        model.frozen.requires_grad_(True)  # train everything but BN through the optimizer
        return model, torch.optim.Adam(model.parameters(), lr=1e-2)

    def test_pretrained_model_holds_ema_weights_and_resume_continues_exactly(self):
        data = batches(12)
        # One uninterrupted run of 12 updates.
        straight = FakeTrainer()
        install_lerobot_ema(straight, self.settings)
        model, optimizer = self.make()
        run(straight, model, optimizer, data)
        reference_raw = {k: v.clone() for k, v in model.state_dict().items()}
        straight.save_checkpoint(checkpoint_dir=self.tmp / "straight", step=12, cfg=None, policy=model,
                                 optimizer=optimizer)

        # Seven updates, a checkpoint, then a fresh process resuming it for five more.
        first = FakeTrainer()
        install_lerobot_ema(first, self.settings)
        model, optimizer = self.make()
        expected_ema = EMA(model, self.settings)
        for batch in data[:7]:
            first.update_policy(None, model, batch, optimizer, 0.0, accelerator=ACCELERATOR)
            expected_ema.step(model)
        live_before = {k: v.clone() for k, v in model.state_dict().items()}
        checkpoint = self.tmp / "checkpoints" / "000007"
        first.save_checkpoint(checkpoint_dir=checkpoint, step=7, cfg=None, policy=model, optimizer=optimizer)
        # Saving leaves the live (raw) weights in the model.
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, live_before[key]), key)
        state = checkpoint / "training_state"
        self.assertTrue((state / RAW_WEIGHTS).is_file())
        self.assertEqual(json.loads((state / EMA_STATE).read_text())["optimization_step"], 7)
        self.assertFalse((state / EMA_SHADOW).exists())  # fp32: pretrained_model is the shadow
        pretrained = load_file(str(checkpoint / "pretrained_model" / "model.safetensors"))
        raw = load_file(str(state / RAW_WEIGHTS))
        for name, value in expected_ema.shadow.items():
            self.assertTrue(torch.equal(pretrained[name], value), name)
            self.assertTrue(torch.equal(raw[name], live_before[name]), name)
        self.assertFalse(torch.equal(pretrained["head.weight"], raw["head.weight"]))
        # Buffers in pretrained_model are the live ones.
        self.assertTrue(torch.equal(pretrained["bn.running_mean"], live_before["bn.running_mean"]))

        resumed = FakeTrainer()
        install_lerobot_ema(resumed, self.settings)
        model, optimizer = self.make(seed=99)  # LeRobot builds the policy from pretrained_model
        load_model(model, str(checkpoint / "pretrained_model" / "model.safetensors"))
        run(resumed, model, optimizer, data[7:], resume=checkpoint)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, reference_raw[key]), key)
        out = self.tmp / "resumed"
        resumed.save_checkpoint(checkpoint_dir=out, step=12, cfg=None, policy=model, optimizer=optimizer)
        self.assertEqual(json.loads((out / "training_state" / EMA_STATE).read_text())["optimization_step"], 12)
        expected = load_file(str(self.tmp / "straight" / "pretrained_model" / "model.safetensors"))
        actual = load_file(str(out / "pretrained_model" / "model.safetensors"))
        self.assertEqual(actual.keys(), expected.keys())
        for name, value in expected.items():
            self.assertTrue(torch.equal(actual[name], value), name)

    def test_bf16_parameters_keep_a_separate_fp32_shadow(self):
        trainer = FakeTrainer()
        install_lerobot_ema(trainer, self.settings)
        model, optimizer = self.make()
        model.to(torch.bfloat16)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        run(trainer, model, optimizer, [b.to(torch.bfloat16) for b in batches(3)])
        trainer.save_checkpoint(checkpoint_dir=self.tmp / "bf16", step=3, cfg=None, policy=model,
                                optimizer=optimizer)
        shadow = load_file(str(self.tmp / "bf16" / "training_state" / EMA_SHADOW))
        self.assertTrue(all(t.dtype == torch.float32 for t in shadow.values()))

    def test_ema_off_saves_raw_weights_but_still_resumes_an_ema_checkpoint(self):
        data = batches(4)
        on = FakeTrainer()
        install_lerobot_ema(on, self.settings)
        model, optimizer = self.make()
        run(on, model, optimizer, data[:2])
        checkpoint = self.tmp / "on"
        on.save_checkpoint(checkpoint_dir=checkpoint, step=2, cfg=None, policy=model, optimizer=optimizer)
        raw = load_file(str(checkpoint / "training_state" / RAW_WEIGHTS))

        off = FakeTrainer()
        install_lerobot_ema(off, None)
        model, optimizer = self.make(seed=42)
        load_model(model, str(checkpoint / "pretrained_model" / "model.safetensors"))
        off.load_training_state(checkpoint, optimizer, None)
        # The resume restores the raw weights before the first update.
        _, metrics = off.update_policy(None, model, data[2], optimizer, 0.0, accelerator=ACCELERATOR)
        self.assertNotIn("ema_decay", metrics or {})
        out = self.tmp / "off"
        off.save_checkpoint(checkpoint_dir=out, step=3, cfg=None, policy=model, optimizer=optimizer)
        for name in (RAW_WEIGHTS, EMA_STATE, EMA_SHADOW):
            self.assertFalse((out / "training_state" / name).exists())
        pretrained = load_file(str(out / "pretrained_model" / "model.safetensors"))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(pretrained[key], value), key)
        # It trained on from the raw weights, not the EMA ones: one Adam step from raw.
        expected, opt = self.make(seed=42)
        load_model(expected, str(checkpoint / "training_state" / RAW_WEIGHTS))
        opt.load_state_dict(torch.load(checkpoint / "training_state" / "optimizer.pt"))
        FakeTrainer.update_policy(None, expected, data[2], opt, 0.0, accelerator=ACCELERATOR)
        for key, value in expected.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[key], value), key)
        self.assertFalse(torch.equal(raw["head.weight"], expected.head.weight))


class RecipeTest(unittest.TestCase):
    def setUp(self):
        for config_type in TRAINING_CONFIGS.values():
            patcher = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def flag(command, name):
        return command[command.index(name) + 1] if name in command else None

    def test_diffusion_command_trains_the_backbone_from_scratch_with_groupnorm_and_a_crop(self):
        command = build_train_command(Path("/tmp/ds"), policy="diffusion", device="cpu")
        self.assertNotIn("--policy.pretrained_backbone_weights", command)  # LeRobot's None
        self.assertEqual(self.flag(command, "--policy.use_group_norm"), "true")
        self.assertEqual(self.flag(command, "--policy.crop_shape"), "[201,201]")
        self.assertEqual(self.flag(command, "--policy.crop_is_random"), "true")
        self.assertNotIn("--policy.resize_shape", command)
        for kept, value in (("--policy.horizon", "64"), ("--policy.n_action_steps", "32"),
                            ("--policy.noise_scheduler_type", "DDIM"), ("--policy.num_inference_steps", "8")):
            self.assertEqual(self.flag(command, kept), value)
        # EMA settings are launcher-only: environment variables, never lerobot-train flags.
        self.assertFalse(any(token.startswith("--policy.ema") or token.startswith("--ema") for token in command))
        config = get_training_config("diffusion")
        self.assertIsNone(config.pretrained_backbone_weights)
        self.assertEqual(int(0.9 * 224), config.crop_shape[0])

    def test_lerobot_accepts_the_diffusion_crop(self):
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

        config = get_training_config("diffusion")
        lerobot = DiffusionConfig(crop_shape=config.crop_shape, use_group_norm=config.use_group_norm,
                                  pretrained_backbone_weights=config.pretrained_backbone_weights,
                                  resize_shape=config.resize_shape, crop_ratio=config.crop_ratio,
                                  horizon=config.horizon, n_action_steps=config.n_action_steps)
        self.assertEqual(tuple(lerobot.crop_shape), (201, 201))

    def test_recipe_validation(self):
        config_type = type(get_training_config("diffusion"))
        for bad in ({"pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1"},
                    {"crop_ratio": 0.9}, {"crop_shape": (0, 201)},
                    {"ema_max_decay": 1.0}, {"ema_power": 0.0}):
            with self.assertRaises(ValueError, msg=bad):
                config_type(**bad).validate()
        config_type(pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1", use_group_norm=False).validate()
        config_type(resize_shape=(240, 240), crop_ratio=0.9).validate()
        config_type(crop_shape=None).validate()

    def test_ema_on_for_diffusion_off_for_act_and_pi05(self):
        self.assertEqual(ema_env(get_training_config("diffusion")), {
            "BHP_EMA": "1", "BHP_EMA_MAX_DECAY": "0.9999", "BHP_EMA_MIN_DECAY": "0.0", "BHP_EMA_POWER": "0.75",
            "BHP_EMA_INV_GAMMA": "1.0", "BHP_EMA_UPDATE_AFTER_STEP": "0"})
        for policy in ("act", "pi05"):
            self.assertEqual(ema_env(get_training_config(policy)), {"BHP_EMA": "0"}, policy)
        for multitask in (False, True):
            config = type(get_training_config("diffusion")).defaults_for(multitask=multitask)
            self.assertEqual(ema_env(config)["BHP_EMA"], "1")

    def test_main_passes_the_ema_environment_to_the_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "ds"
            (dataset / "meta").mkdir(parents=True)
            features = {
                f"observation.images.{view}": {"dtype": "video", "shape": [224, 224, 3]}
                for view in ("left", "right", "wrist_left", "wrist_right")
            }
            info = {"total_frames": 1000, "fps": 50, "features": features}
            (dataset / "meta" / "info.json").write_text(json.dumps(info))
            for policy, expected in (("diffusion", "1"), ("act", "0")):
                # main refuses a job that sees fewer GPUs than the recipe's H200 config wants.
                gpus = get_training_config(policy).defaults_for(multitask=False).num_gpus
                launch_env = {"HOME": tmp, "PATH": tmp, "BHP_EMA": "1" if policy == "act" else "0"}
                with patch.object(train.subprocess, "run",
                                  return_value=SimpleNamespace(returncode=0)) as run_mock, \
                        patch("torch.cuda.device_count", return_value=gpus), \
                        patch.dict("os.environ", launch_env, clear=True):
                    with self.assertRaises(SystemExit) as result:
                        train.main(["--dataset", str(dataset), "--policy", policy, "--device", "cpu",
                                    "--output-dir", str(Path(tmp) / policy)])
                    self.assertEqual(result.exception.code, 0, policy)
                env = run_mock.call_args.kwargs["env"]
                self.assertEqual(env["BHP_EMA"], expected, policy)
                if expected == "1":
                    self.assertEqual(env["BHP_EMA_POWER"], "0.75")


if __name__ == "__main__":
    unittest.main()
