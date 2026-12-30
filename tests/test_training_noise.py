"""Exercise real LeRobot processors without loading model weights or tokenizers."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from behavior_humanoid_policy.training.noise import (
    allow_new_wandb_run_on_resume, install_lerobot_noise, install_psi0_noise, noisy_state, state_noise_std,
)
from behavior_humanoid_policy.policy import TRAINING_CONFIGS
from behavior_humanoid_policy.policy.gr00t import TrainingConfig as Gr00tConfig
from behavior_humanoid_policy.train import build_train_command, lerobot_executable


class StateNoiseTest(unittest.TestCase):
    def setUp(self) -> None:
        # Recipes default to an epoch count, so building a command reads the dataset size.
        # These tests check argv only; the epoch arithmetic is covered in test_epochs.py.
        for config_type in TRAINING_CONFIGS.values():
            patcher = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_scale_resampling_dtype_and_no_mutation(self):
        torch.manual_seed(27)
        for shape in ((2048, 48), (1024, 2, 48)):
            state = torch.zeros(shape)
            noisy = noisy_state(state, 0.05)
            self.assertAlmostEqual(noisy.mean().item(), 0, delta=0.001)
            self.assertAlmostEqual(noisy.std().item(), 0.05, delta=0.001)
            self.assertTrue(torch.equal(state, torch.zeros_like(state)))
            self.assertFalse(torch.equal(noisy, noisy_state(state, 0.05)))
        low_precision = torch.zeros((2, 48), dtype=torch.bfloat16)
        self.assertEqual(noisy_state(low_precision, 0.05).dtype, torch.bfloat16)
        rng = torch.get_rng_state()
        self.assertIs(noisy_state(state, 0), state)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_defaults_overrides_and_invalid_scales(self):
        self.assertEqual(state_noise_std({}), 0.05)
        self.assertEqual(state_noise_std({"BHP_STATE_NOISE": "0"}), 0)
        self.assertEqual(Gr00tConfig.run_env({})["GR00T_STATE_NOISE"], "0.05")
        self.assertEqual(Gr00tConfig.run_env({"BHP_STATE_NOISE": "0"})["GR00T_STATE_NOISE"], "0.0")
        self.assertEqual(Gr00tConfig.run_env({"BHP_STATE_NOISE": "0.1", "GR00T_STATE_NOISE": "0"})["GR00T_STATE_NOISE"], "0")
        for value in ("-0.1", "nan", "inf", "bad"):
            with self.assertRaises(ValueError):
                state_noise_std({"BHP_STATE_NOISE": value})
            with self.assertRaises(ValueError):
                Gr00tConfig.run_env({"GR00T_STATE_NOISE": value})

    def test_launchers_use_noise_entrypoint_in_each_worker(self):
        executable = lerobot_executable()
        self.assertEqual(executable[0], sys.executable)
        self.assertTrue(Path(executable[1]).is_file())
        self.assertEqual(executable[2], "lerobot")
        for policy in ("act", "diffusion", "pi05", "psi0", "dreamzero"):
            command = build_train_command(Path("/tmp/ds"), policy=policy, device="cpu")
            index = next(i for i, token in enumerate(command) if token.endswith("/training/noise.py"))
            backend = policy if policy in {"psi0", "dreamzero"} else "lerobot"
            self.assertEqual(command[index + 1], backend)
            if policy == "psi0":
                self.assertIn("--nnodes=1", command[:index])
                self.assertTrue(command[index + 2].endswith("/scripts/train.py"))

    def test_resume_lets_wandb_create_the_new_run(self):
        calls = []
        fake = SimpleNamespace(init=lambda *args, **kwargs: calls.append(kwargs))
        with patch.dict(sys.modules, {"wandb": fake}):
            allow_new_wandb_run_on_resume()
            fake.init(id="fresh", resume="must")
            fake.init(id="new", resume=None)
        self.assertEqual(calls, [{"id": "fresh", "resume": "allow"}, {"id": "new", "resume": None}])

    def test_xr1_adds_only_the_requested_noise(self):
        from behavior_humanoid_policy.policy.xr1.trainer import augment_state

        state = torch.ones(8, 1, 48)
        torch.manual_seed(3)
        expected = state + 0.05 * torch.randn_like(state)
        torch.manual_seed(3)
        torch.testing.assert_close(augment_state(state, 0.05), expected, rtol=0, atol=0)
        torch.testing.assert_close(augment_state(state, 0), state)

    def test_psi0_training_only_positional_and_keyword_states(self):
        class Model(torch.nn.Module):
            def forward(self, actions, states):
                return actions, states

        install_psi0_noise(Model, 0.05)
        model = Model()
        state, actions = torch.zeros(4, 1, 48), torch.ones(4, 50, 80)
        for result in (model(actions, state), model(actions=actions, states=state)):
            self.assertIs(result[0], actions)
            self.assertFalse(torch.equal(result[1], state))
        self.assertTrue(torch.equal(state, torch.zeros_like(state)))
        model.eval()
        self.assertIs(model(actions, state)[1], state)
        model.train()
        with torch.no_grad():
            self.assertIs(model(actions, state)[1], state)
        self.assertFalse(torch.equal(model(actions, state)[1], state))


class LeRobotNoiseTest(unittest.TestCase):
    def processors(self, policy):
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
        from lerobot.processor import NormalizerProcessorStep, PolicyProcessorPipeline

        features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(48,)),
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(80,)),
        }
        stats = {
            key: {"mean": torch.full(feature.shape, 4.), "std": torch.full(feature.shape, 2.),
                  "min": torch.full(feature.shape, 2.), "max": torch.full(feature.shape, 6.)}
            for key, feature in features.items()
        }
        if policy == "pi05":
            from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

            # Real state-to-prompt step; no language tokenizer download needed.
            pre = PolicyProcessorPipeline(steps=[
                NormalizerProcessorStep(features=features, stats=stats, norm_map={
                    FeatureType.STATE: NormalizationMode.MIN_MAX,
                    FeatureType.ACTION: NormalizationMode.MIN_MAX,
                }),
                Pi05PrepareStateTokenizerProcessorStep(max_state_dim=48),
            ])
            return pre, None
        if policy == "act":
            from lerobot.policies.act.configuration_act import ACTConfig as Config
            from lerobot.policies.act.processor_act import make_act_pre_post_processors as make
        else:
            from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig as Config
            from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors as make
        config = Config(device="cpu", input_features={"observation.state": features["observation.state"]},
                        output_features={"action": features["action"]})
        return make(config, stats)

    def test_noise_after_normalization_clean_eval_and_clean_saved_processors(self):
        from lerobot.processor import PolicyProcessorPipeline

        for policy in ("act", "diffusion", "pi05"):
            with self.subTest(policy=policy):
                trainer = SimpleNamespace(make_pre_post_processors=lambda: self.processors(policy),
                                          eval_policy_all=lambda pre, batch: pre(batch))
                install_lerobot_noise(trainer, 0.05)
                pre, _ = trainer.make_pre_post_processors()
                def batch():
                    return {"observation.state": torch.full((2, 48), 4.),
                            "action": torch.full((2, 80), 4.), "task": ["move", "move"]}

                original = batch()
                # Deterministic draw proves the scale is applied AFTER normalization.
                with patch("torch.randn_like", side_effect=lambda x, **kw: torch.ones_like(x)):
                    noisy = pre(original)
                    clean = trainer.eval_policy_all(pre, batch())
                    resumed = pre(batch())
                torch.testing.assert_close(noisy["observation.state"], torch.full((2, 48), 0.05))
                torch.testing.assert_close(clean["observation.state"], torch.zeros(2, 48))
                torch.testing.assert_close(resumed["observation.state"], noisy["observation.state"])
                torch.testing.assert_close(noisy["action"], clean["action"])
                torch.testing.assert_close(original["observation.state"], torch.full((2, 48), 4.))
                if policy == "pi05":
                    self.assertNotEqual(noisy["task"], clean["task"])
                    self.assertIn("134 134", noisy["task"][0])
                else:
                    with tempfile.TemporaryDirectory() as directory:
                        pre.save_pretrained(directory)
                        loaded = PolicyProcessorPipeline.from_pretrained(directory, config_filename="policy_preprocessor.json")
                        torch.testing.assert_close(loaded(batch())["observation.state"], clean["observation.state"])

    def test_evaluation_exception_restores_noise(self):
        def fail(*args):
            raise RuntimeError("evaluation failed")
        trainer = SimpleNamespace(make_pre_post_processors=lambda: self.processors("act"), eval_policy_all=fail)
        install_lerobot_noise(trainer, 0.05)
        pre, _ = trainer.make_pre_post_processors()
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            trainer.eval_policy_all()
        batch = {"observation.state": torch.full((2, 48), 4.)}
        self.assertGreater(pre(batch)["observation.state"].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
