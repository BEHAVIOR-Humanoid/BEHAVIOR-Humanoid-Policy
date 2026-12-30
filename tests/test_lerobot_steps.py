from copy import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from behavior_humanoid_policy.rollout.lerobot_eval import runtime_factory


def runtime(config, **settings):
    class Base:
        def __init__(self, model_dir, device):
            self.config = copy(config)
            self.policy = SimpleNamespace(config=copy(config), reset=Mock())
            self.predict_action = Mock()
            if config.type == "diffusion":
                self.policy.diffusion = SimpleNamespace(
                    num_inference_steps=config.num_inference_steps or config.num_train_timesteps)

    module = SimpleNamespace(LeRobotRuntime=Base, resolve_checkpoint_dir=Path, infer_checkpoint_hz=lambda _: 50)
    with (TemporaryDirectory() as tmp, patch.dict(os.environ, settings, clear=True),
          patch.dict("sys.modules", {"behavior_humanoid.rollout.policy_eval_sync": module})):
        return runtime_factory(Path(tmp)).load(device="cpu")


class LeRobotStepsTest(unittest.TestCase):
    def setUp(self):
        self.act = SimpleNamespace(type="act", chunk_size=6, n_action_steps=3,
                                   temporal_ensemble_coeff=None)
        self.diffusion = SimpleNamespace(type="diffusion", horizon=8, n_obs_steps=3, n_action_steps=4,
                                         num_train_timesteps=12, num_inference_steps=None)

    def test_no_override_keeps_checkpoint_queues_and_scheduler_default(self):
        for config in (self.act, self.diffusion):
            with self.subTest(policy=config.type):
                result = runtime(config)
                self.assertEqual(result.config, config)
                self.assertEqual(result.policy.config, config)
                result.policy.reset.assert_not_called()
                if config.type == "diffusion":
                    self.assertEqual(result.policy.diffusion.num_inference_steps, 12)

    def test_act_action_override_respects_chunk_and_temporal_ensembling(self):
        result = runtime(self.act, ACT_N_ACTION_STEPS="6")
        self.assertEqual((result.config.n_action_steps, result.policy.config.n_action_steps), (6, 6))
        result.policy.reset.assert_called_once()
        with self.assertRaises(ValueError):
            runtime(self.act, ACT_N_ACTION_STEPS="7")
        self.act.temporal_ensemble_coeff = 0.0
        self.act.n_action_steps = 1
        self.assertEqual(runtime(self.act, ACT_N_ACTION_STEPS="1").config.n_action_steps, 1)
        with self.assertRaises(ValueError):
            runtime(self.act, ACT_N_ACTION_STEPS="2")

    def test_diffusion_excludes_past_actions_and_updates_the_live_sampler(self):
        result = runtime(self.diffusion, DIFFUSION_N_ACTION_STEPS="6", DIFFUSION_INFERENCE_STEPS="12")
        for config in (result.config, result.policy.config):
            self.assertEqual((config.n_action_steps, config.num_inference_steps), (6, 12))
            self.assertEqual((config.horizon, config.n_obs_steps), (8, 3))
        result.policy.reset.assert_called_once()
        result = runtime(self.diffusion, DIFFUSION_INFERENCE_STEPS="3")
        self.assertEqual(result.policy.diffusion.num_inference_steps, 3)
        self.assertEqual(result.policy.config.n_action_steps, 4)
        with self.assertRaises(ValueError):
            runtime(self.diffusion, DIFFUSION_N_ACTION_STEPS="7")
        with self.assertRaises(ValueError):
            runtime(self.diffusion, DIFFUSION_INFERENCE_STEPS="13")

    def test_pi05_denoising_is_independent_of_the_execution_horizon(self):
        config = SimpleNamespace(type="pi05", chunk_size=50, n_action_steps=50, num_inference_steps=7)
        result = runtime(config)
        self.assertEqual((result.config.n_action_steps, result.config.num_inference_steps), (25, 7))
        result = runtime(config, PI05_N_ACTION_STEPS="4", PI05_INFERENCE_STEPS="2")
        for loaded in (result.config, result.policy.config):
            self.assertEqual((loaded.n_action_steps, loaded.num_inference_steps, loaded.chunk_size), (4, 2, 50))
        with self.assertRaises(ValueError):
            runtime(config, PI05_INFERENCE_STEPS="0")
