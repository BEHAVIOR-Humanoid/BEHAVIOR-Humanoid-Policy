import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from language_fixture import trial_env
from behavior_humanoid_policy.rollout.lerobot_eval import runtime_factory, apply_action_steps


class LanguageTest(unittest.TestCase):
    def test_task_forwarding_and_other_policies(self):
        for kind in ('pi05', 'act', 'diffusion'):
            with self.subTest(kind=kind), patch.dict(os.environ, {'PI05_PROMPT': 'Load paper.'}):
                predict = Mock(return_value='action')

                class Base:
                    def __init__(self, *args):
                        if kind == "diffusion":
                            self.config = SimpleNamespace(type=kind, horizon=64, n_obs_steps=2,
                                                          n_action_steps=32, num_train_timesteps=100)
                        else:
                            self.config = SimpleNamespace(type=kind, chunk_size=50, n_action_steps=50)
                        self.policy = Mock()
                        self.predict_action = predict

                    def reset(self):
                        self.policy.reset()

                    def select(self, image, state):
                        return self.predict_action(image, state, use_amp=False)

                module = SimpleNamespace(LeRobotRuntime=Base, resolve_checkpoint_dir=Path, infer_checkpoint_hz=lambda _: 50)
                with TemporaryDirectory() as tmp, patch.dict('sys.modules', {'behavior_humanoid.rollout.policy_eval_sync': module}):
                    runtime = runtime_factory(Path(tmp)).load(device='cpu')
                runtime.reset_trial(trial_env('make_coffee'), 1)
                self.assertEqual(runtime.select('three camera images', 'state'), 'action')
                expected = {'use_amp': False}
                if kind == 'pi05':
                    self.assertTrue(runtime.prompt.startswith('Tamp the coffee'))
                    expected['task'] = runtime.prompt
                    with self.assertRaisesRegex(ValueError, 'invalid objects'):
                        runtime.reset_trial(trial_env('shake_cocktail'), 2)
                    with self.assertRaisesRegex(ValueError, 'reset_trial'):
                        runtime.select('other images', 'state')
                predict.assert_called_once_with('three camera images', 'state', **expected)

    def test_action_steps_override(self):
        def runtime():
            config = SimpleNamespace(type="pi05", chunk_size=50, n_action_steps=50)
            return config, SimpleNamespace(config=SimpleNamespace(n_action_steps=50), reset=Mock())

        config, policy = runtime()
        with patch.dict(os.environ, {}, clear=True):  # openpi ALOHA's 25 of the 50
            apply_action_steps(policy, config)
        self.assertEqual((config.n_action_steps, policy.config.n_action_steps), (25, 25))
        policy.reset.assert_called_once()

        short = SimpleNamespace(type="pi05", chunk_size=10, n_action_steps=10)  # shorter than the default
        with patch.dict(os.environ, {}, clear=True):
            apply_action_steps(SimpleNamespace(config=SimpleNamespace(n_action_steps=10), reset=Mock()), short)
        self.assertEqual(short.n_action_steps, 10)

        config, policy = runtime()
        with patch.dict(os.environ, {'PI05_N_ACTION_STEPS': '50'}):
            apply_action_steps(policy, config)
        self.assertEqual((config.n_action_steps, policy.config.n_action_steps), (50, 50))

        config, policy = runtime()
        with patch.dict(os.environ, {'PI05_N_ACTION_STEPS': '25'}):
            apply_action_steps(policy, config)
        self.assertEqual((config.n_action_steps, policy.config.n_action_steps), (25, 25))
        policy.reset.assert_called_once()

        for bad in ('0', '51'):
            with self.subTest(bad=bad), patch.dict(os.environ, {'PI05_N_ACTION_STEPS': bad}):
                with self.assertRaisesRegex(ValueError, 'PI05_N_ACTION_STEPS'):
                    apply_action_steps(*reversed(runtime()))
