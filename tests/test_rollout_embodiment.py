"""Rollouts use the evaluator's 48-D state and 80-D action, including the neck."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from behavior_humanoid_policy.data import schema as dataset_schema
from behavior_humanoid_policy.rollout import embodiment
from behavior_humanoid_policy.rollout.lerobot_eval import runtime_factory


class CheckpointTest(unittest.TestCase):
    def test_rollout_widths_match_conversion(self):
        self.assertEqual((embodiment.STATE_WIDTH, embodiment.ACTION_WIDTH),
                         (len(dataset_schema.STATE_NAMES), len(dataset_schema.ACTION_NAMES)))
        for state, action in ((48, 80), (None, 80), (48, None), (None, None)):
            embodiment.check_checkpoint(state, action, "ckpt")
        for state, action in ((46, 78), (46, 80), (48, 78), (None, 78), (46, None)):
            with self.subTest(state=state, action=action), self.assertRaises(ValueError):
                embodiment.check_checkpoint(state, action, "ckpt")

    def test_evaluators_refuse_unsupported_overrides(self):
        from behavior_humanoid_policy.policy.dreamzero import eval_adapter as dreamzero
        from behavior_humanoid_policy.policy.gr00t import eval_adapter as gr00t
        from behavior_humanoid_policy.policy.psi0 import eval_adapter as psi0
        from behavior_humanoid_policy.policy.xr1 import eval_adapter as xr1

        with patch.dict(os.environ, {embodiment.EMBODIMENT_ENV: "unknown"}):
            for factory in (runtime_factory, dreamzero.runtime_factory, gr00t.runtime_factory,
                            psi0.runtime_factory, xr1.runtime_factory):
                with self.subTest(backend=factory.__module__), self.assertRaises(ValueError):
                    factory(Path("/unused"))

    def test_lerobot_refuses_mismatched_widths_before_loading(self):
        loaded = []

        class Base:
            def __init__(self, model_dir, device):
                loaded.append(model_dir)
                self.config = SimpleNamespace(type="act", chunk_size=60, n_action_steps=1,
                                              temporal_ensemble_coeff=0.01)
                self.policy = SimpleNamespace(config=self.config)

        module = SimpleNamespace(LeRobotRuntime=Base, resolve_checkpoint_dir=Path, infer_checkpoint_hz=lambda _: 50)
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True),
              patch.dict(sys.modules, {"behavior_humanoid.rollout.policy_eval_sync": module})):
            checkpoint = Path(tmp)
            config = checkpoint / "config.json"
            for state, action in ((46, 78), (46, 80), (48, 78), (48, 80)):
                with self.subTest(state=state, action=action):
                    config.write_text(json.dumps({
                        "input_features": {"observation.state": {"type": "STATE", "shape": [state]}},
                        "output_features": {"action": {"type": "ACTION", "shape": [action]}}}))
                    if (state, action) == (48, 80):
                        self.assertEqual(runtime_factory(checkpoint).load(device="cpu").config.type, "act")
                    else:
                        with self.assertRaises(ValueError):
                            runtime_factory(checkpoint)
            self.assertEqual(loaded, [checkpoint])
            # With no readable config the simulator performs its own validation.
            config.unlink()
            runtime_factory(checkpoint).load(device="cpu")
            self.assertEqual(loaded, [checkpoint, checkpoint])

    def test_gr00t_refuses_incomplete_action_groups(self):
        from test_gr00t_eval import FakeModalityConfig, FakePolicy, write_checkpoint
        from behavior_humanoid_policy.policy.gr00t import eval_adapter as gr00t_eval

        class MissingGroupPolicy(FakePolicy):
            def get_modality_config(self):
                configs = super().get_modality_config()
                configs["action"] = FakeModalityConfig(list(range(self.HORIZON)),
                                                       ["sonic_latent", "left_hand", "right_hand"])
                return configs

        policy_mod = types.ModuleType("gr00t.policy.gr00t_policy")
        policy_mod.Gr00tPolicy = MissingGroupPolicy
        modules = {
            "torch": types.ModuleType("torch"), "gr00t": types.ModuleType("gr00t"),
            "gr00t.policy": types.ModuleType("gr00t.policy"), "gr00t.policy.gr00t_policy": policy_mod,
            "behavior_humanoid_policy.policy.gr00t.modality.gr00t_modality": types.ModuleType("m")}
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules),
              patch.object(gr00t_eval, "_skip_offline_mistral_probe"),
              patch.dict(os.environ, {}, clear=True)):
            run = write_checkpoint(Path(tmp), steps=(16000,))
            with self.assertRaisesRegex(ValueError, "predicts action groups"):
                gr00t_eval.Gr00tRuntime(run / "checkpoint-16000", "cpu")


if __name__ == "__main__":
    unittest.main()
