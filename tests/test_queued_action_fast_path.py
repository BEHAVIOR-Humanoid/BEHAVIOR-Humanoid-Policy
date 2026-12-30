"""policy_eval_sync.LeRobotRuntime: a queued action skips the observation's preprocessing, and only
for policies whose select_action then reads no observation."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


@unittest.skipUnless(os.environ.get("BHP_TEST_BH_ROOT"), "set BHP_TEST_BH_ROOT to a trusted simulator checkout")
class QueuedActionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
            from test_simulator_contract import simulator_evaluator

        cls.evaluator = cls.enterClassContext(simulator_evaluator())

    def runtime(self, kind: str, queued: int, **config):
        import torch

        policy = SimpleNamespace(_action_queue=deque(torch.full((1, 80), float(i)) for i in range(queued)))
        policy.select_action = Mock(side_effect=lambda batch: policy._action_queue.popleft())
        if kind == "diffusion":
            policy = SimpleNamespace(_queues={"action": policy._action_queue}, select_action=policy.select_action)
        runtime = object.__new__(self.evaluator.LeRobotRuntime)
        runtime.torch, runtime.device_name, runtime.policy = torch, "cpu", policy
        runtime.config = SimpleNamespace(type=kind, use_amp=False, **config)
        runtime.image_keys = (self.evaluator.LEFT_IMAGE_KEY,)
        runtime.preprocessor = Mock(steps=[])
        runtime.postprocessor = Mock(side_effect=lambda action: action + 100.0)
        runtime.predict_action = Mock(return_value=torch.zeros(1, 80))
        return runtime

    def select(self, runtime):
        return runtime.select(np.zeros((224, 224, 3), np.uint8), np.zeros(48, np.float32))

    def test_a_queued_pi05_action_is_popped_and_postprocessed_only(self):
        runtime = self.runtime("pi05", queued=2)
        action, fresh = self.select(runtime)
        np.testing.assert_array_equal(action, np.full(80, 100.0, np.float32))
        self.assertFalse(fresh)
        runtime.predict_action.assert_not_called()
        runtime.preprocessor.assert_not_called()
        runtime.policy.select_action.assert_called_once_with({})

    def test_an_empty_queue_predicts_from_the_observation(self):
        runtime = self.runtime("pi05", queued=0)
        _action, fresh = self.select(runtime)
        self.assertTrue(fresh)
        runtime.predict_action.assert_called_once()

    def test_policies_that_read_every_observation_always_predict(self):
        # ACT with temporal ensembling predicts on every call; Diffusion keeps an observation
        # history it extends on every call.
        for runtime in (self.runtime("act", queued=2, temporal_ensemble_coeff=0.01),
                        self.runtime("diffusion", queued=2)):
            with self.subTest(policy=runtime.config.type):
                self.select(runtime)
                runtime.predict_action.assert_called_once()
                runtime.policy.select_action.assert_not_called()

    def test_relative_actions_keep_preprocessing_every_tick(self):
        # The relative-actions step caches each call's state, which the postprocessor adds back
        # to the popped action, so a queued action still needs the current observation.
        class RelativeActionsProcessorStep:
            def __init__(self, enabled):
                self.enabled = enabled

        for enabled, predicts in ((True, True), (False, False)):
            with self.subTest(enabled=enabled):
                runtime = self.runtime("pi05", queued=2)
                runtime.preprocessor.steps = [RelativeActionsProcessorStep(enabled)]
                self.select(runtime)
                self.assertEqual(runtime.predict_action.called, predicts)

    def test_act_without_ensembling_pops_its_queue(self):
        runtime = self.runtime("act", queued=2, temporal_ensemble_coeff=None)
        self.select(runtime)
        runtime.predict_action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
