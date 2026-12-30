from __future__ import annotations

import sys
import json
import os
from unittest.mock import patch
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from language_fixture import trial_env
from behavior_humanoid_policy.policy.psi0 import eval_adapter as psi0_eval  # noqa: E402


def write_run(root: Path, *, steps: tuple[int, ...] = (100, 2000), config: bool = True, resize=(224, 224), crop=(224, 224)) -> Path:
    run = root / "finetune" / "run1"
    for step in steps:
        (run / "checkpoints" / f"ckpt_{step}").mkdir(parents=True)
    (run / "argv.txt").write_text("finetune_sonic_psi0_config\n", encoding="utf-8")
    (root / "dataset_fps.json").write_text('{"fps": 25}')
    if config:
        (run / "run_config.json").write_text(json.dumps({"data": {"transform": {"model": {"resize": {"size": resize}, "center_crop": {"size": crop}}}}}), encoding="utf-8")
    return run


class RunDirTest(unittest.TestCase):
    def test_splits_a_checkpoint_into_run_dir_and_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(Path(tmp))
            got = psi0_eval.psi0_run_dir(run / "checkpoints" / "ckpt_2000")
            self.assertEqual(got, (run, "2000"))

    def test_a_run_directory_resolves_to_its_latest_step(self) -> None:
        """Numeric, not lexicographic: ckpt_2000 beats ckpt_100."""
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(Path(tmp), steps=(100, 2000, 500))
            self.assertEqual(psi0_eval.psi0_run_dir(run), (run, "2000"))

    def test_a_directory_with_no_checkpoints_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "bare"
            bare.mkdir()
            with self.assertRaisesRegex(ValueError, "neither a ckpt_"):
                psi0_eval.psi0_run_dir(bare)


class ResolveCheckpointTest(unittest.TestCase):
    def test_interleaved_runs_keep_their_own_step_and_geometry(self):
        from unittest.mock import Mock

        def server(_, run, step, *args, **kwargs):
            transform = json.loads((run / "run_config.json").read_text())["data"]["transform"]["model"]
            return types.SimpleNamespace(model=None, maxmin=None, model_transform=transform,
                                         Da=80, Ta=50, step=step)

        backend = types.SimpleNamespace(Server=Mock(side_effect=server))
        modules = {"psi.deploy.serve_psi0_simple": backend, "torch": types.ModuleType("torch")}
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules),
              patch.dict(os.environ, {"PSI0_PROMPT": "Make coffee", "PSI0_CKPT_STEP": ""})):
            a = write_run(Path(tmp) / "a", resize=256)
            b = write_run(Path(tmp) / "b", resize=[240, 320])
            first = psi0_eval.runtime_factory(a / "checkpoints" / "ckpt_100")
            second = psi0_eval.runtime_factory(b)
            with patch.dict(os.environ, {"PSI0_CKPT_STEP": "100"}):
                override = psi0_eval.runtime_factory(b)
            backend.Server.assert_not_called()
            for plan, run, step, size in ((first, a, "100", None),
                                          (second, b, "2000", (240, 320)),
                                          (override, b, "100", (240, 320))):
                with self.subTest(run=run, step=step):
                    self.assertEqual((plan.model_dir, plan.image_size, plan.hz), (run, size, 25))
                    actor = plan.load(device="cpu")
                    actor.reset_trial(trial_env("make_coffee"), 0)
                    self.assertTrue(actor.prompt.startswith("tamp the coffee"))
                    self.assertEqual((actor.run_dir, actor.step, actor.image_size), (run, step, size))
                    self.assertEqual(backend.Server.call_args.args[1:4], (run, step, "cpu"))

    def test_rejects_a_run_without_the_files_the_loader_rebuilds_from(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(Path(tmp), config=False)
            with self.assertRaisesRegex(ValueError, "run_config.json"):
                psi0_eval.runtime_factory(run / "checkpoints" / "ckpt_2000")


class InferHzTest(unittest.TestCase):
    def test_missing_training_rate_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "(?i)fps"):
            psi0_eval._infer_checkpoint_hz(Path("/anything"))


try:
    import torch
    import torchvision  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - thin installs skip these tests
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch and torchvision are required")
class PredictChunkTest(unittest.TestCase):
    """Training min-max scaled the state (normalize_state) and Psi0Model feeds it straight
    into a Linear layer, so the rollout must hand the model the NORMALIZED state."""

    def _runtime(self):
        from torchvision.transforms import v2

        prepared = torch.full((1, 48), 0.5)
        calls: dict[str, object] = {}

        class FakeServer:
            def _prepare_states(self, state_dict):
                calls["prepare_input"] = state_dict["states"]
                return prepared

        class FakeModel:
            def predict_action(self, *, states, **kwargs):
                calls["model_states"] = states
                calls["image_size"] = kwargs["observations"][0][0].size
                return torch.zeros(1, 50, 80)

        runtime = psi0_eval.Psi0Runtime.__new__(psi0_eval.Psi0Runtime)
        runtime.torch = torch
        runtime.prompt = "checkout grocery"
        runtime.num_inference_steps = 1
        runtime.action_dim = 80
        runtime.exec_horizon = 2
        runtime._server = FakeServer()
        runtime.model = FakeModel()
        runtime.maxmin = types.SimpleNamespace(denormalize=lambda raw: raw)
        runtime.model_transform = types.SimpleNamespace(
            resize=lambda: v2.Identity(), center_crop=lambda: v2.Identity()
        )
        return runtime, prepared, calls

    def test_model_receives_the_prepared_state_not_the_raw_one(self) -> None:
        import numpy as np

        runtime, prepared, calls = self._runtime()
        raw_state = np.arange(48, dtype=np.float32)
        chunk = runtime._predict_chunk(np.zeros((240, 320, 3), dtype=np.uint8), raw_state)

        np.testing.assert_array_equal(calls["prepare_input"], raw_state)
        self.assertEqual(tuple(calls["model_states"].shape), (1, 1, 48))
        self.assertTrue(torch.equal(calls["model_states"][0], prepared))
        self.assertEqual(len(chunk), 2)

    def test_model_receives_saved_resize_and_crop_geometry(self):
        import numpy as np
        from torchvision.transforms import v2
        for resize, crop in [((224, 224), (224, 224)), ((240, 320), (240, 320)), ((240, 320), (224, 224)), (256, 224)]:
            with self.subTest(resize=resize, crop=crop):
                runtime, _, calls = self._runtime()
                runtime.model_transform = types.SimpleNamespace(
                    resize=lambda: v2.Resize(resize),
                    center_crop=lambda: v2.CenterCrop(crop))
                runtime._predict_chunk(np.zeros((360, 640, 3), dtype=np.uint8), np.zeros(48, dtype=np.float32))
                expected = (crop, crop) if isinstance(crop, int) else (crop[1], crop[0])
                self.assertEqual(calls["image_size"], expected)


class GeometryTest(unittest.TestCase):
    def test_missing_geometry_fails_instead_of_guessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(Path(tmp))
            (run / "run_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "cannot establish saved"):
                psi0_eval.runtime_factory(run)

    def test_invalid_and_adaptive_transforms_fail(self):
        from behavior_humanoid_policy.policy.psi0.image_geometry import from_model_transform
        for size in (0, -1, [224, 0], True, [1, 2, 3], None):
            with self.subTest(size=size), self.assertRaises(ValueError):
                from_model_transform({"resize": {"size": size}, "center_crop": {"size": 224}})
        with self.assertRaisesRegex(ValueError, "adaptive_resize"):
            from_model_transform({"adaptive_resize": True})


if __name__ == "__main__":
    unittest.main()
