"""GR00T rollout shim: checkpoint acceptance, rebinding, and the observation contract.

Runs without Isaac-GR00T installed. The one test that exercises ``Gr00tRuntime`` end to
end injects a fake ``gr00t.policy.gr00t_policy`` and a fake
``behavior_humanoid.rollout.policy_inference`` into ``sys.modules``, which is enough because
the shim touches nothing else of either.
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from language_fixture import trial_env
from behavior_humanoid_policy.policy.gr00t import eval_adapter as gr00t_eval  # noqa: E402


def write_checkpoint(root: Path, *, steps: tuple[int, ...] = (), final: bool = True) -> Path:
    """A run directory shaped the way GR00T's trainer leaves one."""
    run = Path(root) / "run1"
    run.mkdir(parents=True, exist_ok=True)
    if final:
        (run / "config.json").write_text("{}", encoding="utf-8")
        (run / "model-00001-of-00003.safetensors").write_bytes(b"")
        processor = run / "processor"
        processor.mkdir(exist_ok=True)
        (processor / "processor_config.json").write_text("{}", encoding="utf-8")
    for step in steps:
        checkpoint = run / f"checkpoint-{step}"
        checkpoint.mkdir(exist_ok=True)
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "model-00001-of-00003.safetensors").write_bytes(b"")
        (checkpoint / "processor_config.json").write_text("{}", encoding="utf-8")
    return run


class CheckpointDirTest(unittest.TestCase):
    def test_a_checkpoint_directory_is_used_as_given(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(40000,))
            got = gr00t_eval.gr00t_checkpoint_dir(run / "checkpoint-40000")
            self.assertEqual(got, (run / "checkpoint-40000", "40000"))

    def test_a_run_with_final_weights_uses_them(self) -> None:
        """Those ARE the end-of-training model, so a run directory is not a synonym for
        'the newest checkpoint' -- preferring a checkpoint- subdir would silently evaluate
        an earlier model than the one training finished on."""
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(10000, 40000))
            self.assertEqual(gr00t_eval.gr00t_checkpoint_dir(run), (run, "final"))

    def test_a_run_killed_before_its_final_save_falls_back_to_the_newest_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(500, 40000, 9000), final=False)
            got = gr00t_eval.gr00t_checkpoint_dir(run)
            # Numeric, not lexicographic: checkpoint-40000 beats checkpoint-9000.
            self.assertEqual(got, (run / "checkpoint-40000", "40000"))

    def test_a_directory_with_nothing_loadable_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "bare"
            bare.mkdir()
            with self.assertRaisesRegex(ValueError, "neither a checkpoint-"):
                gr00t_eval.gr00t_checkpoint_dir(bare)


class OfflineMistralProbeTest(unittest.TestCase):
    """transformers 4.57.3 calls model_info() for a hub-id tokenizer even when offline."""

    def _tokenizer_base(self) -> type:
        calls: list[tuple] = []

        class FakeBase:
            @classmethod
            def _patch_mistral_regex(cls, tokenizer, name, token=None, _is_local=False, **kwargs):
                calls.append((name, _is_local))
                if not _is_local:
                    raise RuntimeError("OfflineModeIsEnabled: would have called model_info")
                return ("patched", tokenizer)

        FakeBase.calls = calls
        return FakeBase

    def test_offline_hub_ids_skip_the_network_probe(self) -> None:
        base = self._tokenizer_base()
        self.assertTrue(gr00t_eval._skip_offline_mistral_probe(base, offline=True))
        tok = object()
        for name in ("nvidia/Cosmos-Reason2-2B", "Qwen/Qwen3-VL-2B-Instruct"):
            self.assertIs(base._patch_mistral_regex(tok, name, token=None, _is_local=False), tok)
        self.assertEqual(base.calls, [])

    def test_unrelated_hub_ids_still_run_the_original_probe(self) -> None:
        base = self._tokenizer_base()
        gr00t_eval._skip_offline_mistral_probe(base, offline=True)
        for name in ("mistralai/Ministral-8B-Instruct-2410", "another/Cosmos-Reason2-2B"):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                base._patch_mistral_regex(object(), name, _is_local=False)

    def test_local_paths_still_take_the_original_route(self) -> None:
        base = self._tokenizer_base()
        gr00t_eval._skip_offline_mistral_probe(base, offline=True)
        tok = object()
        self.assertEqual(base._patch_mistral_regex(tok, "/ckpt", _is_local=True), ("patched", tok))
        self.assertEqual(base.calls, [("/ckpt", True)])
        name = "nvidia/Cosmos-Reason2-2B"
        self.assertEqual(base._patch_mistral_regex(tok, name, _is_local=True), ("patched", tok))

    def test_online_leaves_transformers_alone_and_install_is_idempotent(self) -> None:
        base = self._tokenizer_base()
        original = base.__dict__["_patch_mistral_regex"]
        self.assertFalse(gr00t_eval._skip_offline_mistral_probe(base, offline=False))
        self.assertIs(base.__dict__["_patch_mistral_regex"], original)
        self.assertTrue(gr00t_eval._skip_offline_mistral_probe(base, offline=True))
        self.assertFalse(gr00t_eval._skip_offline_mistral_probe(base, offline=True))


class ResolveCheckpointTest(unittest.TestCase):
    def test_accepts_what_gr00t_policy_actually_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(40000,))
            resolved = gr00t_eval._gr00t_resolve_checkpoint_dir(run / "checkpoint-40000")
            self.assertEqual(resolved, run / "checkpoint-40000")

    def test_a_run_directory_resolves_through_its_processor_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp))
            self.assertEqual(gr00t_eval._gr00t_resolve_checkpoint_dir(run), run)

    def test_a_checkpoint_without_a_processor_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(40000,))
            (run / "checkpoint-40000" / "processor_config.json").unlink()
            with self.assertRaisesRegex(ValueError, "processor_config.json"):
                gr00t_eval._gr00t_resolve_checkpoint_dir(run / "checkpoint-40000")


class InferHzTest(unittest.TestCase):
    def test_missing_training_rate_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "(?i)fps"):
            gr00t_eval._infer_checkpoint_hz(Path("/anything"))


class RuntimePlanTest(unittest.TestCase):
    def test_run_directory_selects_checkpoint_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(40000,), final=False)
            (run.parent / "dataset_fps.json").write_text('{"fps": 25}')
            plan = gr00t_eval.runtime_factory(run)
            self.assertEqual(plan.model_dir, run / "checkpoint-40000")
            self.assertEqual(plan.hz, 25)
            self.assertEqual(plan.image_size, (224, 224))


class FakeModalityConfig:
    def __init__(self, delta_indices: list[int], modality_keys: list[str]) -> None:
        self.delta_indices = delta_indices
        self.modality_keys = modality_keys


class FakePolicy:
    """Records the observation it was handed and returns a known chunk."""

    HORIZON = 40

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.seen: dict | None = None

    def get_modality_config(self) -> dict:
        return {
            "video": FakeModalityConfig([0], ["left"]),
            "state": FakeModalityConfig([0], ["proprio"]),
            "action": FakeModalityConfig(
                list(range(self.HORIZON)),
                ["sonic_latent", "left_hand", "right_hand", "neck"],
            ),
            "language": FakeModalityConfig([0], ["annotation.human.task_description"]),
        }

    def get_action(self, observation: dict) -> tuple[dict, dict]:
        self.seen = observation
        # Each group filled with its own marker value, so a permuted concatenation is
        # visible in the output rather than merely plausible.
        widths = {"sonic_latent": 64, "left_hand": 7, "right_hand": 7, "neck": 2}
        markers = {"sonic_latent": 1.0, "left_hand": 2.0, "right_hand": 3.0, "neck": 4.0}
        return (
            {
                key: np.full((1, self.HORIZON, width), markers[key], dtype=np.float32)
                for key, width in widths.items()
            },
            {},
        )


class RuntimeTest(unittest.TestCase):
    """Exercises Gr00tRuntime against a fake Gr00tPolicy."""

    def setUp(self) -> None:
        self.recorded: list[np.ndarray] = []

        # The runtime exposes a `torch` member because that is part of the interface the
        # trial loop depends on, so it imports torch even though the shim itself does the
        # arithmetic in numpy (Gr00tPolicy.get_action runs its own inference_mode).
        torch_mod = types.ModuleType("torch")

        gr00t_pkg = types.ModuleType("gr00t")
        policy_pkg = types.ModuleType("gr00t.policy")
        policy_mod = types.ModuleType("gr00t.policy.gr00t_policy")
        policy_mod.Gr00tPolicy = FakePolicy  # type: ignore[attr-defined]
        modality = types.ModuleType("behavior_humanoid_policy.policy.gr00t.modality.gr00t_modality")

        bh = types.ModuleType("behavior_humanoid")
        rollout = types.ModuleType("behavior_humanoid.rollout")
        inference = types.ModuleType("behavior_humanoid.rollout.policy_inference")
        inference.split_policy_action = self.recorded.append  # type: ignore[attr-defined]

        self.modules = patch.dict(
            sys.modules,
            {
                "torch": torch_mod,
                "huggingface_hub": types.SimpleNamespace(constants=types.SimpleNamespace(HF_HUB_OFFLINE=False)),
                "gr00t": gr00t_pkg,
                "gr00t.policy": policy_pkg,
                "gr00t.policy.gr00t_policy": policy_mod,
                "behavior_humanoid_policy.policy.gr00t.modality.gr00t_modality": modality,
                "behavior_humanoid": bh,
                "behavior_humanoid.rollout": rollout,
                "behavior_humanoid.rollout.policy_inference": inference,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.env = patch.dict("os.environ", {"GR00T_PROMPT": "checkout grocery at self checkout counter"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def _runtime(self) -> gr00t_eval.Gr00tRuntime:
        with tempfile.TemporaryDirectory() as tmp:
            run = write_checkpoint(Path(tmp), steps=(40000,))
            actor = gr00t_eval.Gr00tRuntime(run / "checkpoint-40000", "cpu")
            actor.reset_trial(trial_env("make_coffee"), 0)
            return actor

    def test_the_horizon_comes_from_the_checkpoint_not_the_env(self) -> None:
        """G1_SONIC_ACTION_HORIZON is a TRAINING knob; the served horizon is whatever was
        baked in, so setting the env var at rollout must not change it."""
        with patch.dict("os.environ", {"G1_SONIC_ACTION_HORIZON": "16"}):
            runtime = self._runtime()
        self.assertEqual(runtime.action_horizon, 40)
        self.assertEqual(runtime.exec_horizon, 20)  # NVIDIA's SONIC deployment: 0.4 s at 50 Hz

    def test_exec_horizon_can_be_set(self) -> None:
        with patch.dict("os.environ", {"GR00T_EXEC_HORIZON": "40"}):
            self.assertEqual(self._runtime().exec_horizon, 40)

    def test_exec_horizon_is_bounded_by_the_checkpoints_horizon(self) -> None:
        with patch.dict("os.environ", {"GR00T_EXEC_HORIZON": "41"}):
            with self.assertRaisesRegex(ValueError, "GR00T_EXEC_HORIZON"):
                self._runtime()

    def test_the_observation_has_the_shapes_check_observation_asserts(self) -> None:
        runtime = self._runtime()
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        state = np.zeros(48, dtype=np.float32)
        runtime.select(image, state)
        seen = runtime.policy.seen
        self.assertEqual(seen["video"]["left"].shape, (1, 1, 224, 224, 3))
        self.assertEqual(seen["video"]["left"].dtype, np.uint8)
        self.assertEqual(seen["state"]["proprio"].shape, (1, 1, 48))
        self.assertEqual(seen["state"]["proprio"].dtype, np.float32)
        self.assertTrue(runtime.prompt.startswith("Tamp the coffee"))
        self.assertEqual(
            seen["language"]["annotation.human.task_description"],
            [[runtime.prompt]],
        )

    def test_the_chunk_concatenates_in_our_80_d_order(self) -> None:
        """Permuting these groups would swap the hands for the SONIC decoder, which the
        80-D shape check downstream would NOT catch."""
        runtime = self._runtime()
        values, _fresh = runtime.select(
            np.zeros((224, 224, 3), dtype=np.uint8), np.zeros(48, dtype=np.float32)
        )
        self.assertEqual(values.shape, (80,))
        np.testing.assert_array_equal(values[0:64], 1.0)
        np.testing.assert_array_equal(values[64:71], 2.0)
        np.testing.assert_array_equal(values[71:78], 3.0)
        np.testing.assert_array_equal(values[78:80], 4.0)

    def test_one_forward_pass_feeds_many_ticks_and_fresh_chunk_says_which(self) -> None:
        runtime = self._runtime()
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        state = np.zeros(48, dtype=np.float32)
        freshness = [runtime.select(image, state)[1] for _ in range(3)]
        self.assertEqual(freshness, [True, False, False])

    def test_reset_drops_the_pending_chunk(self) -> None:
        """Otherwise a trial executes the previous trial's queued actions."""
        runtime = self._runtime()
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        state = np.zeros(48, dtype=np.float32)
        runtime.select(image, state)
        runtime.reset()
        with self.assertRaisesRegex(ValueError, "reset_trial"):
            runtime.select(image, state)
        runtime.reset_trial(trial_env("make_coffee"), 1)
        self.assertTrue(runtime.select(image, state)[1])

    def test_every_action_goes_through_the_canonical_80_d_check(self) -> None:
        runtime = self._runtime()
        runtime.select(np.zeros((224, 224, 3), dtype=np.uint8), np.zeros(48, dtype=np.float32))
        self.assertEqual(len(self.recorded), 1)
        self.assertEqual(self.recorded[0].shape, (80,))


if __name__ == "__main__":
    unittest.main()
