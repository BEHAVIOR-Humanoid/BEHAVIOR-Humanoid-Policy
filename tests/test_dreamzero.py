"""DreamZero recipe, shared-dataset contract, state noise and remote shim."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from language_fixture import trial_env
from behavior_humanoid_policy.policy.dreamzero import eval_adapter as dreamzero_eval  # noqa: E402
from behavior_humanoid_policy.policy import TRAINING_CONFIGS, training_config_cli_args  # noqa: E402
from behavior_humanoid_policy.policy.dreamzero import train_adapter as dreamzero  # noqa: E402
from behavior_humanoid_policy.serving.backends.dreamzero_backend import DreamZeroBackend  # noqa: E402
from behavior_humanoid_policy.training.noise import install_dreamzero_noise  # noqa: E402


VIEWS = ("left", "wrist_left", "wrist_right")


def write_dataset(root: Path, *, task: str = "pick groceries", length: int = 80) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "total_episodes": 1,
        "total_frames": length,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": 50,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            **{f"observation.images.{view}": {"dtype": "video", "shape": [224, 224, 3]} for view in VIEWS},
            "observation.state": {"dtype": "float32", "shape": [48]},
            "action": {"dtype": "float32", "shape": [80]},
        },
    }
    modality = {
        "video": {view: {"original_key": f"observation.images.{view}"} for view in VIEWS},
        "state": {"proprio": {"start": 0, "end": 48}},
        "action": {
            "sonic_latent": {"start": 0, "end": 64},
            "left_hand": {"start": 64, "end": 71},
            "right_hand": {"start": 71, "end": 78},
            "neck": {"start": 78, "end": 80},
        },
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    stat = lambda width: {key: [0.0] * width for key in ("mean", "std", "min", "max", "q01", "q99")}
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "modality.json").write_text(json.dumps(modality), encoding="utf-8")
    (meta / "stats.json").write_text(
        json.dumps({"observation.state": stat(48), "action": stat(80)}), encoding="utf-8"
    )
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": length, "tasks": [task]}) + "\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task}) + "\n", encoding="utf-8"
    )
    return root


class RecipeTest(unittest.TestCase):
    def test_preflight_uses_bundled_components_and_requires_all_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"DREAMZERO_ROOT": tmp, "DREAMZERO_PYTHON": sys.executable}
        ), patch.object(dreamzero, "check_dataset") as check:
            root = Path(tmp)
            vla = root / "src/dreamzero/groot/vla"
            for name in ("experiment/experiment.py", "configs/data/dreamzero/g1_bh.yaml"):
                (vla / name).parent.mkdir(parents=True)
                (vla / name).touch()
            config = vla / "configs/data/dreamzero/g1_bh.yaml"
            with self.assertRaisesRegex(ValueError, "G1 camera config"):
                dreamzero.TrainingConfig().preflight(root)
            config.write_bytes((Path(dreamzero.__file__).parent / "configs/g1_bh.yaml").read_bytes())
            base = root / "base"
            base.mkdir()
            (base / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}})
            )
            (base / "one.safetensors").write_bytes(b"one")
            tokenizer = root / "umt5"
            tokenizer.mkdir()
            (tokenizer / "tokenizer_config.json").write_text("{}")
            cfg = dreamzero.TrainingConfig(
                tokenizer_path=str(tokenizer), pretrained_model_path=str(base), wan_path=str(root / "missing")
            )
            with self.assertRaisesRegex(ValueError, "umt5"):
                cfg.preflight(root)
            (tokenizer / "spiece.model").write_bytes(b"tokenizer")
            with self.assertRaisesRegex(ValueError, "two.safetensors"):
                cfg.preflight(root)
            (base / "two.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "two.safetensors"):
                cfg.preflight(root)
            (base / "two.safetensors").write_bytes(b"two")
            cfg.preflight(root)
            check.assert_called_once_with(root, action_horizon=cfg.action_horizon, check_files=True)

    def test_uses_own_checkout_interpreter_and_cache(self) -> None:
        for overrides, home, root in [
            ({}, Path("/data/dreamzero_home"), dreamzero.REPO_ROOT.parent / "Psi0-DreamZero"),
            ({"DREAMZERO_HOME": "/dz", "DREAMZERO_ROOT": "/custom"}, Path("/dz"), Path("/custom")),
        ]:
            env = {"DATA_ROOT": "/data", "PSI_HOME": "/psi", "HF_HOME": "/psi/cache", **overrides}
            with self.subTest(overrides), patch.dict(os.environ, env, clear=True):
                self.assertEqual(dreamzero.dreamzero_python(), root / ".venv-dreamzero/bin/python")
                self.assertEqual(dreamzero.dreamzero_home(), home)
                run = dreamzero.TrainingConfig.run_env(env)
                self.assertEqual(run["PSI_HOME"], str(home))
                self.assertEqual(run["HF_HOME"], str(home / "cache"))
                self.assertEqual(run["HF_HUB_CACHE"], str(home / "cache/hub"))
                self.assertEqual(env["PSI_HOME"], "/psi")

    def test_rollout_uses_private_interpreter(self) -> None:
        from behavior_humanoid_policy.rollout import runtime as _rollout_runtime

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve() / "policy"
            python = repo.parent / "Psi0-DreamZero/.venv-dreamzero/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to("/usr/bin/true" if Path("/usr/bin/true").exists() else "/bin/true")
            env = dict(HOME=tmp, BHP_REPO_ROOT=str(repo), POLICY_BACKEND="dreamzero", DATA_ROOT=tmp, CHECKPOINT=tmp)
            _rollout_runtime.prepare_model(env, slurm=True)
            self.assertEqual(env["DREAMZERO_PYTHON"], str(python))
            self.assertEqual(env["CACHE_ROOT"], str(Path(tmp) / "dreamzero_home/cache"))

    def test_defaults_and_command_match_reference_shape(self) -> None:
        self.assertIn("dreamzero", TRAINING_CONFIGS)
        cfg = dreamzero.TrainingConfig()
        self.assertEqual((cfg.num_gpus, cfg.steps, cfg.learning_rate), (4, 6000, 1e-5))
        self.assertEqual((cfg.num_frames, cfg.action_horizon), (17, 32))
        self.assertEqual((cfg.max_state_dim, cfg.max_action_dim), (48, 80))
        with patch.dict(os.environ, {"DREAMZERO_NPROC_PER_NODE": "4"}, clear=False):
            command = cfg.build_command(
                dataset_root=Path("/tmp/ds"), output_dir=Path("/tmp/out"), job_name="run",
                recipe_args=training_config_cli_args("dreamzero"), extra_args=[],
            )
        self.assertIn("--nproc_per_node=4", command)
        self.assertIn("train_architecture=lora", command)
        self.assertIn("save_lora_only=true", command)
        self.assertIn("action_head_cfg.config.lora_rank=16", command)
        self.assertIn("action_horizon=32", command)
        self.assertIn("num_views=3", command)
        self.assertIn("frame_seqlen=784", command)
        import yaml

        data = yaml.safe_load((Path(dreamzero.__file__).parent / "configs/g1_bh.yaml").read_text())
        self.assertEqual(data["modality_config_bh"]["video"]["modality_keys"],
                         ["video.left", "video.wrist_left", "video.wrist_right"])
        self.assertTrue(any("zero2_offload.json" in arg for arg in command))
        self.assertIn(f"g1_bh_data_root={Path('/tmp/ds').resolve()}", command)

    def test_rejects_single_view_overrides(self) -> None:
        for override in ("num_views=1", "frame_seqlen=196", "modality_config_bh.video.modality_keys=[video.left]"):
            with self.subTest(override=override), self.assertRaises(ValueError):
                dreamzero.TrainingConfig.build_command(
                    dataset_root=Path("/tmp/ds"), output_dir=Path("/tmp/out"), job_name="run",
                    recipe_args=[], extra_args=[override],
                )

    def test_extra_flag_pairs_are_converted_to_hydra(self) -> None:
        command = dreamzero.TrainingConfig.build_command(
            dataset_root=Path("/tmp/ds"), output_dir=Path("/tmp/out"), job_name="run",
            recipe_args=[], extra_args=["--max_steps", "2", "training_args.learning_rate=2e-5"],
        )
        self.assertIn("max_steps=2", command)
        self.assertIn("training_args.learning_rate=2e-5", command)

    def test_run_env_enables_normalized_five_percent_noise(self) -> None:
        env = dreamzero.TrainingConfig.run_env({})
        self.assertEqual(env["BHP_STATE_NOISE"], "0.05")
        self.assertIn("src/dreamzero", env["PYTHONPATH"])

    def test_newest_complete_checkpoint_is_resumed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            complete = write_checkpoint(output, 1000)
            (complete / "trainer_state.json").write_text("{}", encoding="utf-8")
            (complete / "optimizer.pt").touch()
            (complete / "scheduler.pt").touch()
            (output / "checkpoint-2000").mkdir()
            command = dreamzero.TrainingConfig.build_command(
                dataset_root=Path("/tmp/ds"), output_dir=output, job_name="run",
                recipe_args=[], extra_args=[],
            )
        self.assertIn(f"++resume_from_checkpoint={complete}", command)


class DatasetContractTest(unittest.TestCase):
    def test_task_index_language_and_dimensions_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dreamzero.check_dataset(write_dataset(Path(tmp)), check_files=False)

    def test_rejects_missing_or_misshapen_wrist(self) -> None:
        for view, shape in (("wrist_right", None), ("wrist_left", [240, 424, 3])):
            with self.subTest(view=view), tempfile.TemporaryDirectory() as tmp:
                root = write_dataset(Path(tmp))
                path = root / "meta/info.json"
                info = json.loads(path.read_text())
                key = f"observation.images.{view}"
                if shape:
                    info["features"][key]["shape"] = shape
                else:
                    del info["features"][key]
                path.write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, view):
                    dreamzero.check_dataset(root, check_files=False)

    def test_empty_instruction_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp), task="")
            with self.assertRaisesRegex(ValueError, "empty task"):
                dreamzero.check_dataset(root, check_files=False)

    def test_short_temporal_window_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp), length=31)
            with self.assertRaisesRegex(ValueError, "32-frame"):
                dreamzero.check_dataset(root, check_files=False)


class NoiseTest(unittest.TestCase):
    class Transform:
        def __init__(self, training: bool) -> None:
            self.training = training

        def _prepare_state(self, data):
            state = np.asarray(data["state"], dtype=np.float32).copy()
            mask = np.ones_like(state, dtype=bool)
            mask[:, -1] = False
            return state, mask, state.shape[0]

    def test_noise_is_training_only_masked_deterministic_and_disableable(self) -> None:
        install_dreamzero_noise(self.Transform, 0.05)
        source = np.zeros((1, 48), dtype=np.float32)
        np.random.seed(7)
        first = self.Transform(True)._prepare_state({"state": source})[0]
        np.random.seed(7)
        second = self.Transform(True)._prepare_state({"state": source})[0]
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first[:, :-1], source[:, :-1]))
        np.testing.assert_array_equal(first[:, -1], source[:, -1])
        np.testing.assert_array_equal(
            self.Transform(False)._prepare_state({"state": source})[0], source
        )

        class Disabled:
            training = True

            def _prepare_state(self, data):
                state = np.asarray(data["state"], dtype=np.float32).copy()
                return state, np.ones_like(state, dtype=bool), state.shape[0]

        install_dreamzero_noise(Disabled, 0)
        np.testing.assert_array_equal(Disabled()._prepare_state({"state": source})[0], source)


def write_checkpoint(root: Path, step: int = 6000) -> Path:
    checkpoint = root / f"checkpoint-{step}"
    (checkpoint / "experiment_cfg").mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "experiment_cfg" / "conf.yaml").write_text("model: x\n", encoding="utf-8")
    (checkpoint / "experiment_cfg" / "metadata.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"")
    return checkpoint


class EvalContractTest(unittest.TestCase):
    def test_checkpoint_and_prompt_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = write_checkpoint(Path(tmp))
            self.assertEqual(
                dreamzero_eval.dreamzero_checkpoint_dir(checkpoint), (checkpoint, "6000")
            )
            client = Mock()
            client.ping.return_value = {"backend": "dreamzero", "action_shape": [32, 80]}
            remote = types.SimpleNamespace(RemotePolicyClient=Mock(return_value=client))
            with (patch.dict(sys.modules, {"behavior_humanoid_policy.serving.client": remote}),
                  patch.dict(os.environ, {"DREAMZERO_ENDPOINT": "mock"})):
                runtime = dreamzero_eval.DreamZeroRuntime(checkpoint, "cpu")
            runtime.reset_trial(trial_env("make_coffee"), 0)
            self.assertTrue(runtime.prompt.startswith("Tamp the coffee"))

    def test_incomplete_checkpoint_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = write_checkpoint(Path(tmp))
            (checkpoint / "experiment_cfg" / "metadata.json").unlink()
            with self.assertRaisesRegex(ValueError, "complete DreamZero"):
                dreamzero_eval.dreamzero_checkpoint_dir(checkpoint)

    def test_backend_resolves_tokenizer_for_relocated_wrist_checkpoint(self) -> None:
        class Policy:
            modality_configs = {"video": {"modality_keys": [f"video.{view}" for view in VIEWS]}}

            def __init__(self, *, tokenizer_path_override=None, **kwargs):
                self.tokenizer_path = tokenizer_path_override

        modules = {
            "dreamzero.groot.vla.data.schema": types.SimpleNamespace(EmbodimentTag=str),
            "dreamzero.groot.vla.model.n1_5.sim_policy": types.SimpleNamespace(GrootSimPolicy=Policy),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"DREAMZERO_HOME": tmp}, clear=True),
            patch.dict(sys.modules, modules),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.device_mesh.init_device_mesh"),
        ):
            checkpoint = write_checkpoint(Path(tmp))
            cache = Path(tmp) / "cache/checkpoints/umt5-xxl"
            cache.mkdir(parents=True)
            (cache / "tokenizer_config.json").write_text("{}")
            self.assertIsNone(DreamZeroBackend(checkpoint, device="cpu").policy.tokenizer_path)
            (cache / "spiece.model").touch()
            backend = DreamZeroBackend(checkpoint, device="cpu")
            self.assertEqual(backend.policy.tokenizer_path, str(cache))
            self.assertEqual(backend.image_keys, tuple(f"observation.images.{view}" for view in VIEWS))

            explicit = Path(tmp) / "custom"
            os.environ["DREAMZERO_TOKENIZER_PATH"] = str(explicit)
            with self.assertRaisesRegex(ValueError, "custom"):
                DreamZeroBackend(checkpoint, device="cpu")
            explicit.mkdir()
            (explicit / "tokenizer_config.json").write_text("{}")
            (explicit / "tokenizer.json").write_text("{}")
            self.assertEqual(DreamZeroBackend(checkpoint, device="cpu").policy.tokenizer_path, str(explicit))

    def test_backend_concatenates_actions_in_canonical_80d_order(self) -> None:
        self._assert_backend_action_mapping("")

    def test_backend_accepts_upstream_prefixed_action_names(self) -> None:
        self._assert_backend_action_mapping("action.")

    def test_backend_preserves_camera_identity_in_arbitrary_input_order(self) -> None:
        self._assert_backend_action_mapping("action.", VIEWS)

    def _assert_backend_action_mapping(self, prefix: str, views=("left",)) -> None:
        widths = {
            "sonic_latent": 64,
            "left_hand": 7,
            "right_hand": 7,
            "neck": 2,
        }
        action = {
            prefix + key: np.full((1, 32, width), index, dtype=np.float32)
            for index, (key, width) in enumerate(widths.items(), start=1)
        }

        class Policy:
            def lazy_joint_forward_causal(self, batch):
                self.batch = batch
                return types.SimpleNamespace(act=action), None

        class Batch:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        backend = DreamZeroBackend.__new__(DreamZeroBackend)
        backend.torch = torch
        backend.policy = Policy()
        backend.video_keys = tuple(f"video.{view}" for view in views)
        backend.image_keys = tuple(f"observation.images.{view}" for view in views)
        backend.state_key = "state.proprio"
        backend.language_key = "annotation.human.task_description"
        fake_tianshou = types.ModuleType("tianshou")
        fake_data = types.ModuleType("tianshou.data")
        fake_data.Batch = Batch
        fake_tianshou.data = fake_data
        with patch.dict(sys.modules, {"tianshou": fake_tianshou, "tianshou.data": fake_data}):
            images = {key: np.full((224, 224, 3), i, dtype=np.uint8)
                      for i, key in reversed(list(enumerate(backend.image_keys)))}
            state = np.zeros(48, dtype=np.float32)
            left = images["observation.images.left"]
            if len(views) > 1:
                with self.assertRaises(ValueError):
                    backend.act(left, state, "pick groceries")
            for invalid in (None, "", "  "):
                with self.assertRaisesRegex(ValueError, "prompt"):
                    backend.act(images, state, invalid)
            result = backend.act(images if len(views) > 1 else left, state, "pick groceries")
        for i, view in enumerate(views):
            received = backend.policy.batch.obs[f"video.{view}"]
            self.assertEqual(received.shape, (1, 224, 224, 3))
            np.testing.assert_array_equal(received, i)
        self.assertEqual(result.shape, (32, 80))
        np.testing.assert_array_equal(
            result[0],
            np.concatenate(
                [np.full(width, index) for index, width in enumerate(widths.values(), start=1)]
            ),
        )
        self.assertEqual(
            backend.policy.batch.obs["annotation.human.task_description"], "pick groceries"
        )

    def test_text_encoder_placement_preserves_weights_dtype_and_output(self) -> None:
        encoder = torch.nn.Linear(4, 3).double()
        inputs = torch.arange(8, dtype=torch.float64).reshape(2, 4)
        expected = encoder(inputs).detach().clone()
        weights = {key: value.clone() for key, value in encoder.state_dict().items()}
        backend = DreamZeroBackend.__new__(DreamZeroBackend)
        backend.torch = torch
        head = torch.nn.Module()
        head.text_encoder = encoder
        head.image_encoder = torch.nn.Linear(4, 3).double()
        backend.policy = types.SimpleNamespace(trained_model=types.SimpleNamespace(action_head=head))
        backend._place_text_encoder("cpu", "cpu")
        result = encoder(inputs)
        self.assertEqual(result.dtype, torch.float64)
        self.assertEqual(result.device.type, "cpu")
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        for key, value in encoder.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)

    def test_split_text_encoder_does_not_change_inferred_main_device(self) -> None:
        # CPU/meta verifies parameter-device inference without needing two GPUs.
        model = torch.nn.Module()
        model.action_head = torch.nn.Module()
        model.action_head.text_encoder = torch.nn.Linear(4, 3)
        model.action_head.image_encoder = torch.nn.Linear(4, 3)
        names = set(model.state_dict())
        backend = DreamZeroBackend.__new__(DreamZeroBackend)
        backend.torch = torch
        backend.policy = types.SimpleNamespace(trained_model=model)
        backend._place_text_encoder("meta", "cpu")
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertEqual(next(model.action_head.parameters()).device.type, "cpu")
        self.assertEqual(next(model.action_head.text_encoder.parameters()).device.type, "meta")
        self.assertEqual(set(model.state_dict()), names)

    def test_backend_rejects_nonfinite_action_component(self) -> None:
        action = {
            "sonic_latent": np.zeros((1, 32, 64), dtype=np.float32),
            "left_hand": np.zeros((1, 32, 7), dtype=np.float32),
            "right_hand": np.zeros((1, 32, 7), dtype=np.float32),
            "neck": np.full((1, 32, 2), np.nan, dtype=np.float32),
        }

        class Policy:
            def lazy_joint_forward_causal(self, _batch):
                return types.SimpleNamespace(act=action), None

        class Batch:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        backend = DreamZeroBackend.__new__(DreamZeroBackend)
        backend.torch = torch
        backend.policy = Policy()
        backend.video_keys = ("video.left",)
        backend.image_keys = ("observation.images.left",)
        backend.state_key = "state.proprio"
        backend.language_key = "annotation.human.task_description"
        fake_tianshou = types.ModuleType("tianshou")
        fake_data = types.ModuleType("tianshou.data")
        fake_data.Batch = Batch
        fake_tianshou.data = fake_data
        with patch.dict(sys.modules, {"tianshou": fake_tianshou, "tianshou.data": fake_data}):
            with self.assertRaisesRegex(ValueError, "finite"):
                backend.act(
                    np.zeros((224, 224, 3), dtype=np.uint8),
                    np.zeros(48, dtype=np.float32),
                    "pick groceries",
                )


if __name__ == "__main__":
    unittest.main()
