"""XR-1 conversion, normalization, policy registration, and isolated serving contracts."""

from __future__ import annotations

import json
import os
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_fixture import write_v3  # noqa: E402
from language_fixture import trial_env
from object_fixture import rendered_instruction
from behavior_humanoid_policy.policy.xr1.convert import convert_session as convert_from_v3
from behavior_humanoid_policy.policy import TRAINING_CONFIGS
from behavior_humanoid_policy.policy.xr1 import train_adapter as xr1
from behavior_humanoid_policy.policy.xr1.data import (
    action_chunk,
    normalize_action,
    denormalize_action,
    normalize_state,
)
from behavior_humanoid_policy.train import build_train_command


def requires(*modules):
    missing = [name for name in modules if name not in sys.modules and find_spec(name) is None]
    return unittest.skipIf(missing, "requires " + ", ".join(missing))


def checkpoint(path, step=10):
    path.mkdir(parents=True)
    for name in (
        "model_states.pt",
        "processor/config.json",
        "processor/tokenizer.json",
    ):
        p = path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("{}")
    (path / "xr1_checkpoint.json").write_text(
        json.dumps(
            dict(format=xr1.FORMAT, step=step, state_shape=[48], action_shape=[30, 80])
        )
    )
    (path / "run_config.json").write_text(json.dumps({"fps": 50}))
    (path / "stats.json").write_text("{}")
    return path


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.v3 = self.root / "v3"
        self.out = self.root / "converted"

    def test_v3_roundtrip_and_dataset_validation(self):
        cameras = {"observation.images.right": 10, "observation.images.wrist_right": 60,
                   "observation.images.left": 100, "observation.images.wrist_left": 160}
        write_v3(self.v3, episodes=[[0] * 35], img_size=224, cameras=cameras)
        convert_from_v3(self.v3, self.out)
        info = xr1.check_dataset(self.out)
        self.assertEqual(info["cameras"], ["ego", "wrist_left", "wrist_right"])
        self.assertNotIn("observation.images.right", info["features"])
        self.assertEqual(len(list((self.out / "videos").glob("*.mp4"))), 3)
        with np.load(self.out / "data/episode_000000.npz") as arrays:
            np.testing.assert_array_equal(
                arrays["state"][:, :29], np.arange(35 * 29).reshape(35, 29)
            )
            np.testing.assert_array_equal(
                arrays["action"][:, :64], np.repeat(np.arange(35)[:, None], 64, axis=1)
            )
            np.testing.assert_array_equal(
                arrays["action"][0, 64:], [5] * 7 + [6] * 7 + [7] * 2
            )
            np.testing.assert_array_equal(arrays["frame_index"], np.arange(35))
        stats = json.loads((self.out / "meta/stats.json").read_text())
        self.assertEqual(stats["counts"], list(range(35, 5, -1)))
        target = np.arange(2400, dtype=np.float32).reshape(30, 80)
        np.testing.assert_allclose(
            denormalize_action(normalize_action(target, stats), stats),
            target,
            rtol=1e-6,
            atol=1e-3,
        )
        self.assertTrue(np.isfinite(normalize_state(np.zeros(48), stats)).all())

    def test_training_rejects_missing_or_reordered_wrist_views(self):
        write_v3(self.v3, img_size=224)
        convert_from_v3(self.v3, self.out)
        path = self.out / "meta/info.json"
        info = json.loads(path.read_text())
        for cameras in (["ego"], ["ego", "ego_right"], ["ego", "wrist_right", "wrist_left"]):
            with self.subTest(cameras=cameras):
                path.write_text(json.dumps(dict(info, cameras=cameras)))
                with self.assertRaises(ValueError):
                    xr1.check_dataset(self.out, check_files=False)

    def test_a_version_2_source_is_refused(self):
        from behavior_humanoid_policy.language.stage_language import StageLanguageError

        v3 = write_v3(self.v3, img_size=224)
        manifest = json.loads((v3 / "conversion_manifest.json").read_text())
        manifest["language_version"] = 2
        (v3 / "conversion_manifest.json").write_text(json.dumps(manifest))
        target = self.root / "xr1-from-v2"
        with self.assertRaisesRegex(StageLanguageError, "language version 2"):
            convert_from_v3(v3, target)
        self.assertFalse(target.exists())

    def test_one_instruction_and_action_horizon_per_episode(self):
        task = "checkout_grocery_at_checkout_counter"
        write_v3(self.v3, task, [range(14)], img_size=224)
        convert_from_v3(self.v3, self.out)
        with np.load(self.out / "data/episode_000000.npz") as arrays:
            self.assertEqual(set(arrays.files), {"state", "action", "task_index", "frame_index"})
            np.testing.assert_array_equal(arrays["task_index"], np.zeros(14))
            values, mask, n = action_chunk(arrays["action"], 1)
            self.assertEqual(n, 13)
            self.assertTrue(mask[:n].all())
            self.assertFalse(mask[n:].any())
            np.testing.assert_array_equal(values[n:], np.repeat(values[n-1:n], 30 - n, axis=0))
        prompts = (self.out / "meta/tasks.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["task"] for line in prompts], [rendered_instruction(task)])
        stats = json.loads((self.out / "meta/stats.json").read_text())
        self.assertEqual(stats["counts"], list(range(14, 0, -1)) + [0] * 16)

    def test_conversion_keeps_all_full_instructions(self):
        task = "cut_vegetables"
        assets = [{"vegetable": "onion"}, {"vegetable": "cucumber"}]
        write_v3(self.v3, task, [range(5), range(8)], img_size=224, assets=assets)
        convert_from_v3(self.v3, self.out)
        rows = (self.out / "meta/tasks.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["task"] for row in rows],
                         [rendered_instruction(task, a) for a in assets])
        for index in range(2):
            with np.load(self.out / f"data/episode_{index:06d}.npz") as arrays:
                self.assertTrue((arrays["task_index"] == index).all())

    def test_legacy_arrays_cannot_be_reused(self):
        write_v3(self.v3, img_size=224)
        convert_from_v3(self.v3, self.out)
        path = self.out / "data/episode_000000.npz"
        with np.load(path) as arrays:
            fields = dict(arrays)
        np.savez(path, **fields, substage_index=fields["task_index"])
        with self.assertRaisesRegex(ValueError, "unexpected arrays"):
            xr1.check_dataset(self.out)

    def test_bad_annotations_do_not_publish_or_replace_existing(self):
        write_v3(self.v3, img_size=224)
        path = self.v3 / "conversion_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["episodes"][0]["task_index"] = 1
        path.write_text(json.dumps(manifest))
        self.out.mkdir()
        (self.out / "original").write_text("keep")
        with self.assertRaises(ValueError):
            convert_from_v3(self.v3, self.out, overwrite=True)
        self.assertEqual((self.out / "original").read_text(), "keep")
        self.assertFalse(list(self.root.glob("*.staging-*")))

    def test_preserves_the_v3_action_shift_and_copies_the_video(self):
        from behavior_humanoid_policy.data.episode_video import video_frame_count

        write_v3(self.v3, episodes=[[0] * 34], img_size=224, action_shift=1)
        convert_from_v3(self.v3, self.out)
        xr1.check_dataset(self.out, check_files=True)
        with np.load(self.out / "data/episode_000000.npz") as arrays:
            np.testing.assert_array_equal(arrays["frame_index"], np.arange(34))
            np.testing.assert_array_equal(arrays["state"][:, :29], np.arange(34 * 29).reshape(34, 29))
            np.testing.assert_array_equal(arrays["action"][:, 0], np.arange(1, 35))
        annotation = json.loads((self.out / "episodes/episode_000000.json").read_text())
        for name in annotation["videos"].values():
            self.assertEqual(video_frame_count(self.out / name), 34)
        manifest = json.loads((self.out / "conversion_manifest.json").read_text())
        self.assertEqual((manifest["source_format"], manifest["action_shift"]), ("lerobot_v3.0", 1))

    def test_source_frames_preserve_stride_gaps_and_shift(self):
        rows = np.array([2, 4, 8, 10, 12, 14, 18, 20, 22, 24])
        write_v3(self.v3, "checkout_grocery_at_checkout_counter", [rows], img_size=224,
                 source_frames=rows, action_shift=2, frame_skip=2)
        convert_from_v3(self.v3, self.out)
        with np.load(self.out / "data/episode_000000.npz") as arrays:
            np.testing.assert_array_equal(arrays["frame_index"], np.arange(len(rows)))
            np.testing.assert_array_equal(arrays["state"][:, :29], np.arange(25 * 29).reshape(25, 29)[rows])
            np.testing.assert_array_equal(arrays["action"][:, 0], rows + 2)

    def test_frame_labels_must_match_episode_and_have_no_old_columns(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from behavior_humanoid_policy.data.prepare import prepare

        write_v3(self.v3, img_size=224)
        (self.v3 / "conversion_manifest.json").unlink()
        path = self.v3 / "data/chunk-000/file-000.parquet"
        source = pq.read_table(path)
        bad = source.set_column(source.schema.get_field_index("task_index"), "task_index",
                                pa.array([0, 0, 0, 0, 1, 0]))
        legacy = source.append_column("substage_index", source["task_index"])
        for table, error in ((bad, "task indices"), (legacy, "substage_index")):
            with self.subTest(error=error):
                pq.write_table(table, path)
                with self.assertRaisesRegex(ValueError, error):
                    prepare(self.v3, "xr1", dry_run=True)
                with self.assertRaisesRegex(ValueError, error):
                    convert_from_v3(self.v3, self.out)
                self.assertFalse(self.out.exists())

    def test_reject_nonfinite_actions(self):
        write_v3(self.v3, img_size=224)
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.v3 / "data/chunk-000/file-000.parquet"
        table = pq.read_table(path)
        actions = table["action"].to_pylist()
        actions[0][0] = float("nan")
        column = table.schema.get_field_index("action")
        pq.write_table(table.set_column(column, "action", pa.array(actions)), path)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            convert_from_v3(self.v3, self.out)
        self.assertFalse(self.out.exists())

    def test_dataset_check_rejects_wrong_stats_and_escaping_video(self):
        write_v3(self.v3, episodes=[[0] * 35], img_size=224)
        convert_from_v3(self.v3, self.out)
        p = self.out / "episodes/episode_000000.json"
        a = json.loads(p.read_text())
        a["videos"]["wrist_right"] = "../../outside.mp4"
        p.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError, "escapes"):
            xr1.check_dataset(self.out)
        p = self.out / "meta/stats.json"
        a = json.loads(p.read_text())
        a["mean"] = [[0] * 60] * 30
        p.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError, "mean must have shape"):
            xr1.check_dataset(self.out)


class RecipeTest(unittest.TestCase):
    def test_prepared_asset_directory_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DATA_ROOT": tmp}, clear=True):
            self.assertEqual(xr1.xr1_home(), xr1.REPO_ROOT / "checkpoints/xr1")
            shared = Path(tmp) / "xr1_home"
            shared.mkdir()
            (shared / "assets.json").touch()
            self.assertEqual(xr1.xr1_home(), shared)
            os.environ["XR1_HOME"] = tmp
            self.assertEqual(xr1.xr1_home(), Path(tmp))

    def setUp(self) -> None:
        # Recipes default to an epoch count, so building a command reads the dataset size.
        # These tests check argv only; the epoch arithmetic is covered in test_epochs.py.
        for config_type in TRAINING_CONFIGS.values():
            patcher = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_single_task_uses_the_h200_process_count(self):
        cmd = build_train_command(Path("/data/xr1"), policy="xr1", output_dir=Path("/runs/train"))
        wanted = xr1.TrainingConfig.defaults_for(multitask=False).num_gpus
        self.assertEqual(wanted, 4)
        self.assertIn(f"--nproc_per_node={wanted}", cmd)

    def test_gpu_and_cpu_adam_share_the_optimizer_hyperparameters(self):
        from behavior_humanoid_policy.policy.xr1.trainer import optimization_config
        for offload, kind in ((False, "deepspeed.ops.adam.FusedAdam"), (True, "deepspeed.ops.adam.DeepSpeedCPUAdam")):
            with self.subTest(offload=offload):
                optimizer, strategy = optimization_config(xr1.TrainingConfig(weight_decay=0.03, offload_optimizer=offload))
                self.assertEqual(optimizer["type"], kind)
                self.assertEqual(optimizer["params"], dict(lr=1.0, betas=[0.9, 0.95], weight_decay=0.03, eps=1e-8))
                self.assertEqual(strategy["stage"], 2)
                self.assertEqual(strategy["offload_optimizer"], offload)
        self.assertFalse(xr1.TrainingConfig().offload_optimizer, "Adam runs on the GPU by default")

    def test_rank_seeds_and_single_process_shuffle(self):
        from behavior_humanoid_policy.policy.xr1.trainer import rank_seed, train_sampler

        # Model-side randomness: seed + RANK on each rank, as upstream's cfg_utils.helper.
        self.assertEqual([rank_seed(7, {"RANK": str(r), "WORLD_SIZE": "4"}) for r in range(4)], [7, 8, 9, 10])
        self.assertEqual(rank_seed(7, {}), 7)
        self.assertIsNone(train_sampler(range(103), 7, {"WORLD_SIZE": "1"}))

    @requires("torch")
    def test_each_rank_draws_its_own_noise_over_a_shared_data_order(self):
        from behavior_humanoid_policy.policy.xr1.trainer import rank_seed, train_sampler

        # The data order: one seed on every rank, so their shares split each epoch exactly.
        dataset = list(range(103))
        samplers = [train_sampler(dataset, 7, {"RANK": str(r), "WORLD_SIZE": "4"}) for r in range(4)]
        orders = []
        for epoch in (0, 1):
            shares = []
            for sampler in samplers:
                sampler.set_epoch(epoch)
                shares.append(list(sampler))
            seen = [i for share in shares for i in share]
            self.assertEqual({len(share) for share in shares}, {26})  # 103 padded to 104
            self.assertEqual(set(seen), set(dataset))
            self.assertEqual(len(seen) - len(set(seen)), 1)  # only the one padding repeat
            orders.append(shares)
        self.assertNotEqual(orders[0], orders[1], "each epoch reshuffles")
        # Seeded per rank instead (Lightning's own sampler under rank_seed) the shares overlap.
        from torch.utils.data import DistributedSampler
        overlapping = [i for r in range(4) for i in DistributedSampler(
            dataset, num_replicas=4, rank=r, shuffle=True, seed=rank_seed(7, {"RANK": str(r)}))]
        self.assertLess(len(set(overlapping)), len(dataset))

    def test_command_override_reaches_torchrun_and_parser(self):
        from behavior_humanoid_policy.policy.xr1.trainer import parse_args

        cmd = build_train_command(
            Path("/data/xr1"),
            policy="xr1",
            output_dir=Path("/runs/train"),
            extra_args=["--num_gpus", "4", "--steps", "2", "--wandb_enable", "true", "--prefetch_factor", "3"],
        )
        self.assertIn("--nproc_per_node=4", cmd)
        args, recipe = parse_args(cmd[cmd.index("--dataset") :])
        self.assertEqual(
            (recipe.num_gpus, recipe.steps, recipe.wandb_enable), (4, 2, True)
        )
        self.assertEqual(recipe.prefetch_factor, 3)
        self.assertEqual(xr1.TrainingConfig().prefetch_factor, 4)  # upstream's
        with self.assertRaises(ValueError):
            xr1.TrainingConfig(prefetch_factor=0).validate()

    def test_resume_rejects_changed_episode_assignment_even_with_identical_prompts(self):
        from behavior_humanoid_policy.policy.xr1.trainer import validate_resume

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "model": {"backbone_path": "/tmp/base"}, "state_noise": 0.05,
                "episode_tasks": [[0, 10], [1, 20]], "task_indices": {"cut_vegetables": [0, 1]},
                "cameras": ["ego", "wrist_left", "wrist_right"], "fps": 50,
            }
            recipe = xr1.TrainingConfig(freeze_language_backbone=False, freeze_vision_encoder=False)
            (root / "stats.json").write_text("{}")
            (root / "trainer.ckpt").touch()
            (root / "run_config.json").write_text(json.dumps(config))
            validate_resume(root, config, recipe, {})
            for key, value in (
                ("episode_tasks", [[1, 10], [0, 20]]), ("episode_tasks", [[0, 9], [1, 21]]),
                ("task_indices", {"cut_vegetables": [1, 0]}), ("cameras", ["ego"]),
                ("fps", 25), ("state_noise", 0.2),
            ):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    validate_resume(root, {**config, key: value}, recipe, {})

    def test_xr1_prompt_must_be_nonempty_text(self):
        from behavior_humanoid_policy.policy.xr1.model import prompt_messages

        for prompt in (None, False, 1, "", "  ", "..."):
            with self.subTest(prompt=prompt), self.assertRaisesRegex(ValueError, "non-empty instruction"):
                prompt_messages(object(), prompt)

    def test_checkpoint_discovery_ignores_partial_and_is_relocatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = checkpoint(root / "checkpoint-10")
            (root / "checkpoint-20").mkdir()
            (root / ".checkpoint-30.staging").mkdir()
            self.assertEqual(xr1.checkpoint_dir(root), good.resolve())
            moved = root / "moved"
            good.rename(moved)
            self.assertEqual(xr1.checkpoint_dir(moved), moved.resolve())
            (moved / "training_stage_language.json").write_text("not JSON")
            self.assertEqual(xr1.checkpoint_dir(moved), moved.resolve())


class ServingTest(unittest.TestCase):
    @requires("zmq", "msgpack")
    def test_real_ipc_xr1_shape_and_error_propagation(self):
        from behavior_humanoid_policy.serving.server import serve
        from behavior_humanoid_policy.serving.client import (
            RemotePolicyClient,
            RemotePolicyError,
        )

        class Backend:
            backend_name = "xr1"
            image_shape = (224, 224, 3)
            state_shape = (48,)
            action_shape = (30, 80)

            def reset(self):
                pass

            def close(self):
                pass

            def act(self, image, state, prompt):
                if not prompt:
                    raise ValueError("empty prompt")
                return np.ones(self.action_shape, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            endpoint = f"ipc://{tmp}/test.sock"
            backend = Backend()
            thread = threading.Thread(
                target=serve, args=(backend, endpoint), daemon=True
            )
            thread.start()
            client = RemotePolicyClient(endpoint, timeout_s=2, action_shape=(30, 80))
            try:
                self.assertEqual(client.ping()["backend"], "xr1")
                self.assertEqual(
                    client.act(
                        np.zeros((224, 224, 3), dtype=np.uint8), np.zeros(48), "pick"
                    ).shape,
                    (30, 80),
                )
                with self.assertRaisesRegex(RemotePolicyError, "empty prompt"):
                    client.act(np.zeros(1), np.zeros(1), "")
            finally:
                client.close(shutdown=True)
                thread.join(3)
            self.assertFalse(thread.is_alive())

    @requires("torch", "zmq", "msgpack")
    def test_runtime_requires_the_evaluators_state_and_action_widths(self):
        import types
        from behavior_humanoid_policy.serving.client import RemotePolicyClient
        from behavior_humanoid_policy.policy.xr1.eval_adapter import Xr1Runtime, runtime_factory
        from behavior_humanoid_policy.serving.server import serve

        prompts = []

        def server(state_width, action_width, tmp, name):
            class Backend:
                backend_name = "xr1"
                image_shape = (224, 224, 3)
                state_shape = (state_width,)
                action_shape = (30, action_width)

                def reset(self):
                    pass

                def close(self):
                    pass

                def act(self, image, state, prompt):
                    prompts.append(prompt)
                    if np.asarray(state).shape != self.state_shape:
                        raise ValueError(f"state {np.asarray(state).shape}")
                    return np.ones(self.action_shape, dtype=np.float32)

            endpoint = f"ipc://{tmp}/{name}.sock"
            thread = threading.Thread(target=serve, args=(Backend(), endpoint), daemon=True)
            thread.start()
            return endpoint, thread

        inference = types.ModuleType("behavior_humanoid.rollout.policy_inference")
        inference.split_policy_action = lambda action: self.assertEqual(action.shape, (80,))
        rollout = types.ModuleType("behavior_humanoid.rollout")
        rollout.policy_inference = inference
        modules = {"behavior_humanoid": types.ModuleType("behavior_humanoid"), "behavior_humanoid.rollout": rollout,
                   "behavior_humanoid.rollout.policy_inference": inference}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            ckpt = checkpoint(Path(tmp) / "ckpt")
            endpoint, thread = server(48, 80, tmp, "valid")
            env = {"XR1_PROMPT": "Fixture task.", "XR1_ENDPOINT": endpoint}
            with patch.dict(os.environ, env):
                runtime = runtime_factory(ckpt).load(device="cpu")
                try:
                    state = np.zeros(48, np.float32)
                    runtime.reset_trial(trial_env("make_coffee"), 0)
                    action, fresh = runtime.select(np.zeros((224, 224, 3), np.uint8), state)
                    self.assertEqual(prompts, [rendered_instruction("make_coffee")])
                    self.assertTrue(fresh)
                    self.assertEqual(action.shape, (80,))
                finally:
                    runtime.client.close(shutdown=True)
                    thread.join(3)
            for state, action in ((46, 78), (46, 80), (48, 78)):
                with self.subTest(state=state, action=action):
                    endpoint, thread = server(state, action, tmp, f"{state}_{action}")
                    try:
                        with patch.dict(os.environ, {**env, "XR1_ENDPOINT": endpoint}), self.assertRaises(ValueError):
                            Xr1Runtime(ckpt, "cpu")
                    finally:
                        RemotePolicyClient(endpoint, timeout_s=2, action_shape=(30, action)).close(shutdown=True)
                        thread.join(3)

    @requires("torch")
    def test_pretrained_projection_allowlist_and_strict_other_keys(self):
        import torch
        from behavior_humanoid_policy.policy.xr1.model import load_pretrained, PROJECTION_KEYS

        class Model:
            def state_dict(self):
                return {k: torch.zeros(2, 3) for k in PROJECTION_KEYS} | {
                    "model.backbone": torch.zeros(4, 4)
                }

            def load_state_dict(self, state, strict):
                from types import SimpleNamespace

                return SimpleNamespace(
                    missing_keys=list(PROJECTION_KEYS), unexpected_keys=[]
                )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.pt"
            weights = {k: torch.ones(2, 2) for k in PROJECTION_KEYS} | {
                "model.backbone": torch.ones(4, 4)
            }
            torch.save({"module": weights}, path)
            self.assertEqual(load_pretrained(Model(), path)["loaded_tensors"], 1)
            weights["model.backbone"] = torch.ones(3, 4)
            torch.save({"module": weights}, path)
            with self.assertRaisesRegex(ValueError, "exactly the five"):
                load_pretrained(Model(), path)


class CheckpointLifecycleTest(unittest.TestCase):
    @requires("torch", "lightning")
    def test_publish_restore_keep_two_and_do_not_publish_failed_save(self):
        from types import SimpleNamespace

        import torch
        from behavior_humanoid_policy.policy.xr1.trainer import checkpoint_callback

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "train"
            output.mkdir()
            processor = root / "processor"
            processor.mkdir()
            (processor / "config.json").write_text("{}")
            (processor / "tokenizer.json").write_text("{}")
            model = torch.nn.Linear(2, 3)
            config = {
                "model": {"state_dim": 48, "action_length": 30, "action_dim": 80},
            }
            callback = checkpoint_callback(
                output, xr1.TrainingConfig(save_total_limit=2), config, {}, processor
            )
            trainer = SimpleNamespace(
                global_step=1,
                is_global_zero=True,
                strategy=SimpleNamespace(barrier=lambda: None),
                save_checkpoint=lambda path: torch.save(
                    {"step": trainer.global_step}, path
                ),
            )
            for step in (1, 2, 3):
                trainer.global_step = step
                callback.save(trainer, model)
            self.assertEqual(
                sorted(p.name for p in output.glob("checkpoint-*")),
                ["checkpoint-2", "checkpoint-3"],
            )
            self.assertFalse((output / "checkpoint-3/training_stage_language.json").exists())
            marker = json.loads((output / "checkpoint-3/xr1_checkpoint.json").read_text())
            self.assertEqual(marker["format"], xr1.FORMAT)
            self.assertEqual(marker["step"], 3)
            self.assertEqual(marker["state_shape"], [48])
            self.assertEqual(marker["action_shape"], [30, 80])
            saved = torch.load(
                output / "checkpoint-3/model_states.pt", weights_only=True
            )["module"]
            clone = torch.nn.Linear(2, 3)
            clone.load_state_dict(saved, strict=True)
            torch.testing.assert_close(model.weight, clone.weight)
            self.assertEqual(
                torch.load(output / "checkpoint-3/trainer.ckpt", weights_only=True)[
                    "step"
                ],
                3,
            )
            resumed = checkpoint_callback(
                output, xr1.TrainingConfig(), config, {}, processor, initial_step=3
            )
            resumed.save(
                trainer, model
            )  # No duplicate publication at the resumed step.
            trainer.global_step = 4

            def broken(path):
                raise OSError("disk full")

            trainer.save_checkpoint = broken
            with self.assertRaisesRegex(OSError, "disk full"):
                callback.save(trainer, model)
            self.assertEqual(xr1.checkpoint_dir(output).name, "checkpoint-3")
            self.assertFalse((output / "checkpoint-4").exists())


class LauncherTest(unittest.TestCase):
    def test_shell_builds_isolated_launcher_and_rejects_shared_gpu_and_workers(self):
        from shell_harness import ClusterHarness

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = ClusterHarness(root)
            ckpt = checkpoint(root / "xr1/checkpoint-10")
            args = dict(
                CHECKPOINT=str(ckpt),
                ACTIVITY="fixture_task",
                MAX_TICKS="2000",
                OUT_DIR=str(root / "out"),
                BH_REPO_ROOT=str(harness.bh_repo),
                POLICY_BACKEND="xr1",
                ISAAC_PYTHON=str(harness.bin / "python"),
                XR1_SERVER_DEVICE="cuda:1",
                BHP_DRY_RUN="1",
                XR1_PYTHON=str(harness.bin / "python"),
            )
            result = harness.run("slurm/sbatch_rollout.sh", **args)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("behavior_humanoid_policy.policy.xr1.launch", result.stdout)
            self.assertIn("scripts/policy_eval_isaac.py", result.stdout)
            self.assertIn("--policy-shim behavior_humanoid_policy.policy.xr1.eval_adapter", result.stdout)
            result = harness.run("slurm/sbatch_rollout.sh", **dict(args, ROLLOUT_WORKERS="2"))
            self.assertIn("requires ROLLOUT_WORKERS=1", result.stderr)
            result = harness.run(
                "slurm/sbatch_rollout.sh",
                **dict(args, XR1_SERVER_DEVICE="cuda:0"),
            )
            self.assertIn("separate model GPU", result.stderr)

    @requires("zmq", "msgpack")
    def test_launcher_cleans_server_after_success_failure_timeout_and_signal(self):
        import sys
        import time

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt = checkpoint(root / "checkpoint-1")
            executable = root / "fake-model-python"
            executable.write_text(
                "#!"
                + sys.executable
                + "\n"
                + """
import os
from pathlib import Path
import sys
import time
Path(os.environ['TEST_SERVER_PID']).write_text(str(os.getpid()))
mode = os.environ['TEST_SERVER_MODE']
if mode == 'exit':
    raise SystemExit(12)
if mode == 'hang':
    time.sleep(60)
from behavior_humanoid_policy.serving.server import serve
import numpy as np
class Backend:
    backend_name = 'xr1'
    image_shape = (224,224,3)
    state_shape = (48,)
    action_shape = (30,80)
    def act(self, image, state, prompt): return np.zeros((30,80), dtype=np.float32)
    def reset(self): pass
    def close(self): pass
endpoint = sys.argv[sys.argv.index('--endpoint') + 1]
ready = Path(sys.argv[sys.argv.index('--ready-file') + 1])
Path(os.environ['TEST_SERVER_ENDPOINT']).write_text(endpoint)
serve(Backend(), endpoint, ready_file=ready)
"""
            )
            executable.chmod(0o755)
            env = dict(
                os.environ,
                CHECKPOINT=str(ckpt),
                OUT_DIR=str(root / "out"),
                PYTHONPATH=os.pathsep.join(filter(None, (str(SRC), os.environ.get("PYTHONPATH")))),
                XR1_PYTHON=str(executable),
                XR1_ROOT=str(root),
                TEST_SERVER_PID=str(root / "pid"),
                TEST_SERVER_ENDPOINT=str(root / "endpoint"),
            )
            evaluator = """
import os
import sys
from behavior_humanoid_policy.serving.client import RemotePolicyClient
import numpy as np
client = RemotePolicyClient(os.environ['XR1_ENDPOINT'], action_shape=(30,80))
assert client.ping()['backend'] == 'xr1'
assert client.act(np.zeros((224,224,3),dtype=np.uint8),np.zeros(48,dtype=np.float32),'test').shape == (30,80)
client.close()
sys.exit(int(os.environ['TEST_EVALUATOR_RC']))
"""
            command = [
                sys.executable,
                "-m",
                "behavior_humanoid_policy.policy.xr1.launch",
                "--",
                sys.executable,
                "-c",
                evaluator,
            ]
            for mode, evaluator_rc, expected in [
                ("ok", 0, 0),
                ("ok", 7, 7),
                ("exit", 0, 1),
                ("hang", 0, 1),
            ]:
                with self.subTest(mode=mode, evaluator_rc=evaluator_rc):
                    (root / "pid").unlink(missing_ok=True)
                    result = subprocess.run(
                        command,
                        env=dict(
                            env,
                            TEST_SERVER_MODE=mode,
                            TEST_EVALUATOR_RC=str(evaluator_rc),
                            XR1_STARTUP_TIMEOUT_S="1" if mode == "hang" else "10",
                        ),
                        text=True,
                        capture_output=True,
                        timeout=20,
                    )
                    self.assertEqual(
                        result.returncode, expected, result.stdout + result.stderr
                    )
                    self.assertTrue((root / "pid").exists())
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int((root / "pid").read_text()), 0)
                    if (root / "endpoint").exists():
                        self.assertFalse(
                            Path(
                                (root / "endpoint").read_text().removeprefix("ipc://")
                            ).parent.exists()
                        )
            (root / "pid").unlink()
            process = subprocess.Popen(
                command,
                env=dict(
                    env,
                    TEST_SERVER_MODE="hang",
                    TEST_EVALUATOR_RC="0",
                    XR1_STARTUP_TIMEOUT_S="30",
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10
                while (
                    not (root / "pid").exists()
                    and process.poll() is None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                self.assertTrue((root / "pid").exists())
                process.terminate()
                stdout, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 143, stdout + stderr)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((root / "pid").read_text()), 0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    unittest.main()
