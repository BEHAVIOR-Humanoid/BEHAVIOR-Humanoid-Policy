"""GR00T recipe: argv construction, environment knobs, and dataset validation.

Runs without Isaac-GR00T installed, exactly as the Psi-0 tests run without Psi-0: the
recipe is pure configuration and ``check_dataset`` reads JSON, so neither imports gr00t.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.policy import (  # noqa: E402
    TRAINING_CONFIGS,
    training_config_cli_args,
)
from behavior_humanoid_policy.policy.gr00t import train_adapter as gr00t  # noqa: E402

TrainingConfig = gr00t.TrainingConfig
VIEWS = ("left", "wrist_left", "wrist_right")
VIDEO_FEATURES = {
    f"observation.images.{view}": {"dtype": "video", "shape": [224, 224, 3]}
    for view in VIEWS
}


def write_dataset(root: Path, **overrides: object) -> Path:
    """A minimal but genuinely valid v2.1 GR00T tree."""
    root = Path(root)
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "behavior_humanoid",
        "total_episodes": 3,
        "total_frames": 300,
        "total_tasks": 1,
        "fps": 50,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            **VIDEO_FEATURES,
            "observation.state": {"dtype": "float32", "shape": [48]},
            "action": {"dtype": "float32", "shape": [80]},
        },
    }
    info.update(overrides.get("info", {}))  # type: ignore[arg-type]
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")

    modality = overrides.get(
        "modality",
        {
            "state": {"proprio": {"start": 0, "end": 48}},
            "action": {
                "sonic_latent": {"start": 0, "end": 64},
                "left_hand": {"start": 64, "end": 71},
                "right_hand": {"start": 71, "end": 78},
                "neck": {"start": 78, "end": 80},
            },
            "video": {view: {"original_key": f"observation.images.{view}"} for view in VIEWS},
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        },
    )
    if modality is not None:
        (meta / "modality.json").write_text(json.dumps(modality), encoding="utf-8")

    def stat(width: int) -> dict[str, list[float]]:
        return {name: [0.0] * width for name in ("mean", "std", "min", "max", "q01", "q99")}

    stats = overrides.get("stats", {"observation.state": stat(48), "action": stat(80)})
    if stats is not None:
        (meta / "stats.json").write_text(json.dumps(stats), encoding="utf-8")

    for name in ("episodes.jsonl", "tasks.jsonl"):
        if overrides.get(name, True):
            (meta / name).write_text("{}\n", encoding="utf-8")
    return root


class ArgvTest(unittest.TestCase):
    def setUp(self) -> None:
        # Recipes default to an epoch count, so building a command reads the dataset size.
        # These tests check argv only; the epoch arithmetic is covered in test_epochs.py.
        for config_type in TRAINING_CONFIGS.values():
            patcher = patch.object(config_type, "training_frames", classmethod(lambda cls, root: 100_000))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_recipe_emits_strict_flag_value_pairs(self) -> None:
        args = training_config_cli_args("gr00t")
        self.assertEqual(len(args) % 2, 0)
        self.assertTrue(all(token.startswith("--") for token in args[0::2]), args[0::2])

    def test_environment_only_knobs_are_never_on_the_command_line(self) -> None:
        """GR00T has no CLI for these three; emitting them would be a tyro parse error."""
        args = training_config_cli_args("gr00t")
        for absent in ("--action-horizon", "--policy.action_horizon", "--state-noise",
                       "--policy.state_noise", "--backbone-model-name"):
            self.assertNotIn(absent, args)

    def test_booleans_become_tyro_flags(self) -> None:
        command = self._command()
        # tyro spells booleans --x / --no-x; "--tune-llm false" is a parse error.
        self.assertIn("--no-tune-llm", command)
        self.assertIn("--tune-projector", command)
        self.assertNotIn("false", command)
        self.assertNotIn("true", command)

    def test_boolean_overrides_reach_final_command_as_switches(self) -> None:
        from behavior_humanoid_policy.train import build_train_command

        for enabled in (False, True):
            overrides = [token for flag in TrainingConfig.boolean_flags()
                         for token in (flag, str(enabled).lower())]
            command = build_train_command(
                Path("/tmp/ds"), policy="gr00t", output_dir=Path("/tmp/out"),
                extra_args=overrides,
            )
            self.assertNotIn("true", command)
            self.assertNotIn("false", command)
            for flag in TrainingConfig.boolean_flags():
                expected = flag if enabled else f"--no-{flag[2:]}"
                opposite = f"--no-{flag[2:]}" if enabled else flag
                self.assertEqual(command.count(expected), 1)
                self.assertNotIn(opposite, command)

    def test_raw_boolean_overrides_and_other_arguments_are_preserved(self) -> None:
        for extra, expected in [
            (["--tune-llm=true"], "--tune-llm"),
            (["--tune-llm", "false"], "--no-tune-llm"),
            (["--no-tune-llm"], "--no-tune-llm"),
            (["--no-tune-llm=false"], "--tune-llm"),
        ]:
            with self.subTest(extra=extra):
                command = self._command(extra_args=extra + ["--learning-rate", "0.00002"])
                self.assertEqual(command.count(expected), 1)
                opposite = "--no-tune-llm" if expected == "--tune-llm" else "--tune-llm"
                self.assertNotIn(opposite, command)
                self.assertEqual(command[-2:], ["--learning-rate", "0.00002"])
        for raw in ["--tune-llm=invalid", "--tune-llm="]:
            with self.assertRaises(ValueError):
                self._command(extra_args=[raw])

    def test_color_jitter_becomes_flat_key_value_tokens(self) -> None:
        command = self._command()
        start = command.index("--color-jitter-params")
        self.assertEqual(
            command[start + 1 : start + 9],
            ["brightness", "0.3", "contrast", "0.4", "saturation", "0.5", "hue", "0.08"],
        )

    def test_learning_rate_is_the_reference_runs_value_not_upstreams(self) -> None:
        # FinetuneConfig defaults to 1e-4; the runs that produced the reference scores
        # used 1e-5, and silently reverting to upstream's would be hard to notice.
        self.assertEqual(TrainingConfig().learning_rate, 1e-05)

    def test_single_gpu_is_bare_python_and_multi_gpu_is_torchrun(self) -> None:
        default = self._command()
        self.assertIn("--nproc_per_node=2", default)
        self.assertEqual(default[default.index("--global-batch-size") + 1], "256")
        self.assertEqual(default[default.index("--max-steps") + 1], "40000")
        self.assertEqual(default[default.index("--dataloader-num-workers") + 1], "8")
        self.assertNotIn("torch.distributed.run", self._command(extra_args=["--num-gpus", "1"]))
        multi = self._command(extra_args=["--num-gpus", "4"])
        self.assertIn("torch.distributed.run", multi)
        self.assertIn("--nproc_per_node=4", multi)

    def test_a_missing_dataset_dir_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "--dataset"):
            TrainingConfig.build_command(
                dataset_root=None, output_dir=Path("/tmp/o"), job_name="j",
                recipe_args=[], extra_args=[],
            )

    def test_experiment_name_carries_the_job_name(self) -> None:
        command = self._command(job_name="task__gr00t__20260909-120000")
        start = command.index("--experiment-name")
        self.assertEqual(command[start + 1], "task__gr00t__20260909-120000")

    def _command(self, *, extra_args: list[str] | None = None, job_name: str = "j") -> list[str]:
        return TrainingConfig.build_command(
            dataset_root=Path("/tmp/ds"),
            output_dir=Path("/tmp/out"),
            job_name=job_name,
            recipe_args=training_config_cli_args("gr00t"),
            extra_args=extra_args or [],
        )


class OfflineTrainingTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.entry = self.root / "gr00t/experiment/launch_finetune.py"
        self.entry.parent.mkdir(parents=True)
        self.entry.write_text(
            "import json, os, sys\n"
            "from transformers.tokenization_utils_base import PreTrainedTokenizerBase as Base\n"
            "name = os.environ['GR00T_BACKBONE_MODEL_NAME']\n"
            "assert Base._patch_mistral_regex('loaded', name, _is_local=False) == 'loaded'\n"
            "print(json.dumps([name, __name__, os.getcwd(), sys.path[0], sys.argv]))\n"
        )
        (self.root / "huggingface_hub.py").write_text(
            "from types import SimpleNamespace\n"
            "constants = SimpleNamespace(HF_HUB_OFFLINE=True, HF_HUB_CACHE='/empty/hub')\n"
        )
        package = self.root / "transformers"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "tokenization_utils_base.py").write_text(
            "class PreTrainedTokenizerBase:\n"
            "    @classmethod\n"
            "    def _patch_mistral_regex(cls, tokenizer, name, **kwargs):\n"
            "        raise RuntimeError('offline Hub probe for ' + name)\n"
        )

    def test_cache_miss_reports_the_cache_and_propagates_the_loader_error(self) -> None:
        self.entry.write_text("raise OSError('missing tokenizer files')\n")
        with patch.dict(os.environ, GR00T_ROOT=str(self.root), GR00T_PYTHON=sys.executable):
            command = TrainingConfig.build_command(
                dataset_root=self.root, output_dir=self.root, job_name="offline",
                recipe_args=[], extra_args=["--num-gpus", "1"],
            )
        result = subprocess.run(command, env={"PYTHONPATH": str(self.root), "HF_HUB_OFFLINE": "1"},
                                cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("OSError: missing tokenizer files", result.stderr)
        self.assertIn("/empty/hub", result.stderr)

    def test_each_rank_can_load_before_any_modality_import(self) -> None:
        for gpus, name in ((1, "nvidia/Cosmos-Reason2-2B"), (2, "Qwen/Qwen3-VL-2B-Instruct")):
            args = ["--num-gpus", str(gpus), "--modality-config-path", "custom.py"]
            with patch.dict(os.environ, GR00T_ROOT=str(self.root), GR00T_PYTHON=sys.executable):
                command = TrainingConfig.build_command(
                    dataset_root=self.root, output_dir=self.root, job_name="offline",
                    recipe_args=[], extra_args=args,
                )
                cwd = TrainingConfig.run_cwd(self.root)
            if gpus > 1:
                command = [command[0], *command[command.index("--nproc_per_node=2") + 1:]]
            for rank in range(gpus):
                with self.subTest(gpus=gpus, rank=rank):
                    env = TrainingConfig.run_env(dict(
                        PYTHONPATH=str(self.root), HF_HUB_OFFLINE="1", LOCAL_RANK=str(rank),
                        GR00T_BACKBONE_MODEL_NAME=name,
                    ))
                    result = subprocess.run(command, env=env, cwd=cwd, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    expected = [str(self.entry), "--dataset-path", str(self.root), "--output-dir",
                                str(self.root), "--experiment-name", "offline", *args]
                    self.assertEqual(json.loads(result.stdout),
                                     [name, "__main__", str(self.root), str(self.entry.parent), expected])


class RunEnvTest(unittest.TestCase):
    def test_the_three_env_knobs_are_transmitted(self) -> None:
        env = TrainingConfig.run_env({})
        self.assertEqual(env["G1_SONIC_ACTION_HORIZON"], "40")
        self.assertEqual(env["GR00T_BACKBONE_MODEL_NAME"], "nvidia/Cosmos-Reason2-2B")

    def test_state_noise_is_enabled_by_default(self) -> None:
        self.assertEqual(TrainingConfig().state_noise, 0.05)
        self.assertEqual(TrainingConfig.run_env({})["GR00T_STATE_NOISE"], "0.05")

    def test_an_exported_value_wins_over_the_recipe_default(self) -> None:
        """This is the whole override story: GR00T exposes no flag for these."""
        env = TrainingConfig.run_env(
            {"GR00T_STATE_NOISE": "0.05", "G1_SONIC_ACTION_HORIZON": "16"}
        )
        self.assertEqual(env["GR00T_STATE_NOISE"], "0.05")
        self.assertEqual(env["G1_SONIC_ACTION_HORIZON"], "16")


class ValidateTest(unittest.TestCase):
    def test_global_batch_size_must_divide_by_num_gpus(self) -> None:
        # experiment.py floors per_device = global // num_gpus, so an indivisible pair
        # silently trains a smaller batch than the recipe claims.
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            TrainingConfig(batch_size=30, num_gpus=4).validate()

    def test_action_horizon_is_capped_at_the_heads_hard_max(self) -> None:
        TrainingConfig(action_horizon=40).validate()
        with self.assertRaisesRegex(ValueError, "hard ceiling"):
            TrainingConfig(action_horizon=48).validate()

    def test_negative_state_noise_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "state_noise"):
            TrainingConfig(state_noise=-0.1).validate()


class CheckDatasetTest(unittest.TestCase):
    def test_a_good_v21_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gr00t.check_dataset(write_dataset(Path(tmp)))

    def test_wrist_view_cannot_alias_the_right_eye(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp))
            path = root / "meta/modality.json"
            modality = json.loads(path.read_text())
            modality["video"]["wrist_right"]["original_key"] = "observation.images.right"
            path.write_text(json.dumps(modality))
            info_path = root / "meta/info.json"
            info = json.loads(info_path.read_text())
            info["features"]["observation.images.right"] = {"dtype": "video"}
            info_path.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "wrist_right"):
                gr00t.check_dataset(root)

    def test_a_v30_tree_is_refused_by_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp), info={"codebase_version": "v3.0"})
            with self.assertRaisesRegex(ValueError, "v2.1"):
                gr00t.check_dataset(root)

    def test_v30_chunk_file_paths_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(
                Path(tmp),
                info={"data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"},
            )
            with self.assertRaisesRegex(ValueError, "per-episode"):
                gr00t.check_dataset(root)

    def test_a_missing_modality_json_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp), modality=None)
            with self.assertRaisesRegex(ValueError, "modality.json"):
                gr00t.check_dataset(root)

    def test_a_missing_jsonl_meta_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp))
            (root / "meta" / "episodes.jsonl").unlink()
            with self.assertRaisesRegex(ValueError, "episodes.jsonl"):
                gr00t.check_dataset(root)

    def test_wrong_modality_ranges_are_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(
                Path(tmp),
                modality={
                    "state": {"proprio": {"start": 0, "end": 48}},
                    # Hands swapped: the exact mistake that would silently mirror the robot.
                    "action": {
                        "sonic_latent": {"start": 0, "end": 64},
                        "left_hand": {"start": 71, "end": 78},
                        "right_hand": {"start": 64, "end": 71},
                        "neck": {"start": 78, "end": 80},
                    },
                    "video": {view: {"original_key": f"observation.images.{view}"} for view in VIEWS},
                    "annotation": {"human.task_description": {"original_key": "task_index"}},
                },
            )
            with self.assertRaisesRegex(ValueError, "left_hand"):
                gr00t.check_dataset(root)

    def test_incomplete_stats_are_caught_before_training_rescans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(
                Path(tmp),
                stats={
                    "observation.state": {n: [0.0] * 48 for n in ("mean", "std", "min", "max")},
                    "action": {n: [0.0] * 80 for n in ("mean", "std", "min", "max")},
                },
            )
            with self.assertRaisesRegex(ValueError, "q01"):
                gr00t.check_dataset(root)


    def test_a_float_feature_with_no_stats_at_all_is_caught(self) -> None:
        """generate_stats() collects EVERY float feature, `timestamp` included, and one
        missing entry regenerates the whole file by scanning every parquet on rank 0. The
        obvious two columns are not the whole rule."""
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(
                Path(tmp),
                info={
                    "features": {
                        **VIDEO_FEATURES,
                        "observation.state": {"dtype": "float32", "shape": [48]},
                        "action": {"dtype": "float32", "shape": [80]},
                        "timestamp": {"dtype": "float32", "shape": [1]},
                    }
                },
            )
            with self.assertRaisesRegex(ValueError, "timestamp"):
                gr00t.check_dataset(root)

    def test_int_features_need_no_stats(self) -> None:
        """Only float features are collected, so demanding stats for task_index would
        reject trees GR00T reads perfectly well."""
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(
                Path(tmp),
                info={
                    "features": {
                        **VIDEO_FEATURES,
                        "observation.state": {"dtype": "float32", "shape": [48]},
                        "action": {"dtype": "float32", "shape": [80]},
                        "task_index": {"dtype": "int64", "shape": [1]},
                    }
                },
            )
            gr00t.check_dataset(root)


class LayoutConstantsTest(unittest.TestCase):
    def test_the_modality_ranges_tile_the_action_and_state_vectors(self) -> None:
        ranges = list(gr00t.MODALITY_ACTION_RANGES.values())
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], gr00t.ACTION_DIM)
        for (_, end), (start, _) in zip(ranges[:-1], ranges[1:], strict=True):
            self.assertEqual(end, start, "action groups must be contiguous with no gaps")
        self.assertEqual(list(gr00t.MODALITY_STATE_RANGES.values()), [(0, gr00t.STATE_DIM)])

    def test_the_modality_module_declares_the_same_action_order(self) -> None:
        """``gr00t_modality.py`` cannot import the recipe -- launch_finetune.py loads it as
        a TOP-LEVEL module by stem, with no package context -- so the two declare the order
        separately. This test is the coupling: a reordering in one and not the other would
        permute the action space silently.
        """
        source = (
            Path(__file__).resolve().parents[1]
            / "src" / "behavior_humanoid_policy" / "policy" / "gr00t" / "modality" / "gr00t_modality.py"
        ).read_text(encoding="utf-8")
        declared: tuple[str, ...] | None = None
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and node.targets[0].id == "ACTION_KEYS":  # type: ignore[attr-defined]
                declared = tuple(ast.literal_eval(node.value))
        self.assertIsNotNone(declared, "gr00t_modality.py no longer defines ACTION_KEYS")
        self.assertEqual(declared, tuple(gr00t.MODALITY_ACTION_RANGES))


class RegistryTest(unittest.TestCase):
    def test_gr00t_is_registered_and_declares_its_own_trainer(self) -> None:
        self.assertIn("gr00t", TRAINING_CONFIGS)
        self.assertEqual(TrainingConfig.TRAINER, "gr00t")


if __name__ == "__main__":
    unittest.main()
