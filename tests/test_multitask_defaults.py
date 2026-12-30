from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from behavior_humanoid_policy.policy import act, diffusion, gr00t, pi05, psi0, xr1  # noqa: E402
from behavior_humanoid_policy.train import (  # noqa: E402
    build_train_command, resolve_checkpoint_interval, resolve_epochs)
from behavior_humanoid_policy.policy._shared import round_up_to_thousands  # noqa: E402

FRAMES = 5_056_187
OFFICE_FRAMES = 7_300_000  # the largest scene


def write_dataset(root: Path, activities: tuple[str, ...], frames: int = FRAMES) -> Path:
    (root / "meta").mkdir(parents=True)
    features = {f"observation.images.{key}": {"dtype": "video"} for key in ("left", "wrist_left", "wrist_right")}
    (root / "meta" / "info.json").write_text(json.dumps({"total_frames": frames, "features": features}))
    (root / "conversion_manifest.json").write_text(
        json.dumps({"episodes": [{"activity": a} for a in activities]}))
    return root


class RecipeTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("PSI0_NPROC_PER_NODE", None)
        self.multi = write_dataset(Path(tmp.name) / "multi", ("mop_supermarket_floor", "heat_meal_box"))
        self.single = write_dataset(Path(tmp.name) / "single", ("mop_supermarket_floor",) * 2)

    def plan(self, module, root: Path) -> tuple[object, int, int]:
        config = module.TrainingConfig.for_dataset(root)
        args = resolve_epochs(config, [], root)
        args = resolve_checkpoint_interval(config, args, module.TrainingConfig.fixed_save_freq(root))
        steps_flag, save_flag = (module.TrainingConfig.flag_for(name) for name in ("steps", "save_freq"))
        return config, int(args[args.index(steps_flag) + 1]), int(args[args.index(save_flag) + 1])

    def test_multitask_shares_the_wrist_config_and_differs_only_in_length_and_saves(self) -> None:
        # One H200 config per policy for wrist single-task and every multi-task run.
        for module in (act, diffusion, pi05, gr00t, xr1, psi0):
            with self.subTest(policy=module.__name__):
                wrist = module.TrainingConfig.for_dataset(self.single)
                multi = module.TrainingConfig.for_dataset(self.multi)
                differing = {f.name for f in fields(multi) if getattr(multi, f.name) != getattr(wrist, f.name)}
                self.assertLessEqual(differing, {"epochs", "save_freq", "save_total_limit"})
                self.assertEqual((multi.num_gpus, multi.effective_batch()), (wrist.num_gpus, wrist.effective_batch()))
                self.assertEqual(wrist.epochs, module.TrainingConfig().epochs, "single-task keeps the plain epochs")

    def test_multitask_trains_the_shared_config_and_saves_every_fixed_step_count(self) -> None:
        for module, gpus, effective, epochs, save in ((act, 4, 992 * 4, 60, 13_000),
                                                      (diffusion, 4, 800 * 4, 100, 16_000),
                                                      (pi05, 8, 80 * 8, 4, 5_000),
                                                      (gr00t, 4, 1536, 15, 10_000),
                                                      (xr1, 4, 64 * 4 * 1, 6, 12_000),
                                                      (psi0, 4, 400 * 4 * 2, 20, None)):
            with self.subTest(policy=module.__name__):
                config, steps, save_freq = self.plan(module, self.multi)
                self.assertEqual((config.num_gpus, config.effective_batch(), config.epochs), (gpus, effective, epochs))
                self.assertEqual(steps, round_up_to_thousands(math.ceil(epochs * FRAMES / effective)))
                self.assertEqual(module.TrainingConfig.fixed_save_freq(self.multi), save)
                self.assertEqual(save_freq, save or round_up_to_thousands(math.ceil(steps / 5)))

    def test_checkpoints_are_whole_k_steps_and_all_kept(self) -> None:
        # About ten saves on this
        # 5M-frame scene and at most 15 on the largest (Office), every one a whole thousand
        # steps, and none deleted. ACT (60 epochs) saves 6 and 9, GR00T (15) 5 and 8, pi0.5 (4) 7
        # and 10.
        office = write_dataset(Path(self.multi).parent / "office", ("a", "b"), frames=OFFICE_FRAMES)
        for module, count, office_count in ((act, 6, 9), (diffusion, 10, 15), (pi05, 7, 10), (gr00t, 5, 8),
                                            (xr1, 10, 15)):
            with self.subTest(policy=module.__name__):
                for root, expected in ((self.multi, count), (office, office_count)):
                    _, steps, save_freq = self.plan(module, root)
                    saves = steps // save_freq + (steps % save_freq != 0)
                    self.assertEqual(saves, expected)
                    self.assertLessEqual(saves, 15)
                    self.assertEqual((steps % 1000, save_freq % 1000), (0, 0))
                    limit = getattr(module.TrainingConfig.for_dataset(root), "save_total_limit", None)
                    self.assertTrue(limit is None or limit >= saves, "a trainer with a retention limit keeps them all")

    def test_single_task_trains_the_h200_config_and_five_checkpoints(self) -> None:
        expected = {
            act: dict(num_gpus=4, batch_size=992,
                      optimizer_lr=1.97e-5, optimizer_lr_backbone=1.97e-5),
            diffusion: dict(num_gpus=4, batch_size=800, optimizer_lr=2.04e-4),
            pi05: dict(num_gpus=8, batch_size=80, optimizer_lr=3.91e-5, scheduler_decay_lr=3.91e-6),
            gr00t: dict(num_gpus=4, batch_size=1536, learning_rate=1.22e-4),
            xr1: dict(num_gpus=4, batch_size=64, gradient_accumulation_steps=1,
                      learning_rate=2.8e-5, min_learning_rate=7e-6),
            psi0: dict(num_gpus=4, batch_size=400,
                       gradient_accumulation_steps=2, learning_rate=1.18e-4),
        }
        for module, overrides in expected.items():
            with self.subTest(policy=module.__name__):
                config, steps, save_freq = self.plan(module, self.single)
                self.assertEqual(config, module.TrainingConfig.defaults_for(multitask=False))
                self.assertEqual(config, module.TrainingConfig(**overrides))
                self.assertIsNone(module.TrainingConfig.fixed_save_freq(self.single))
                self.assertEqual(save_freq, round_up_to_thousands(math.ceil(steps / 5)))

    def test_every_single_task_and_multitask_run_shares_the_learning_rate(self) -> None:
        for module, field, plain, shared in ((act, "optimizer_lr", 1e-5, 1.97e-5),
                                             (act, "optimizer_lr_backbone", 1e-5, 1.97e-5),
                                             (diffusion, "optimizer_lr", 1e-4, 2.04e-4),
                                             (pi05, "optimizer_lr", 2.5e-5, 3.91e-5),
                                             (pi05, "scheduler_decay_lr", 2.5e-6, 3.91e-6),
                                             (xr1, "learning_rate", 2e-5, 2.8e-5),
                                             (xr1, "min_learning_rate", None, 7e-6),
                                             (gr00t, "learning_rate", 1e-5, 1.22e-4),
                                             (psi0, "learning_rate", None, 1.18e-4)):
            with self.subTest(policy=module.__name__, field=field):
                if plain is not None:
                    self.assertEqual(getattr(module.TrainingConfig(), field), plain)
                self.assertEqual(getattr(module.TrainingConfig.for_dataset(self.single), field), shared)
                self.assertEqual(getattr(module.TrainingConfig.for_dataset(self.multi), field), shared)

    def test_explicit_save_freq_still_wins(self) -> None:
        config = act.TrainingConfig.for_dataset(self.multi)
        args = resolve_checkpoint_interval(config, ["--save_freq", "123"], act.TrainingConfig.fixed_save_freq(self.multi))
        self.assertEqual(args, ["--save_freq", "123"])


class VlaResumeTest(unittest.TestCase):
    def test_resume_from_is_accepted_by_gr00t_and_psi0_only(self) -> None:
        for module in (gr00t, psi0):
            module.TrainingConfig(resume_from="/runs/r/train/x/checkpoint-10").validate()
        with self.assertRaisesRegex(ValueError, "not supported by the xr1 trainer"):
            xr1.TrainingConfig(resume_from="/runs/r/train/checkpoint-10").validate()

    def test_psi0_resume_passes_its_trainer_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = write_dataset(Path(tmp) / "data", ("a", "b"))
            ckpt = "/runs/old/train/finetune/run/checkpoints/ckpt_8000"
            command = build_train_command(root, policy="psi0", device="cuda", output_dir=Path(tmp) / "out",
                                          extra_args=["--resume_from", ckpt], job_name="new")
        self.assertNotIn("--resume_from", command)
        self.assertEqual(command[command.index("--train.resume_from_checkpoint") + 1], ckpt)

    def gr00t_checkpoint(self, root: Path, shards: int) -> Path:
        ckpt = root / "old" / "run" / "checkpoint-70000"
        (ckpt / "global_step70000").mkdir(parents=True)
        for rank in range(shards):
            (ckpt / "global_step70000" / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_text("x")
        (ckpt / "trainer_state.json").write_text("{}")
        (ckpt / "latest").write_text("global_step70000")
        return ckpt

    def test_gr00t_resume_links_the_checkpoint_where_its_trainer_looks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self.gr00t_checkpoint(Path(tmp), 4)
            out = Path(tmp) / "new" / "train"
            gr00t.TrainingConfig.prepare_resume(ckpt, out, "new_run", ["torchrun", "--num-gpus", "4"])
            staged = out / "new_run" / "checkpoint-70000"
            self.assertEqual((staged / "latest").stat().st_ino, (ckpt / "latest").stat().st_ino)
            self.assertEqual(len(list((staged / "global_step70000").iterdir())), 4)
            gr00t.TrainingConfig.prepare_resume(ckpt, out, "new_run", ["--num-gpus", "4"])  # requeue: no-op

    def test_gr00t_resume_refuses_another_gpu_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self.gr00t_checkpoint(Path(tmp), 2)
            with self.assertRaisesRegex(ValueError, "saved by 2 GPUs"):
                gr00t.TrainingConfig.prepare_resume(ckpt, Path(tmp) / "out", "run", ["--num-gpus", "4"])
