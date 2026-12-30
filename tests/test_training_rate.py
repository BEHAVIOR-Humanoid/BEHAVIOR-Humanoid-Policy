"""A shipped checkpoint must keep the converted dataset's rate."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from language_fixture import write_task_table
from behavior_humanoid_policy.checkpoint import selection as checkpoint_select
from behavior_humanoid_policy.policy.dreamzero import train_adapter as dreamzero
from behavior_humanoid_policy.policy.gr00t import train_adapter as gr00t
from behavior_humanoid_policy.policy.dreamzero import eval_adapter as dreamzero_eval
from behavior_humanoid_policy.policy.gr00t import eval_adapter as gr00t_eval
from behavior_humanoid_policy.policy.psi0 import eval_adapter as psi0_eval
from behavior_humanoid_policy.policy.xr1 import eval_adapter as xr1_eval
from behavior_humanoid_policy.training.rate import install_lerobot_dataset, record_fps


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")


class TrainingRateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.dataset = self.root / "converted"
        self.info = self.dataset / "meta/info.json"
        write(self.info, {"codebase_version": "v2.1", "fps": 25})
        write_task_table(self.dataset, "load_paper_to_printer", frame_skip=2)

    def export(self, policy, checkpoint):
        out = self.root / "export" / policy
        for source, name in checkpoint_select.inference_files(policy, checkpoint):
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out / name)
        return out

    def test_export_preserves_rate_after_dataset_moves(self):
        for name, adapter in (("gr00t", gr00t_eval), ("psi0", psi0_eval)):
            run = self.root / name / "train"
            record_fps(self.dataset, run, name)
            if name == "gr00t":
                checkpoint = run / "experiment/checkpoint-100"
                for filename in ("config.json", "model.safetensors", *gr00t.PROCESSOR_FILES):
                    write(checkpoint / filename, {})
            else:
                model = run / "finetune/experiment"
                checkpoint = model / "checkpoints/ckpt_100"
                write(checkpoint / "model.safetensors", {})
                write(model / "argv.txt", {})
                write(model / "run_config.json", {"data": {"transform": {"model": {
                    "resize": {"size": [224, 224]}, "center_crop": {"size": [224, 224]}}}}})
            export = self.export(name, checkpoint)
            self.info.rename(self.info.with_suffix(".old"))
            with patch.dict(os.environ, POLICY_HZ="50"):
                self.assertEqual(adapter.runtime_factory(export).hz, 25)
            write(self.info, {"codebase_version": "v2.1", "fps": 50})
            self.assertEqual(adapter.runtime_factory(checkpoint).hz, 25)
            with self.assertRaises(ValueError):
                record_fps(self.dataset, run, name)
            write(self.info, {"codebase_version": "v2.1", "fps": 25})

    def test_resume_checks_fps_without_language_or_source_data(self):
        for name, layout in (("gr00t", "job/checkpoint-10"), ("psi0", "finetune/job/checkpoints/ckpt_10")):
            run = self.root / name / "train"
            checkpoint = run / layout
            checkpoint.mkdir(parents=True)
            record_fps(self.dataset, run, name)
            write(checkpoint / "training_stage_language.json", {"version": 3, "dataset_fps": 50})
            target = self.root / name / "resume"
            record_fps(self.dataset, target, name, resume=checkpoint)
            self.assertEqual(json.loads((target / "dataset_fps.json").read_text()), {"fps": 25})
            write(self.info, {"codebase_version": "v2.1", "fps": 50})
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                record_fps(self.dataset, self.root / "wrong", name, resume=checkpoint)
            self.assertFalse((self.root / "wrong").exists())
            write(self.info, {"codebase_version": "v2.1", "fps": 25})

    def test_moved_checkpoint_ignores_the_old_language_file(self):
        for policy, adapter in (("gr00t", gr00t_eval), ("psi0", psi0_eval)):
            with self.subTest(policy=policy):
                model = self.root / policy
                write(model / "training_stage_language.json", {"version": 4, "policy": policy, "dataset_fps": 25})
                with self.assertRaisesRegex(ValueError, "Cannot determine training fps"):
                    adapter._infer_checkpoint_hz(model)
                write(model / "dataset_fps.json", {"fps": 25})
                self.assertEqual(adapter._infer_checkpoint_hz(model), 25)

    def test_invalid_rate_cannot_be_supplied_by_an_old_language_file(self):
        write(self.root / "training_stage_language.json", {"dataset_fps": 25})
        for rate in (None, True, 0, -1, "25", 1.5):
            write(self.root / "dataset_fps.json", {"fps": rate})
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                psi0_eval._infer_checkpoint_hz(self.root)

    def test_missing_rate_never_defaults_to_fifty(self):
        write(self.info, {"codebase_version": "v2.1"})
        for policy in ("gr00t", "psi0"):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                record_fps(self.dataset, self.root / policy, policy)
        with self.assertRaises(ValueError):
            dreamzero.TrainingConfig.build_command(dataset_root=self.dataset, output_dir=self.root,
                                                   job_name="run", recipe_args=[], extra_args=[])
        write(self.root / "run_config.json", {})
        write(self.root / "experiment_cfg/conf.yaml", {})
        write(self.root / "experiment_cfg/metadata.json", {})
        for adapter in (gr00t_eval, psi0_eval, dreamzero_eval, xr1_eval):
            with self.subTest(adapter=adapter.__name__), self.assertRaises(ValueError):
                adapter._infer_checkpoint_hz(self.root)

    def test_older_native_records_and_mixed_psi0_splits(self):
        write(self.root / "experiment_cfg/conf.yaml", {
            "data": {"datasets": [{"dataset_paths": [str(self.dataset)]}]}})
        self.assertEqual(gr00t_eval._infer_checkpoint_hz(self.root), 25)
        write(self.root / "run_config.json", {
            "data": {"root_dir": str(self.root), "train_repo_ids": ["converted", "converted_val"]}})
        val = self.root / "converted_val/meta/info.json"
        write(val, {"fps": 25})
        self.assertEqual(psi0_eval._infer_checkpoint_hz(self.root), 25)
        write(val, {"fps": 50})
        with self.assertRaises(ValueError):
            psi0_eval._infer_checkpoint_hz(self.root)
        val_root = val.parent.parent
        manifest = self.dataset / "conversion_manifest.json"
        source = json.loads(manifest.read_text())
        pair = dict(input="/v3", val_output=str(val_root), split_id="run1", val_fraction=0.1)
        write(manifest, dict(source, **pair, output=str(self.dataset), split="train"))
        write(val_root / "conversion_manifest.json", dict(pair, output=str(val_root), split="val"))
        with patch.dict(os.environ, PSI0_HOLDOUT_VAL="1"):
            record_fps(self.dataset, self.root / "train_only", "psi0")
        with patch.dict(os.environ, PSI0_HOLDOUT_VAL="0"), self.assertRaises(ValueError):
            record_fps(self.dataset, self.root / "mixed", "psi0")

    def test_dreamzero_training_and_native_checkpoint_agree(self):
        def command(*extra):
            return dreamzero.TrainingConfig.build_command(
                dataset_root=self.dataset, output_dir=self.root / "run",
                job_name="run", recipe_args=[], extra_args=list(extra))

        tag = dreamzero.EMBODIMENT_TAG
        self.assertIn(f"fps.{tag}=25", command())
        with self.assertRaises(ValueError):
            command(f"fps.{tag}=50")
        write(self.info, {"codebase_version": "v2.1", "fps": 50})
        self.assertFalse(any(token.startswith("fps.") for token in command()))
        write(self.info, {"codebase_version": "v2.1", "fps": 50, "features": {
            gr00t.VIDEO_KEY: {"info": {"video.fps": 25}}}})
        with self.assertRaises(ValueError):
            command()
        path = self.root / "experiment_cfg/metadata.json"
        write(path, {tag: {"modalities": {"video": {"left": {"fps": 25.0}}}}})
        self.assertEqual(dreamzero_eval._infer_checkpoint_hz(self.root), 25)
        write(path, {tag: {"modalities": {"video": {"left": {}}}}})
        with self.assertRaises(ValueError):
            dreamzero_eval._infer_checkpoint_hz(self.root)

    def test_xr1_requires_the_trained_50_hz_format(self):
        write(self.root / "run_config.json", {"fps": 50})
        self.assertEqual(xr1_eval._infer_checkpoint_hz(self.root), 50)
        for data in ({}, {"fps": 25}, {"fps": "50"}):
            write(self.root / "run_config.json", data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                xr1_eval._infer_checkpoint_hz(self.root)

    def test_legacy_job_records_require_the_matching_policy(self):
        write(self.root / "status.json", {"policy_type": "gr00t", "dataset_dir": str(self.dataset)})
        self.assertEqual(gr00t_eval._infer_checkpoint_hz(self.root / "run"), 25)
        with self.assertRaises(ValueError):
            psi0_eval._infer_checkpoint_hz(self.root / "run")

    def test_lerobot_saves_loaded_dataset_rate_with_weights(self):
        def save(checkpoint_dir):
            for name in checkpoint_select.LEROBOT_REQUIRED:
                write(checkpoint_dir / "pretrained_model" / name, {})

        trainer = SimpleNamespace(make_dataset=lambda cfg: SimpleNamespace(meta=cfg.meta),
                                  save_checkpoint=save)
        install_lerobot_dataset(trainer)
        cfg = SimpleNamespace(input_features={}, image_features={})
        for policy, root, fps in (("act", self.dataset, 25), ("diffusion", None, 50), ("pi05", None, 25)):
            trainer.make_dataset(SimpleNamespace(root=root, policy=cfg, meta=SimpleNamespace(fps=fps)))
            checkpoint = self.root / policy / "checkpoints/100"
            trainer.save_checkpoint(checkpoint_dir=checkpoint)
            model = self.export(policy, checkpoint) / "pretrained_model"
            self.assertEqual(json.loads((model / "dataset_fps.json").read_text()), {"fps": fps})
        with self.assertRaises(ValueError):
            trainer.make_dataset(SimpleNamespace(policy=cfg, meta=SimpleNamespace(fps=True)))

    def test_legacy_camera_selection_is_rejected_before_loading_training_data(self):
        trainer = SimpleNamespace(make_dataset=lambda cfg: self.fail("dataset loaded"), save_checkpoint=None)
        install_lerobot_dataset(trainer)
        for views in (("left",), ("left", "right"), ("left", "wrist_right", "wrist_left")):
            keys = {f"observation.images.{v}": {} for v in views}
            cfg = SimpleNamespace(input_features=keys, image_features=keys)
            with self.subTest(views=views), self.assertRaisesRegex(ValueError, "checkpoint cameras"):
                trainer.make_dataset(SimpleNamespace(policy=cfg))


if __name__ == "__main__":
    unittest.main()
