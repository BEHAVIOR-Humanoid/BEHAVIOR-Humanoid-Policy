"""Filesystem boundaries for the v2.0 and v2.1 converters."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.data.derived_output import staged_outputs  # noqa: E402


class DerivedOutputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "input" / "v3"
        self.source.mkdir(parents=True)
        (self.source / "keep").write_text("source")
        self.targets = {"train": self.root / "task", "val": self.root / "task_val"}

    def stage(self, **outputs):
        return staged_outputs(self.source, outputs, version="v2.0", overwrite=True)

    def test_overlap_is_rejected_before_staging(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        for path in (self.source, self.source.parent, self.source / "new" / "task",
                     alias, alias / "nested"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                with self.stage(train=path):
                    self.fail("overlap reached conversion")
        self.targets["val"].symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(ValueError), self.stage(**self.targets):
            self.fail("validation output would overlap the source")
        self.assertEqual((self.source / "keep").read_text(), "source")
        self.assertFalse((self.source / "new").exists())

    def test_overwrite_preserves_unrelated_directory(self):
        target = self.targets["val"]
        target.mkdir()
        (target / "keep").write_text("other")
        with self.assertRaises(ValueError), self.stage(**self.targets):
            self.fail("an unrelated directory would be replaced")
        self.assertEqual((target / "keep").read_text(), "other")

    def test_validation_output_cannot_replace_a_separate_training_dataset(self):
        target = self.targets["val"]
        (target / "meta").mkdir(parents=True)
        (target / "meta/info.json").write_text(json.dumps({"codebase_version": "v2.0"}))
        (target / "conversion_manifest.json").write_text(json.dumps({
            "source_format": "lerobot_v3.0", "split": "train",
        }))
        with self.assertRaises(ValueError), self.stage(**self.targets):
            self.fail("a training dataset would be replaced by validation data")

    def test_incomplete_publication_restores_both_outputs(self):
        for split, target in self.targets.items():
            (target / "meta").mkdir(parents=True)
            (target / "meta/info.json").write_text(json.dumps({"codebase_version": "v2.0"}))
            (target / "conversion_manifest.json").write_text(json.dumps({
                "source_format": "lerobot_v3.0", "split": split,
            }))
            (target / "old").write_text(split)
        with self.assertRaises(FileNotFoundError):
            with self.stage(**self.targets) as staged:
                staged["val"].mkdir()
                (staged["val"] / "new").touch()
                # The train directory is missing when the pair is published.
        for split, target in self.targets.items():
            self.assertEqual((target / "old").read_text(), split)
            self.assertFalse((target / "new").exists())
