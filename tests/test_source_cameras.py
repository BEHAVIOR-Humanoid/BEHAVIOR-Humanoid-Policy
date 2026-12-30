"""The source frames' size per camera, from the data to the rollout (source_cameras)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.data import cameras as source_cameras  # noqa: E402


class SourceCamerasTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path: Path, record: dict) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
        return path

    def test_only_well_formed_records_count(self):
        self.assertEqual(source_cameras.valid({"k": [640, 480]}), {"k": [640, 480]})
        for bad in (None, {}, {"k": [640]}, {"k": [640, 0]}, {"k": ["640", 480]}, {"k": [True, 480]}, [1, 2]):
            with self.subTest(bad=bad):
                self.assertIsNone(source_cameras.valid(bad))

    def test_the_run_json_beside_pulled_checkpoints(self):
        run = self.root / "run"
        checkpoint = run / "checkpoints" / "88k"
        checkpoint.mkdir(parents=True)
        self.assertEqual(source_cameras.of_run(checkpoint), (None, None))
        path = self.write(run / "run.json", {"dataset": {"source_cameras": {"observation.images.left": [640, 480]}}})
        self.assertEqual(source_cameras.of_run(checkpoint), ({"observation.images.left": [640, 480]}, path))

    def test_invalid_local_run_does_not_inherit_parent_sizes(self):
        self.write(self.root / "run.json", {"dataset": {"source_cameras": {"left": [640, 480]}}})
        checkpoint = self.root / "checkpoint"
        path = self.write(checkpoint / "run.json", {"dataset": {"source_cameras": {"left": [0, 480]}}})
        self.assertEqual(source_cameras.of_run(checkpoint), (None, path))
        path.write_text("{")
        self.assertEqual(source_cameras.of_run(checkpoint), (None, path))


if __name__ == "__main__":
    unittest.main()
