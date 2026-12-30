"""Regressions found reviewing the wrist-camera change (2df40d9)."""
from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from behavior_humanoid_policy.data.lerobot_v3 import derived_mismatch  # noqa: E402


class Gr00tModalityNamesTest(unittest.TestCase):
    def test_every_module_level_name_used_is_defined(self) -> None:
        # register() runs at import, so an undefined constant kills every GR00T job.
        tree = ast.parse((ROOT / "src/behavior_humanoid_policy/policy/gr00t/modality/gr00t_modality.py").read_text())
        assigned = {t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets
                    if isinstance(t, ast.Name)}
        self.assertIn("LANGUAGE_KEY", assigned)


class DerivedMismatchTest(unittest.TestCase):
    def _pair(self, tmp: str, source: dict, derived: dict) -> tuple[Path, Path]:
        src, dst = Path(tmp) / "v3", Path(tmp) / "gr00t"
        src.mkdir(); dst.mkdir()
        (src / "conversion_manifest.json").write_text(json.dumps({"language_version": 4, **source}))
        (dst / "conversion_manifest.json").write_text(json.dumps({
            "input": str(src), "language_version": 4, **derived}))
        old = time.time() - 60
        os.utime(src / "conversion_manifest.json", (old, old))
        return src, dst

    def test_current_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(derived_mismatch(*self._pair(tmp, {"wrist": True}, {"wrist": True})))

    def test_omitted_legacy_settings_match_explicit_defaults(self) -> None:
        defaults = {
            "wrist": False, "ego_from_replay": False, "no_neck": False, "action_shift": 0,
            "embodiment": "behavior_humanoid", "camera_layout": "rgb",
        }
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(derived_mismatch(*self._pair(tmp, {}, defaults)))

    def test_wrist_reconversion_is_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reason = derived_mismatch(*self._pair(tmp, {"wrist": True}, {"wrist": False}))
            self.assertIn("wrist", reason)

    def test_legacy_raw_tree_is_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = self._pair(tmp, {}, {})
            (dst / "conversion_manifest.json").write_text(json.dumps({"input": "/raw/task"}))
            self.assertIn("derived from /raw/task", derived_mismatch(src, dst))


if __name__ == "__main__":
    unittest.main()
