"""Collapsed quantiles in exact stats: a dim nonzero in < 1% of rows has q01 == q99."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.data import lerobot_stats as ls


def write_dataset(root: Path, action: np.ndarray, state: np.ndarray) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    table = pa.table({"action": [row.tolist() for row in action.astype(np.float32)],
                      "observation.state": [row.tolist() for row in state.astype(np.float32)]})
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    features = {"action": {"dtype": "float32", "shape": [action.shape[1]]},
                "observation.state": {"dtype": "float32", "shape": [state.shape[1]]}}
    (root / "meta" / "info.json").write_text(json.dumps({"features": features, "total_frames": len(action)}))
    placeholder = {"min": [0.0] * action.shape[1], "max": [0.0] * action.shape[1], "q01": [0.0] * action.shape[1],
                   "q10": [0.0] * action.shape[1], "q90": [0.0] * action.shape[1], "q99": [0.0] * action.shape[1]}
    state_placeholder = {k: [0.0] * state.shape[1] for k in placeholder}
    (root / "meta" / "stats.json").write_text(json.dumps({"action": placeholder,
                                                           "observation.state": state_placeholder}))


class CollapsedQuantilesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.action = np.zeros((1000, 3))
        self.action[:, 0] = rng.normal(size=1000)   # ordinary dim
        self.action[995:, 1] = 0.2                    # nonzero in 0.5% of rows: q01 == q99 == 0
        # dim 2 stays constant 0
        self.state = rng.normal(size=(1000, 2))

    def test_collapsed_pair_widened_to_min_max(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            write_dataset(root, self.action, self.state)
            ls.write_exact_stats(root)
            stats = json.loads((root / "meta" / "stats.json").read_text())["action"]
            self.assertAlmostEqual(stats["q01"][1], 0.0)
            self.assertAlmostEqual(stats["q99"][1], 0.2, places=6)
            self.assertAlmostEqual(stats["q90"][1], 0.2, places=6)
            # The ordinary dim keeps its real quantiles; the constant one stays collapsed.
            self.assertAlmostEqual(stats["q99"][0], float(np.quantile(self.action[:, 0].astype(np.float32), 0.99)),
                                   places=5)
            self.assertEqual(stats["q01"][2], stats["q99"][2])
            self.assertIsNone(ls.stats_problem(root))

    def test_old_stats_with_collapsed_dims_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            write_dataset(root, self.action, self.state)
            widen = ls.widen_collapsed_quantiles
            try:
                ls.widen_collapsed_quantiles = lambda entry: None  # stats written before the fix
                ls.write_exact_stats(root)
            finally:
                ls.widen_collapsed_quantiles = widen
            reason = ls.stats_problem(root)
            self.assertIsNotNone(reason)
            self.assertIn("action dims [1]", reason)


if __name__ == "__main__":
    unittest.main()
