"""policy.gr00t.convert: the v2.1 tree it writes, checked against what GR00T requires."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_fixture import rendered_instruction
from behavior_humanoid_policy.policy.gr00t import convert as convert_gr00t
from behavior_humanoid_policy.policy.gr00t import train_adapter as gr00t  # noqa: E402


class ModalityTest(unittest.TestCase):
    def test_the_written_modality_matches_the_recipes_ranges(self) -> None:
        modality = convert_gr00t.modality_json()
        self.assertEqual(
            modality["action"],
            {
                name: {"start": start, "end": end}
                for name, (start, end) in gr00t.MODALITY_ACTION_RANGES.items()
            },
        )
        self.assertEqual(modality["state"]["proprio"], {"start": 0, "end": 48})

    def test_the_annotation_points_at_the_task_index_column(self) -> None:
        """GR00T resolves that integer through meta/tasks.jsonl, which is why no literal
        annotation.* column is written into the parquet."""
        modality = convert_gr00t.modality_json()
        self.assertEqual(
            modality["annotation"]["human.task_description"]["original_key"], "task_index"
        )

    def test_modality_maps_all_three_training_views(self) -> None:
        videos = convert_gr00t.modality_json()["video"]
        self.assertEqual(list(videos), ["left", "wrist_left", "wrist_right"])
        for view, entry in videos.items():
            self.assertEqual(entry["original_key"], f"observation.images.{view}")


@unittest.skipUnless(find_spec("pyarrow"), "GR00T parquet writer requires pyarrow")
class WriterTest(unittest.TestCase):
    """The writer's meta/ tree must satisfy the recipe's own check_dataset."""

    def _write(self, root: Path, *, episodes: int = 2, rows: int = 5) -> None:
        videos = {
            f"observation.images.{view}": {"dtype": "video", "shape": [224, 224, 3]}
            for view in ("left", "wrist_left", "wrist_right")
        }
        writer = convert_gr00t.Gr00tWriter(root, fps=50, video_features=videos)
        for episode in range(episodes):
            writer.write_episode(
                episode_index=episode,
                task=rendered_instruction("checkout_grocery_at_checkout_counter"),
                state=np.zeros((rows, 48), dtype=np.float32),
                actions=np.zeros((rows, 80), dtype=np.float32),
                parquet_path=writer.parquet_path(episode),
            )
        writer.finalize()

    def test_the_output_passes_the_recipes_own_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            self._write(root)
            gr00t.check_dataset(root)

    def test_it_declares_v21_and_per_episode_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            self._write(root)
            info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["codebase_version"], "v2.1")
            self.assertIn("episode_", info["data_path"])
            self.assertIn("episode_", info["video_path"])

    def test_stats_carry_all_six_keys_gr00t_demands(self) -> None:
        """A missing one makes GR00T silently regenerate the whole file, costing a
        full-dataset scan on rank 0 before the first step."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            self._write(root)
            stats = json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))
            for key in ("observation.state", "action"):
                with self.subTest(key=key):
                    self.assertLessEqual(set(gr00t.REQUIRED_STATS), set(stats[key]))

    def test_stats_cover_every_float_feature_the_info_declares(self) -> None:
        """The writer declares `timestamp` as float32, so it must accumulate stats for it
        too -- otherwise check_stats_validity fails and GR00T rescans the whole dataset
        before the first step, which is precisely the cost this tree exists to avoid."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            self._write(root)
            info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
            stats = json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))
            float_features = {
                name
                for name, spec in info["features"].items()
                if "float" in str(spec.get("dtype", ""))
            }
            self.assertIn("timestamp", float_features)
            self.assertLessEqual(float_features, set(stats))

    def test_episodes_jsonl_records_the_length_gr00t_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            self._write(root, episodes=3, rows=7)
            lines = (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            for line in lines:
                self.assertEqual(json.loads(line)["length"], 7)

    def test_the_action_column_is_a_single_80_d_vector(self) -> None:
        """Psi-0 stores three pre-split columns; GR00T slices one by index range, and the
        two trees are not interchangeable in either direction."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            self._write(root)
            info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["features"]["action"]["shape"], [80])
            self.assertNotIn("action.body_token", info["features"])


if __name__ == "__main__":
    unittest.main()
