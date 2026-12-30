from __future__ import annotations

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from v3_fixture import CAMERA_LEVELS, write_v3  # noqa: E402
from behavior_humanoid_policy.policy.psi0 import convert as convert_psi0  # noqa: E402

FPS = 50


class ConvertPsi0Test(unittest.TestCase):
    def convert(self, img_size=224):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        v3 = write_v3(Path(tmp.name) / "v3", img_size=img_size)
        out = Path(tmp.name) / "out"
        return convert_psi0.convert_session(v3, out), out

    def test_mp4_layout_produces_the_columns_psi_reads(self) -> None:
        summary, out = self.convert()
        self.assertEqual(len(summary.episodes), 1)
        self.assertEqual(summary.total_frames, 6)

        import pyarrow.parquet as pq

        table = pq.read_table(out / "data" / "chunk-000" / "episode_000000.parquet")
        for name, width in (
            (convert_psi0.STATE_KEY, 48),
            (convert_psi0.TOKEN_KEY, 64),
            (convert_psi0.HAND_KEY, 14),
            (convert_psi0.NECK_KEY, 2),
        ):
            self.assertIn(name, table.column_names)
            self.assertEqual(len(table.column(name)[0].as_py()), width, name)

        # float32, so compare with tolerance -- the error is ~1e-9, far inside the
        # tolerance_s=1e-4 LeRobot matches timestamps with.
        timestamps = table.column("timestamp").to_pylist()
        np.testing.assert_allclose(timestamps, [i / FPS for i in range(6)], atol=1e-6)
        self.assertEqual(table.column("index").to_pylist(), list(range(6)))
        self.assertEqual(table.column("frame_index").to_pylist(), list(range(6)))
        # next.done marks only the last row of the episode.
        self.assertEqual(table.column("next.done").to_pylist(), [False] * 5 + [True])

    def test_metadata_declares_v2_and_the_native_eye(self) -> None:
        _summary, out = self.convert(img_size=0)
        info = json.loads((out / "meta" / "info.json").read_text())
        self.assertEqual(info["codebase_version"], "v2.0")
        self.assertEqual(info["fps"], FPS)
        self.assertEqual(info["total_episodes"], 1)
        self.assertEqual(info["total_frames"], 6)
        self.assertEqual(info["features"][convert_psi0.IMAGE_KEY]["shape"], [4, 8, 3])

        instruction = ("Tamp the coffee and attach the portafilter, fill the black mug with coffee, "
                       "and put the black mug on the kitchen island.")
        episodes = [json.loads(line) for line in (out / "meta" / "episodes.jsonl").read_text().splitlines()]
        self.assertEqual(episodes, [{"episode_index": 0, "tasks": [instruction], "length": 6}])
        tasks = [json.loads(line) for line in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
        self.assertEqual(tasks, [{"task_index": 0, "task": instruction}])

    def test_square_and_native_sources_preserve_rows_and_actions(self) -> None:
        native_summary, native = self.convert(img_size=0)
        summary, out = self.convert(img_size=224)
        self.assertEqual(summary.total_frames, native_summary.total_frames)
        self.assertEqual(summary.image_shape, [224, 224, 3])
        info = json.loads((out / "meta/info.json").read_text())
        self.assertEqual(info["features"][convert_psi0.IMAGE_KEY]["shape"], [224, 224, 3])
        import av
        import pyarrow.parquet as pq

        native_table = pq.read_table(native / "data/chunk-000/episode_000000.parquet")
        table = pq.read_table(out / "data/chunk-000/episode_000000.parquet")
        self.assertTrue(table.equals(native_table))
        videos = out / "videos/chunk-000"
        self.assertEqual(info["total_videos"], 3)
        self.assertFalse((videos / "observation.images.right").exists())
        for key, level in CAMERA_LEVELS.items():
            target = "observation.images.egocentric" if key == "observation.images.left" else key
            with av.open(str(videos / target / "episode_000000.mp4")) as container:
                frames = list(container.decode(video=0))
            self.assertEqual(len(frames), 6)
            self.assertTrue(all((f.width, f.height) == (224, 224) for f in frames))
            self.assertAlmostEqual(frames[0].to_ndarray(format="rgb24").mean(), level, delta=3)

    def test_image_size_comes_from_the_v3_source(self) -> None:
        summary, out = self.convert()
        self.assertEqual(summary.image_shape, [224, 224, 3])
        manifest = json.loads((out / "conversion_manifest.json").read_text())
        self.assertEqual(manifest["img_size"], 224)
        self.assertEqual(manifest["source_format"], "lerobot_v3.0")
        self.assertFalse(hasattr(convert_psi0.build_parser().parse_args(["--input", "unused"]), "img_size"))

    @unittest.skipUnless(find_spec("pandas"), "v3 source reader requires pandas")
    def test_unfinished_source_is_rejected_before_touching_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            marker = out / "keep"
            marker.write_text("existing")
            (Path(tmp) / "source" / "meta").mkdir(parents=True)  # no meta/info.json
            with self.assertRaisesRegex(FileNotFoundError, "info.json"):
                convert_psi0.convert_session(Path(tmp) / "source", out, overwrite=True)
            self.assertEqual(marker.read_text(), "existing")

    def test_stats_are_written_for_both_consumers(self) -> None:
        _summary, out = self.convert()
        lerobot_stats = (out / "meta" / "stats.json").read_text()
        psi_stats = (out / "meta" / "stats_psi0.json").read_text()
        self.assertEqual(lerobot_stats, psi_stats)
        stats = json.loads(psi_stats)
        for key, width in (
            (convert_psi0.STATE_KEY, 48),
            (convert_psi0.TOKEN_KEY, 64),
            (convert_psi0.HAND_KEY, 14),
            (convert_psi0.NECK_KEY, 2),
        ):
            for bound in ("mean", "std", "min", "max", "q01", "q99"):
                self.assertEqual(len(stats[key][bound]), width, f"{key}.{bound}")

    def test_video_frame_count_matches_row_count(self) -> None:
        _summary, out = self.convert()
        from behavior_humanoid_policy.data.episode_video import video_frame_count

        path = out / "videos" / "chunk-000" / convert_psi0.IMAGE_KEY / "episode_000000.mp4"
        self.assertTrue(path.is_file())
        self.assertEqual(video_frame_count(path), 6)

    def test_manifest_is_the_finalization_sentinel(self) -> None:
        _summary, out = self.convert()
        manifest = json.loads((out / "conversion_manifest.json").read_text())
        self.assertEqual(manifest["total_frames"], 6)
        self.assertEqual(manifest["fps"], FPS)


if __name__ == "__main__":
    unittest.main()
