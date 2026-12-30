from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from v3_fixture import CAMERA_LEVELS, LeRobotDataset, write_v3  # noqa: E402

from behavior_humanoid_policy.data.episode_video import EpisodeImages, video_frame_count  # noqa: E402

try:
    import av
except ImportError:
    av = None

if LeRobotDataset is not None:
    import pandas as pd

    from behavior_humanoid_policy.data import lerobot_v3
    from behavior_humanoid_policy.policy.psi0 import convert as convert_psi0
    from behavior_humanoid_policy.policy.gr00t import convert as convert_gr00t
    from behavior_humanoid_policy.policy.gr00t import train_adapter as gr00t

LENGTHS = (7, 12, 4)  # uneven, so every cut lands mid-file on both sides


@unittest.skipIf(av is None, "needs PyAV")
class EpisodeImagesTest(unittest.TestCase):
    def test_sequential_strided_and_backward_reads_keep_row_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "wrist.mp4"
            levels = (30, 60, 90, 120, 150, 180)
            with av.open(str(video), "w") as output:
                stream = output.add_stream("libx264", rate=50)
                stream.width, stream.height = 32, 16
                for level in levels:
                    rgb = np.full((16, 32, 3), level, dtype=np.uint8)
                    output.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
                output.mux(stream.encode())

            with EpisodeImages(video, n_rows=len(levels)) as images:
                for row in (0, 1, 5, 2, 2):
                    self.assertAlmostEqual(float(images.frame(row).mean()), levels[row], delta=3)
                selected = list(images.iter_frames(start=1, step=2))
                self.assertEqual([i for i, _ in selected], [1, 3, 5])
                for i, frame in selected:
                    self.assertAlmostEqual(float(frame.mean()), levels[i], delta=3)
                with self.assertRaises(IndexError):
                    images.frame(len(levels))
            with self.assertRaises(ValueError):
                EpisodeImages(video, n_rows=len(levels) - 1)

    def test_requires_an_explicit_mp4_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rgb.mp4").touch()
            with self.assertRaises(FileNotFoundError):
                EpisodeImages(root, n_rows=1)
            image = root / "000001.jpg"
            image.touch()
            with self.assertRaises(ValueError):
                EpisodeImages(image, n_rows=1)


@unittest.skipIf(LeRobotDataset is None, "needs lerobot and PyAV")
class DerivedConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.v3 = write_v3(cls.root / "v3", episodes=[[0] * (n - 1) for n in LENGTHS],
                          img_size=16, action_shift=1, cameras=CAMERA_LEVELS)
        cls.gr00t = cls.root / "gr00t"
        cls.psi0 = cls.root / "psi0"
        convert_gr00t.convert_session(cls.v3, cls.gr00t)
        convert_psi0.convert_session(cls.v3, cls.psi0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def source_actions(self, episode):
        data = pd.read_parquet(self.v3 / "data/chunk-000/file-000.parquet")
        return np.stack(data[data["episode_index"] == episode]["action"].to_numpy())

    def test_gr00t_tree_passes_the_preflight_and_names_every_camera(self):
        gr00t.check_dataset(self.gr00t)
        modality = json.loads((self.gr00t / "meta/modality.json").read_text())
        self.assertEqual(modality["video"], {
            "left": {"original_key": "observation.images.left"},
            "wrist_left": {"original_key": "observation.images.wrist_left"},
            "wrist_right": {"original_key": "observation.images.wrist_right"},
        })
        info = json.loads((self.gr00t / "meta/info.json").read_text())
        self.assertEqual(info["total_videos"], 3 * len(LENGTHS))

    def test_rows_actions_and_pixels_survive_the_cut(self):
        for name, root, keys in (
            ("gr00t", self.gr00t, {"observation.images.left": "observation.images.left",
                                   "observation.images.wrist_right": "observation.images.wrist_right"}),
            ("psi0", self.psi0, {"observation.images.egocentric": "observation.images.left",
                                 "observation.images.wrist_left": "observation.images.wrist_left"}),
        ):
            for episode, n in enumerate(LENGTHS):
                with self.subTest(converter=name, episode=episode):
                    table = pd.read_parquet(root / f"data/chunk-000/episode_{episode:06d}.parquet")
                    self.assertEqual(len(table), n - 1)  # the shift drops the last row
                    if name == "gr00t":
                        actions = np.stack(table["action"].to_numpy())
                    else:
                        actions = np.concatenate([np.stack(table[k].to_numpy()) for k in
                                                  ("action.body_token", "action", "action.neck")], axis=1)
                    np.testing.assert_array_equal(actions, self.source_actions(episode))
                    np.testing.assert_array_equal(actions[:, 0], np.arange(1, n))  # row t -> t+1
                    for key, source_key in keys.items():
                        video = root / f"videos/chunk-000/{key}/episode_{episode:06d}.mp4"
                        self.assertEqual(video_frame_count(video), n - 1)
                        with EpisodeImages(video, n_rows=n - 1) as frames:
                            for row in (0, n - 2):
                                self.assertAlmostEqual(float(frames.frame(row).mean()),
                                                       CAMERA_LEVELS[source_key], delta=3)

    def test_manifests_keep_episode_ids_and_inherit_row_choices(self):
        for root in (self.gr00t, self.psi0):
            manifest = json.loads((root / "conversion_manifest.json").read_text())
            self.assertEqual(manifest["source_format"], "lerobot_v3.0")
            self.assertTrue(manifest["wrist"])
            self.assertEqual(manifest["action_shift"], 1)
            self.assertEqual(manifest["total_frames"], sum(LENGTHS) - len(LENGTHS))
            self.assertEqual([e["episode_id"] for e in manifest["episodes"]],
                             [f"v3/{i:04d}" for i in range(len(LENGTHS))])

    def test_psi0_val_split_takes_episodes_off_the_end(self):
        out = self.root / "psi0_split"
        summary = convert_psi0.convert_session(self.v3, out, val_fraction=0.34)
        self.assertEqual([e.split for e in summary.episodes], ["train", "train", "val"])
        val = json.loads((out.with_name("psi0_split_val") / "meta/info.json").read_text())
        self.assertEqual(val["total_frames"], LENGTHS[-1] - 1)

    def test_psi0_reconversion_does_not_train_on_a_stale_split(self):
        from behavior_humanoid_policy.policy.psi0 import TrainingConfig

        out = self.root / "psi0_resplit"
        val = out.with_name(out.name + "_val")
        convert_psi0.convert_session(self.v3, out)
        self.assertIsNone(lerobot_v3.derived_mismatch(self.v3, out, val_fraction=0))
        self.assertIsNotNone(lerobot_v3.derived_mismatch(self.v3, out, val_fraction=0.34))
        convert_psi0.convert_session(self.v3, out, overwrite=True, val_fraction=0.34)
        self.assertIsNone(lerobot_v3.derived_mismatch(self.v3, out, val_fraction=0.34))
        self.assertIsNotNone(lerobot_v3.derived_mismatch(self.v3, out, val_fraction=0))
        old_val = (val / "conversion_manifest.json").read_bytes()
        convert_psi0.convert_session(self.v3, out, overwrite=True)
        self.assertEqual((val / "conversion_manifest.json").read_bytes(), old_val)
        self.assertIsNone(lerobot_v3.derived_mismatch(self.v3, out, val_fraction=0))
        self.assertEqual(TrainingConfig.train_roots(out), [out.resolve()])
        self.assertEqual(TrainingConfig.training_frames(out), sum(LENGTHS) - len(LENGTHS))

    def test_a_cut_that_is_not_frame_exact_is_refused(self):
        src = self.v3 / "videos/observation.images.left/chunk-000/file-000.mp4"
        dst = self.root / "bad.mp4"
        with self.assertRaises(ValueError):
            lerobot_v3.cut_episode_video(src, dst, 0.0, 6 / 50, frames=5)
        self.assertFalse(dst.exists())

    def test_refuses_a_tree_that_is_not_v3(self):
        with self.assertRaisesRegex(ValueError, "v3.0"):
            convert_gr00t.convert_session(self.gr00t, self.root / "again")


if __name__ == "__main__":
    unittest.main()
