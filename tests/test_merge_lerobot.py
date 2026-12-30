"""merge_lerobot: several v3.0 datasets -> one v3.0 dataset that the
GR00T, Psi-0 and XR-1 converters read like any single-task dataset."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from v3_fixture import LeRobotDataset, write_v3  # noqa: E402
from behavior_humanoid_policy.data import merge as merge_lerobot  # noqa: E402
from behavior_humanoid_policy.policy.gr00t import convert as convert_gr00t  # noqa: E402
from behavior_humanoid_policy.policy.psi0 import convert as convert_psi0  # noqa: E402
from behavior_humanoid_policy.policy.xr1 import convert as convert_xr1  # noqa: E402
from behavior_humanoid_policy.data.lerobot_v3 import LeRobotV3Source  # noqa: E402
from behavior_humanoid_policy.language.stage_language import (  # noqa: E402
    DEFAULT_CATALOG_ROOT, dataset_language, load_catalog, read_tasks,
)

TASKS = {"checkout_grocery_at_checkout_counter": 14, "mop_supermarket_floor": 6}


class MergeLeRobotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, BHP_DATASET_CACHE=str(self.root / "cache")))
        if LeRobotDataset is not None:
            self.enterContext(patch("datasets.config.HF_DATASETS_CACHE", self.root / "hf-datasets"))

    def convert(self, task: str, episodes: int = 2, *, offset: float = 0.0,
                img_size: int = 8, name: str | None = None, crf: int = 18, no_neck: bool = False) -> Path:
        out = self.root / "v3" / (name or task)
        if out.exists():
            shutil.rmtree(out)
        frames = range(TASKS[task])
        return write_v3(out, task, [frames] * episodes, img_size=img_size, offset=offset, crf=crf,
                        no_neck=no_neck)

    def prompts(self, dataset: Path) -> list[str]:
        tasks = read_tasks(dataset)
        rows = []
        for file in (dataset / "data").glob("chunk-*/file-*.parquet"):
            table = pq.read_table(file)
            self.assertNotIn("substage_index", table.column_names)
            rows.extend(zip(table["index"].to_pylist(), table["task_index"].to_pylist()))
        return [tasks[i] for _, i in sorted(rows)]

    def rows(self, dataset: Path, key: str) -> np.ndarray:
        files = sorted((dataset / "data").glob("chunk-*/file-*.parquet"))
        return np.concatenate([np.stack(pq.read_table(f, columns=[key]).column(key).to_numpy(
            zero_copy_only=False)) for f in files]).astype(np.float64)

    def test_merge_keeps_episode_order_language_and_writes_exact_stats(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 2, offset=0.0)
        b = self.convert("mop_supermarket_floor", 3, offset=50.0)
        out = self.root / "merged"
        summary = merge_lerobot.merge([a, b], out)

        source = LeRobotV3Source(out)  # what every derived converter opens
        self.assertEqual(len(source), 5)
        activities = [entry["activity"] for entry in source.entries]
        self.assertEqual(activities, ["checkout_grocery_at_checkout_counter"] * 2
                         + ["mop_supermarket_floor"] * 3)
        self.assertEqual(summary["total_frames"], sum(e["frames_written"] for e in source.entries))
        self.assertEqual({p.name for p in out.iterdir()}, {"data", "videos", "meta"})
        self.assertEqual({p.name for p in (out / "meta").iterdir()},
                         {"info.json", "stats.json", "tasks.parquet", "episodes"})

        templates = [load_catalog(DEFAULT_CATALOG_ROOT, task)["instruction"] for task in TASKS]
        instructions = [read_tasks(a)[0], templates[1]]
        self.assertIn("{grocery#*}", templates[0])
        self.assertNotIn("{", instructions[0])
        self.assertEqual(source.tasks, instructions)
        self.assertEqual(source.language["map"], {
            task: {"instruction": templates[i], "task_indices": [i]} for i, task in enumerate(TASKS)
        })
        self.assertEqual([e["task_index"] for e in source.entries], [0, 0, 1, 1, 1])
        self.assertEqual(self.prompts(out), self.prompts(a) + self.prompts(b))
        # Exact pooled stats: quantiles over every merged row, not averaged per episode.
        stats = json.loads((out / "meta/stats.json").read_text())
        for key in ("action", "observation.state"):
            values = np.concatenate([self.rows(a, key), self.rows(b, key)])
            np.testing.assert_allclose(stats[key]["min"], values.min(axis=0), rtol=1e-6)
            np.testing.assert_allclose(stats[key]["max"], values.max(axis=0), rtol=1e-6)
            np.testing.assert_allclose(stats[key]["mean"], values.mean(axis=0), rtol=1e-6)
            np.testing.assert_allclose(stats[key]["std"], values.std(axis=0), rtol=1e-6, atol=1e-9)
            for name, q in (("q01", 0.01), ("q50", 0.5), ("q99", 0.99)):
                np.testing.assert_allclose(stats[key][name], np.quantile(values, q, axis=0),
                                           rtol=1e-6, atol=1e-9)
            self.assertEqual(stats[key]["count"], [len(values)])

    def test_single_task_conversion_writes_exact_stats(self):
        from behavior_humanoid_policy.data.lerobot_stats import stats_problem

        out = self.convert("checkout_grocery_at_checkout_counter", 3, offset=0.0)
        self.assertIsNone(stats_problem(out))
        stats = json.loads((out / "meta/stats.json").read_text())
        for key in ("action", "observation.state"):
            values = self.rows(out, key)
            for name, q in (("q01", 0.01), ("q99", 0.99)):
                np.testing.assert_allclose(stats[key][name], np.quantile(values, q, axis=0),
                                           rtol=1e-6, atol=1e-9)

    def test_gr00t_and_psi0_derive_from_a_merged_dataset(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 2)
        b = self.convert("mop_supermarket_floor", 2, offset=50.0)
        merged = self.root / "merged"
        merge_lerobot.merge([a, b], merged)
        for module in (convert_gr00t, convert_psi0):
            with self.subTest(converter=module.__name__):
                out = self.root / module.__name__
                module.convert_session(merged, out)
                manifest = json.loads((out / "conversion_manifest.json").read_text())
                self.assertEqual(len(manifest["episodes"]), 4)
                self.assertEqual({e["activity"] for e in manifest["episodes"]}, set(TASKS))
                self.assertEqual(manifest["language"],
                                 dataset_language(merged)["map"])
                self.assertEqual(read_tasks(out), read_tasks(merged))
                self.assertEqual(dataset_language(out), dataset_language(merged))

    def test_xr1_derives_from_a_merged_dataset(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1, img_size=224)
        b = self.convert("mop_supermarket_floor", 1, offset=50.0, img_size=224)
        merged = self.root / "merged"
        merge_lerobot.merge([a, b], merged)
        self.assertFalse((merged / "conversion_manifest.json").exists())
        out = self.root / "xr1"
        manifest = convert_xr1.convert_session(merged, out)
        self.assertEqual([e["activity"] for e in manifest["episodes"]], list(TASKS))
        info = json.loads((out / "meta/info.json").read_text())
        self.assertIsNone(info["activity"])
        self.assertEqual(info["activities"], list(TASKS))
        self.assertEqual(manifest["language"],
                         dataset_language(merged)["map"])
        self.assertEqual(read_tasks(out), read_tasks(merged))

    def test_refuses_inputs_that_disagree(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        older = self.convert("mop_supermarket_floor", 1, name="mop_v1")
        manifest = json.loads((older / "conversion_manifest.json").read_text())
        del manifest["language_version"]
        (older / "conversion_manifest.json").write_text(json.dumps(manifest))
        v2 = self.convert("mop_supermarket_floor", 1, name="mop_v2")
        manifest = json.loads((v2 / "conversion_manifest.json").read_text())
        manifest["language_version"] = 2
        (v2 / "conversion_manifest.json").write_text(json.dumps(manifest))
        # Another source size merges, but the merge no longer says one: a rollout then falls
        # back as for data converted before the size was recorded.
        other_camera = self.convert("mop_supermarket_floor", 1, name="mop_camera")
        manifest = json.loads((other_camera / "conversion_manifest.json").read_text())
        manifest["source_cameras"] = {"observation.images.left": [640, 480]}
        (other_camera / "conversion_manifest.json").write_text(json.dumps(manifest))
        merge_lerobot.merge([a, other_camera], self.root / "merged-camera")
        self.assertNotIn("source_cameras", LeRobotV3Source(self.root / "merged-camera").info)
        manifest["img_size"] = 16
        (other_camera / "conversion_manifest.json").write_text(json.dumps(manifest))
        cases = {
            "features or fps differ": self.convert("mop_supermarket_floor", 1, img_size=16, name="mop16"),
            "img_size": other_camera,
            "Unsupported language version None": older,
            "Unsupported language version 2": v2,
            "crf": self.convert("mop_supermarket_floor", 1, crf=30, name="mop_crf30"),
        }
        for reason, b in cases.items():
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(merge_lerobot.MergeError, reason):
                    merge_lerobot.merge([a, b], self.root / f"merged-{b.name}")
                self.assertFalse((self.root / f"merged-{b.name}").exists())

    def test_merge_rejects_an_uncatalogued_instruction(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        b = write_v3(self.root / "v3" / "unknown", instruction="uncatalogued task")
        out = self.root / "merged"
        with self.assertRaisesRegex(merge_lerobot.MergeError, "No matching full instruction"):
            merge_lerobot.merge([a, b], out)
        self.assertFalse(out.exists())

    def test_refuses_the_same_episode_twice_and_a_single_input(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        twin = self.root / "v3" / "twin"
        shutil.copytree(a, twin)
        with self.assertRaisesRegex(merge_lerobot.MergeError, "is in both"):
            merge_lerobot.merge([a, twin], self.root / "merged")
        with self.assertRaisesRegex(merge_lerobot.MergeError, "at least two"):
            merge_lerobot.merge([a], self.root / "merged")

    def videos(self, dataset: Path) -> list[Path]:
        return sorted((dataset / "videos").rglob("*.mp4"))

    def test_merge_hardlinks_every_input_video_and_derives_from_it(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 2)
        b = self.convert("mop_supermarket_floor", 3, offset=50.0)
        out = self.root / "merged"
        original = self.videos(a)[0]
        original.chmod(0o644)
        manifest = merge_lerobot.merge([a, b], out)
        self.assertEqual(original.stat().st_mode & 0o777, 0o644)
        inputs = {path.stat().st_ino for path in self.videos(a) + self.videos(b)}
        merged = self.videos(out)
        # One output file per input file, each the same inode: no video bytes are copied.
        self.assertEqual(len(merged), len(self.videos(a)) + len(self.videos(b)))
        self.assertEqual({path.stat().st_ino for path in merged}, inputs)
        self.assertEqual(manifest["video_files"], {"mode": "hardlink", "linked": len(merged), "copied": 0})
        # The merged rows still read back as the inputs' rows, and the derived converters cut
        # each episode out of the linked files.
        source = LeRobotV3Source(out)
        self.assertEqual([episode.length for episode in source],
                         [episode.length for s in (a, b) for episode in LeRobotV3Source(s)])
        convert_gr00t.convert_session(out, self.root / "gr00t")
        # Removing an input leaves the merged dataset whole.
        for path in self.videos(a):
            path.unlink()
        self.assertTrue(all(path.stat().st_size for path in merged))

    def test_copy_mode_keeps_lerobots_own_video_files(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        b = self.convert("mop_supermarket_floor", 1, offset=50.0)
        manifest = merge_lerobot.merge([a, b], self.root / "merged", link_videos=False)
        inputs = {path.stat().st_ino for path in self.videos(a) + self.videos(b)}
        self.assertFalse({path.stat().st_ino for path in self.videos(self.root / "merged")} & inputs)
        self.assertEqual(manifest["video_files"], {"mode": "copy"})

    def test_a_merge_goes_stale_when_an_input_is_converted_again(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        b = self.convert("mop_supermarket_floor", 2, offset=50.0)
        out = self.root / "merged"
        merge_lerobot.main(["--input", str(a), "--input", str(b), "--output", str(out), "--if-stale"])
        self.assertIsNone(merge_lerobot.merge_mismatch([a, b], out))
        self.assertIn("merged from", merge_lerobot.merge_mismatch([b, a], out))
        before = (out / "meta/info.json").stat().st_mtime_ns
        merge_lerobot.main(["--input", str(a), "--input", str(b), "--output", str(out), "--if-stale"])
        self.assertEqual((out / "meta/info.json").stat().st_mtime_ns, before)  # left as is
        b = self.convert("mop_supermarket_floor", 3, offset=50.0)
        self.assertIn("converted again", merge_lerobot.merge_mismatch([a, b], out))
        merge_lerobot.main(["--input", str(a), "--input", str(b), "--output", str(out), "--if-stale"])
        self.assertIsNone(merge_lerobot.merge_mismatch([a, b], out))
        self.assertEqual(len(LeRobotV3Source(out)), 4)

    def test_xr1_records_its_source_settings_and_goes_stale_with_the_merge(self):
        from behavior_humanoid_policy.data.lerobot_v3 import derived_mismatch
        a = self.convert("checkout_grocery_at_checkout_counter", 1, img_size=224)
        b = self.convert("mop_supermarket_floor", 1, offset=50.0, img_size=224)
        merged = self.root / "merged"
        merge_lerobot.merge([a, b], merged)
        xr1 = self.root / "xr1"
        convert_xr1.convert_session(merged, xr1)
        manifest = json.loads((xr1 / "conversion_manifest.json").read_text())
        self.assertEqual(manifest["img_size"], 224)
        self.assertTrue(manifest["wrist"])
        self.assertIsNone(derived_mismatch(merged, xr1, only_recorded=True))
        self.assertIsNone(derived_mismatch(merged, xr1))
        # An XR-1 manifest from before the fields were recorded: source and age only.
        legacy = {k: v for k, v in manifest.items() if k not in ("img_size", "crf", "camera_layout")}
        (xr1 / "conversion_manifest.json").write_text(json.dumps(legacy))
        self.assertIsNone(derived_mismatch(merged, xr1, only_recorded=True))
        merge_lerobot.merge([a, b], merged, overwrite=True)  # merged again: newer source manifest
        self.assertIn("re-converted", derived_mismatch(merged, xr1, only_recorded=True))

    def test_refuses_inputs_from_another_camera_layout(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        b = self.convert("mop_supermarket_floor", 1, offset=50.0)
        manifest_path = b / "conversion_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["camera_layout"] = "videos"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(merge_lerobot.MergeError, "camera_layout"):
            merge_lerobot.merge([a, b], self.root / "merged")

    def test_refuses_inputs_with_and_without_a_neck(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        b = self.convert("mop_supermarket_floor", 1, offset=50.0, no_neck=True)
        with self.assertRaisesRegex(merge_lerobot.MergeError, "no_neck"):
            merge_lerobot.merge([a, b], self.root / "merged")

    def test_xr1_rebuilds_a_dataset_without_a_neck(self):
        from behavior_humanoid_policy.data.lerobot_v3 import derived_mismatch
        source = self.convert("mop_supermarket_floor", 1, img_size=224, no_neck=True)
        self.assertFalse(self.rows(source, "observation.state")[:, 43:45].any())
        self.assertFalse(self.rows(source, "action")[:, 78:80].any())
        self.assertTrue(self.rows(source, "action")[:, 64:78].any())
        xr1 = self.root / "xr1"
        convert_xr1.convert_session(source, xr1)
        self.assertTrue(json.loads((xr1 / "conversion_manifest.json").read_text())["no_neck"])
        self.assertIsNone(derived_mismatch(source, xr1))

    def test_output_is_group_readable_and_closed_to_others(self):
        a = self.convert("checkout_grocery_at_checkout_counter", 1)
        b = self.convert("mop_supermarket_floor", 1, offset=50.0)
        out = self.root / "merged"
        merge_lerobot.merge([a, b], out)
        for path in [out, *out.rglob("*")]:
            if path.stat().st_nlink > 1 and path.is_file():
                continue
            mode = path.stat().st_mode
            self.assertTrue(mode & 0o040, path)
            self.assertFalse(mode & 0o007, path)


if __name__ == "__main__":
    unittest.main()
