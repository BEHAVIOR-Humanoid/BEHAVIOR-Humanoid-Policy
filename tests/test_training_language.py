import json
from pathlib import Path
import tempfile
import unittest

from behavior_humanoid_policy.data.schema import LANGUAGE_VERSION
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, StageLanguageError, dataset_language, load_catalog,
)
from object_fixture import rendered_instruction


class TrainingLanguageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "dataset"
        self.tasks = ["make_coffee", "cut_vegetables", "cut_vegetables"]
        self.texts = [rendered_instruction(task, assets) for task, assets in zip(
            self.tasks, [None, {"vegetable": "onion"}, {"vegetable": "cucumber"}])]
        self.catalogs = {t: load_catalog(DEFAULT_CATALOG_ROOT, t) for t in self.tasks}
        self.manifest = {
            "language_version": LANGUAGE_VERSION,
            "language": {t: {"instruction": c["instruction"],
                             "task_indices": [i for i, name in enumerate(self.tasks) if name == t]}
                         for t, c in self.catalogs.items()},
            "episodes": [{"activity": t, "task_index": i} for i, t in enumerate(self.tasks)],
        }
        meta = self.dataset / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 50,
                                                    "total_tasks": 3, "total_episodes": 3}))
        self.write_table(self.texts)
        self.write_manifest()

    def write_table(self, texts):
        (self.dataset / "meta/tasks.jsonl").write_text("".join(
            json.dumps({"task_index": i, "task": text}) + "\n" for i, text in enumerate(texts)))

    def write_manifest(self):
        (self.dataset / "conversion_manifest.json").write_text(json.dumps(self.manifest))

    def test_reads_current_instructions_from_task_table(self):
        view = dataset_language(self.dataset)
        self.assertEqual(view["tasks"], self.texts)
        self.assertEqual(view["map"], self.manifest["language"])
        texts = [*self.texts[:2], rendered_instruction("cut_vegetables", {"vegetable": "eggplant"})]
        self.write_table(texts)
        self.assertEqual(dataset_language(self.dataset)["tasks"], texts)

    def test_rejects_empty_duplicate_unknown_or_unfilled_rows(self):
        for text in ("", self.texts[1], "make_coffee", "make coffee", "Task complete.",
                     self.catalogs["cut_vegetables"]["instruction"]):
            with self.subTest(text=text):
                self.write_table([text, *self.texts[1:]])
                with self.assertRaises(StageLanguageError):
                    dataset_language(self.dataset)

    def test_rejects_episode_pointing_at_wrong_activity_or_invalid_index(self):
        for index in (1, -1, 3, None, False):
            with self.subTest(index=index):
                self.manifest["episodes"][0]["task_index"] = index
                self.write_manifest()
                with self.assertRaises(StageLanguageError):
                    dataset_language(self.dataset)

    def test_rejects_manifest_mapping_different_from_task_table(self):
        self.manifest["language"]["make_coffee"]["task_indices"] = [0, 2]
        self.write_manifest()
        with self.assertRaises(StageLanguageError):
            dataset_language(self.dataset)

    def test_rejects_incompatible_conversions(self):
        for version in (None, 2, 3, LANGUAGE_VERSION + 1):
            with self.subTest(version=version):
                self.manifest["language_version"] = version
                self.write_manifest()
                with self.assertRaises(StageLanguageError):
                    dataset_language(self.dataset)
