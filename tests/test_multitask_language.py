from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from v3_fixture import write_v3  # noqa: E402
from behavior_humanoid_policy.data import merge as merge_lerobot  # noqa: E402
from behavior_humanoid_policy.policy.gr00t import convert as convert_gr00t  # noqa: E402
from behavior_humanoid_policy.policy.psi0 import convert as convert_psi0  # noqa: E402
from behavior_humanoid_policy.policy.xr1 import convert as convert_xr1  # noqa: E402
from behavior_humanoid_policy.language.stage_language import (  # noqa: E402
    DEFAULT_CATALOG_ROOT, StageLanguageError, dataset_language, load_catalog,
)
from behavior_humanoid_policy.language.rollout import task_instruction
from language_fixture import trial_env

CHECKOUT = "checkout_grocery_at_checkout_counter"
MOP = "mop_supermarket_floor"
TASKS = (CHECKOUT, MOP)


def instruction(task: str) -> str:
    template = load_catalog(DEFAULT_CATALOG_ROOT, task)["instruction"]
    return template.replace("{grocery#*}", "the avocado and the tomato")


class MultiTaskLanguageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def converted(self, task: str, *, img_size: int = 8) -> Path:
        assets = [{"grocery": ["tomato", "avocado"]}] if task == CHECKOUT else None
        out = self.root / "v3" / f"{task}-{img_size}"
        return write_v3(out, task, [range(14 if task == CHECKOUT else 6)], img_size=img_size, assets=assets)

    def merged(self, *, img_size: int = 8) -> Path:
        out = self.root / f"merged-{img_size}"
        if not out.exists():
            merge_lerobot.merge([self.converted(task, img_size=img_size) for task in TASKS], out)
        return out

    def test_merged_dataset_maps_each_task_to_its_own_rows(self):
        view = dataset_language(self.merged())
        self.assertEqual(view["tasks"], [instruction(t) for t in TASKS])
        self.assertEqual({t: entry["task_indices"] for t, entry in view["map"].items()},
                         {CHECKOUT: [0], MOP: [1]})

    def test_derived_formats_of_a_merged_dataset_pass_the_training_check(self):
        merged = self.merged()
        for module, policy in ((convert_gr00t, "gr00t"), (convert_psi0, "psi0")):
            with self.subTest(policy=policy):
                out = self.root / policy
                module.convert_session(merged, out)
                self.assertEqual(set(dataset_language(out)["map"]), set(TASKS))
        xr1 = self.root / "xr1"
        convert_xr1.convert_session(self.merged(img_size=224), xr1)
        self.assertEqual(set(dataset_language(xr1)["map"]), set(TASKS))

    def test_the_table_contains_only_the_full_instructions(self):
        out = self.root / "gr00t"
        convert_gr00t.convert_session(self.merged(), out)
        tasks = out / "meta/tasks.jsonl"
        rows = [json.loads(line) for line in tasks.read_text().splitlines()]
        self.assertEqual([row["task"] for row in rows], [instruction(task) for task in TASKS])
        for bad in (rows[:-1], [*rows, {"task_index": 2, "task": "Task complete."}],
                    [rows[0], {**rows[1], "task": "Not a catalog prompt."}]):
            with self.subTest(rows=len(bad)):
                tasks.write_text("".join(json.dumps(row) + "\n" for row in bad))
                with self.assertRaises(StageLanguageError):
                    dataset_language(out)

    def test_rollout_uses_the_catalog_of_its_own_activity(self):
        self.assertEqual(task_instruction(trial_env(MOP)), instruction(MOP))
        for bodies in (("tomato_1", "avocado_2"), ("avocado_1", "tomato_2")):
            self.assertEqual(task_instruction(trial_env(CHECKOUT, *bodies)), instruction(CHECKOUT))
        repeated = trial_env(CHECKOUT, "tomato_1", "avocado_2", "avocado_3")
        self.assertEqual(task_instruction(repeated),
                         instruction(CHECKOUT).replace("the avocado", "the avocado, the avocado"))
        with self.assertRaises(StageLanguageError):
            task_instruction(trial_env(CHECKOUT))


if __name__ == "__main__":
    unittest.main()
