import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.language import rollout, stage_language as language
from behavior_humanoid_policy.rollout import scenes, task_budgets


class ActivityNames(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("BHP_TEST_BH_ROOT"), "set BHP_TEST_BH_ROOT to a trusted simulator checkout")
    def test_catalogs_match_the_simulator_problem_zero_goals(self):
        root = Path(os.environ["BHP_TEST_BH_ROOT"]).expanduser().resolve() / "bhddl"
        probe = """
import bhddl, json
print(json.dumps({task: bhddl.load(task, 0).goal_conditions for task in bhddl.list_tasks()}))
"""
        goals = json.loads(subprocess.check_output([sys.executable, "-B", "-c", probe], cwd=root))
        self.assertEqual(set(goals), set(scenes.TASK_SCENES))
        for task, conditions in goals.items():
            with self.subTest(task=task):
                catalog = language.load_catalog(language.DEFAULT_CATALOG_ROOT, task)
                env = SimpleNamespace(_conditions=SimpleNamespace(goal_conditions=conditions))
                self.assertEqual(rollout.loaded_goal(env), catalog["goal_expression"])

    def test_language_catalogs_match_measured_tasks(self):
        root = language.DEFAULT_CATALOG_ROOT
        tasks = {path.parent.name for path in root.glob("*/language.json")}
        self.assertEqual(tasks, set(scenes.TASK_SCENES))
        self.assertEqual(tasks, set(task_budgets.TASK_MAX_TICKS))
        for task in tasks:
            with self.subTest(task=task):
                catalog = language.load_catalog(root, task)
                self.assertEqual(catalog["task_name"], task)
                self.assertEqual(catalog["scene"], scenes.scene_for(task))
