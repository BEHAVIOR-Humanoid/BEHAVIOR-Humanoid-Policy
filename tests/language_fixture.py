from __future__ import annotations

import json
from types import SimpleNamespace

from behavior_humanoid_policy.language.stage_language import DEFAULT_CATALOG_ROOT, load_catalog


def write_task_table(root, task="make_coffee", *, version="v2.1", **settings):
    text = load_catalog(DEFAULT_CATALOG_ROOT, task)["instruction"]
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    info = meta / "info.json"
    data = json.loads(info.read_text()) if info.is_file() else {}
    info.write_text(json.dumps({"fps": 50, **data, "codebase_version": version, "total_tasks": 1}))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": text}) + "\n")
    manifest = {
        "language_version": 4,
        "language": {task: {"instruction": text, "task_indices": [0]}},
        "episodes": [{"activity": task, "task_index": 0}],
        **settings,
    }
    (root / "conversion_manifest.json").write_text(json.dumps(manifest))
    return text


def trial_env(activity, *bodies):
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, activity)
    return SimpleNamespace(
        bhddl_activity=activity,
        _conditions=SimpleNamespace(goal_conditions=[catalog["goal_expression"]]),
        loaded_objects=lambda: dict.fromkeys(bodies),
    )
