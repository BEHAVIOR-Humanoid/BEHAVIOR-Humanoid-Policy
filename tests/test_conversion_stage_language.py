import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, StageLanguageError, dataset_language, load_catalog, placeholders, read_tasks,
)


def test_catalogs_describe_one_full_instruction_per_activity():
    for path in DEFAULT_CATALOG_ROOT.glob("*/language.json"):
        task = path.parent.name
        catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
        assert catalog["source"] == {"definition_path": f"bhddl/bhddl/activity_definitions/{task}/problem0.bhddl"}
        assert not {"stages", "variants", "canonical_stage_count"}.intersection(catalog)
        assert "sha256" not in path.read_text()
        text = catalog["instruction"]
        assert text.endswith(".") and len(text.split()) <= 35 and "it" not in text.split()
        assert {role for role, _ in placeholders(text)} == set(catalog.get("roles", {}))


@pytest.mark.parametrize("text", [
    "Scan the {grocery#1}.", "Scan the {grocery}.", "Scan the {produce#*}.", "Scan {the grocery.", "",
])
def test_only_placeholders_declared_for_that_role_are_valid(tmp_path, text):
    task = "checkout_grocery_at_checkout_counter"
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    (tmp_path / task).mkdir()
    (tmp_path / task / "language.json").write_text(json.dumps({**catalog, "instruction": text}))
    with pytest.raises(StageLanguageError):
        load_catalog(tmp_path, task)


@pytest.mark.parametrize("change", [
    {"allowed_slots": []},
    {"allowed_slots": [["glassware.n.01_1"]]},
    {"allowed_slots": [["glassware.n.01_1", "glassware.n.01_1"]]},
    {"goal_expression": []},
    {"catalog_schema_version": 2},
])
def test_bad_catalogs_are_rejected_before_binding(tmp_path, change):
    task = "shake_cocktail"
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    (tmp_path / task).mkdir()
    (tmp_path / task / "language.json").write_text(json.dumps({**catalog, **change}))
    with pytest.raises(StageLanguageError):
        load_catalog(tmp_path, task)


@pytest.mark.parametrize("version", ["v2.0", "v2.1", "bhp-xr1-v1", "future"])
def test_only_supported_derivatives_read_a_jsonl_task_table(tmp_path, version):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({"codebase_version": version}))
    text = load_catalog(DEFAULT_CATALOG_ROOT, "make_coffee")["instruction"]
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": text}))
    if version == "future":
        for read in (read_tasks, dataset_language):
            with pytest.raises(StageLanguageError, match="unsupported dataset version"):
                read(tmp_path)
    else:
        assert read_tasks(tmp_path) == [text]
