import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_fixture import NAMES
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, NAMES_FILE, StageLanguageError, load_catalog, load_names, slot_category,
)


def test_name_table_contains_only_referenced_assets():
    categories = set()
    for path in DEFAULT_CATALOG_ROOT.glob("*/language.json"):
        catalog = load_catalog(DEFAULT_CATALOG_ROOT, path.parent.name)
        for role in catalog.get("roles", {}).values():
            categories.update(slot_category(slot)[0] for slot in role["slots"])
    assert categories == set(NAMES["categories"])
    assert set(NAMES["assets"]) == {asset for assets in NAMES["categories"].values() for asset in assets}
    assert NAMES["assets"]["yellow_taxi_toy_car"]["name"] == "yellow toy car"
    assert "house_toy_059" not in NAMES["assets"]


@pytest.mark.parametrize("record", [{}, {"name": ""}, {"name": None}, {"name": "{item}"}])
def test_missing_names_cannot_turn_into_inferred_labels(tmp_path, record):
    table = {"schema_version": 3, "categories": {"fruit.n.01": ["red_apple"]}, "assets": {"red_apple": record}}
    (tmp_path / NAMES_FILE).write_text(json.dumps(table))
    with pytest.raises(StageLanguageError):
        load_names(tmp_path)


def test_invalid_name_table_and_unknown_version_are_refused(tmp_path):
    table = {"schema_version": 3, "categories": {"fruit.n.01": ["apple"]}, "assets": {}}
    path = tmp_path / NAMES_FILE
    path.write_text(json.dumps(table))
    with pytest.raises(StageLanguageError, match="apple"):
        load_names(tmp_path)
    path.write_text(json.dumps({**NAMES, "schema_version": 2}))
    with pytest.raises(StageLanguageError, match="version"):
        load_names(tmp_path)
