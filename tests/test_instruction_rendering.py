import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_fixture import NAMES, bindings_for, rendered_instruction
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, StageLanguageError, activities_for, dataset_language, load_catalog, read_tasks, render_bound,
)


def test_named_lists_sort_by_english_name_without_position_or_pickup_clues():
    task = "step_on_trash_bin_and_throw_trash"
    trash = ["fast_food_cup", "crushed_water_bottle"]
    text = rendered_instruction(task, {"trash": trash})
    assert text == ("Pick up the crushed water bottle and the McDonald's cup, walk to the pedal trash bin, "
                    "step on the pedal, and throw the trash inside.")
    assert text == rendered_instruction(task, {"trash": trash[::-1]})
    task = "shake_cocktail"
    liquor = ["bottle_of_vodka", "bottle_of_rum"]
    text = rendered_instruction(task, {"liquor": liquor, "glass": "glass_tumbler"})
    assert text.startswith("Pour the bottle of rum and the bottle of vodka into the cocktail shaker, ")
    assert "pour the cocktail into the glass tumbler" in text
    with pytest.raises(StageLanguageError):
        activities_for([text.replace("rum and the bottle of vodka", "vodka and the bottle of rum")])


def test_lists_preserve_repeats_and_each_occurrence_of_a_role_names_the_same_object():
    task = "collect_folders_into_box"
    text = rendered_instruction(task, {"folder": ["green_folder", "red_folder", "green_folder"]})
    assert text.startswith("Put the green folder, the green folder and the red folder ")
    assert activities_for([text]) == {text: task}
    task = "pick_grocery_from_refrigerator_high_level_to_cart"
    assert rendered_instruction(task, {"grocery": "boxed_drink"}).count("the box of milk") == 2


def test_missing_or_invented_instructions_and_bindings_are_errors():
    task = "make_soup"
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    text = catalog["instruction"]
    bindings = bindings_for(task)
    for invalid in (task, task.replace("_", " "), "Task complete.", text, "", None):
        with pytest.raises(StageLanguageError):
            activities_for([invalid])
    for invalid in (None, {}, {"broth": "box_of_chicken_broth"}, {**bindings, "item": "apple"}):
        with pytest.raises(StageLanguageError):
            render_bound(text, catalog, NAMES, invalid)
    with pytest.raises(StageLanguageError):
        render_bound(text, catalog, None, bindings)
    with pytest.raises(StageLanguageError):
        render_bound("Pick up the {broth}.", catalog, NAMES, bindings)


def test_equal_sorted_lists_share_one_row_in_real_parquet(tmp_path):
    from v3_fixture import write_v3

    task = "checkout_grocery_at_checkout_counter"
    items = [["tomato"], ["banana", "apple"], ["banana", "tomato", "apple"], ["apple", "banana"]]
    dataset = write_v3(tmp_path / "v3", task, [range(6) for _ in items], assets=[{"grocery": a} for a in items])
    suffix = " from the checkout counter over the scanner, one at a time, and put each into the paper grocery bag."
    rows = [f"Scan {words}{suffix}" for words in ("the tomato", "the apple and the banana",
                                                 "the apple, the banana and the tomato")]
    assert read_tasks(dataset) == rows
    path = dataset / "conversion_manifest.json"
    manifest = json.loads(path.read_text())
    assert [episode["task_index"] for episode in manifest["episodes"]] == [0, 1, 2, 1]
    view = dataset_language(dataset)
    assert view["tasks"] == rows
    assert view["map"][task]["task_indices"] == [0, 1, 2]
    path.unlink()
    assert dataset_language(dataset) == view


def test_conversion_refuses_old_language_versions(tmp_path):
    from v3_fixture import write_v3
    from behavior_humanoid_policy.policy.gr00t import convert

    dataset = write_v3(tmp_path / "v3", "cut_vegetables")
    path = dataset / "conversion_manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "language_version": 2}))
    with pytest.raises(ValueError, match="language version 2"):
        convert.convert_session(dataset, tmp_path / "gr00t")
    assert not (tmp_path / "gr00t").exists()
