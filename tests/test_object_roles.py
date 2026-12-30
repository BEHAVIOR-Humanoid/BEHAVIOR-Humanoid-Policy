from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_fixture import NAMES, rendered_instruction
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, StageLanguageError, activities_for, bind_objects, load_catalog, render_bound, slot_category,
)


def bind(task, bodies):
    return bind_objects(load_catalog(DEFAULT_CATALOG_ROOT, task), NAMES, bodies)


def test_every_legal_layout_renders_a_recognizable_instruction():
    for path in DEFAULT_CATALOG_ROOT.glob("*/language.json"):
        task = path.parent.name
        catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
        for layout in catalog.get("allowed_slots", [[]]):
            objects = ["distractor_1"]
            for slot in layout:
                category, number = slot_category(slot)
                objects.append(f"{NAMES['categories'][category][0]}_{number}")
            bound = bind_objects(catalog, NAMES, objects)
            text = render_bound(catalog["instruction"], catalog, NAMES, bound)
            assert "{" not in text and "}" not in text
            assert activities_for([text]) == {text: task}


def test_only_an_exact_loaded_body_for_the_requested_slot_can_bind():
    task = "cut_vegetables"
    assert bind(task, ["apple_1", "onion_2", "cucumber_1"]) == {"vegetable": "cucumber"}
    for bodies in ([], ["onion_2"], ["onion_1", "cucumber_1"]):
        with pytest.raises(StageLanguageError):
            bind(task, bodies)
    with pytest.raises(StageLanguageError):
        bind("collect_toys_from_ground_to_box", ["house_toy_059_1", "toy_rocket_2", "teddy_bear_3"])
    with pytest.raises(StageLanguageError, match="ambiguous"):
        bind("pick_produce_from_shelf_to_bucket", ["avocado_1", "orange_1"])


def test_optional_objects_still_have_to_form_a_valid_layout():
    task = "checkout_grocery_at_checkout_counter"
    assert bind(task, ["banana_1"]) == {"grocery": ["banana"]}
    assert bind(task, ["banana_1", "apple_2"]) == {"grocery": ["banana", "apple"]}
    with pytest.raises(StageLanguageError, match="combination"):
        bind(task, ["banana_1", "apple_3"])
    with pytest.raises(StageLanguageError, match="combination"):
        bind("put_shoes_onto_shelf", ["shoe_high_heel_a_1", "shoe_soccer_cleat_b_1"])


def test_a_group_uses_the_generic_word_only_when_complete_and_mixed():
    task = "make_soup"
    pieces = ["cucumber_aa", "cucumber_ab", "cucumber_ba", "cucumber_bb"]
    assert "with the quarter cucumber," in rendered_instruction(task, {"pieces": pieces})
    pieces[0] = "eggplant_aa"
    assert "with the vegetables," in rendered_instruction(task, {"pieces": pieces})
    with pytest.raises(StageLanguageError):
        rendered_instruction(task, {"pieces": pieces[:3]})
    with pytest.raises(StageLanguageError):
        rendered_instruction(task, {"pieces": [*pieces[:3], "tomato"]})
    with pytest.raises(StageLanguageError):
        rendered_instruction(task, {"pieces": [*pieces[:3], "cucumber_ba"]})
    task = "load_produce_from_cold_storage_to_shelf"
    assert "pour the tomato " in rendered_instruction(task, {"produce": ["tomato", "tomato"]})
    assert "pour the produce " in rendered_instruction(task, {"produce": ["tomato", "apple"]})
    with pytest.raises(StageLanguageError):
        rendered_instruction(task, {"produce": []})
