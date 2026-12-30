from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_fixture import NAMES, rendered_instruction
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, bind_objects, load_catalog, render_bound,
)


def prompt(task, objects):
    catalog = load_catalog(DEFAULT_CATALOG_ROOT, task)
    bindings = bind_objects(catalog, NAMES, objects)
    return render_bound(catalog["instruction"], catalog, NAMES, bindings)


def test_toys_and_parcels_use_display_names_regardless_of_position():
    toys = {"yellow_taxi_toy_car_1": (1, -8), "teddy_bear_2": (5, 3), "toy_rocket_3": (0, 1)}
    task = "collect_toys_from_ground_to_box"
    instruction = prompt(task, toys)
    assert instruction.startswith("Put the teddy bear, the toy rocket and the yellow toy car ")
    assert prompt(task, {k: (-x, -y) for k, (x, y) in reversed(toys.items())}) == instruction
    parcels = {"sealed_carton_half_1": (3, -1), "sealed_carton_cube_1": (2, 1), "courier_bag_1": (1, 0)}
    assert prompt("weigh_parcel_and_put_onto_cart", parcels).startswith(
        "Weigh the courier bag, the cube cardboard box and the small cardboard box "
    )


def test_fixed_instructions_require_no_objects():
    assert prompt("put_dirty_plates_into_dishwasher", []) == (
        "Open the dishwasher, put both plates from the kitchen island into the dishwasher, "
        "and close the dishwasher."
    )
    assert rendered_instruction("make_chocolate_toast").startswith("Toast both slices of bread ")
    assert rendered_instruction("put_pizza_from_refrigerator_to_oven") == (
        "Take the serving tray with the pizza out of the refrigerator, close the "
        "refrigerator, put the serving tray inside the oven, and close the oven."
    )
    assert "the stack of three cardboard boxes" in rendered_instruction("unload_cargo_from_truck")
    assert "put the box on the freezer shelf" in rendered_instruction("load_grocery_from_storage_to_freezer_shelf")
