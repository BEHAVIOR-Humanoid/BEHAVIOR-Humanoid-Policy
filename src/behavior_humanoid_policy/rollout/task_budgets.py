"""Default rollout limits: five times each task's mean teleoperation duration.

A rollout tick is one 50 Hz control step. Each budget is
``ceil(5 * mean_teleop_seconds * 50 / 100) * 100``: five times the task's mean
demonstration length in control ticks, rounded up to the next 100 ticks. A few tasks
keep an earlier, longer limit; no budget is shorter than five times its mean.

An explicit ``--max-ticks`` overrides these defaults. An activity without a measured
budget has no default and needs an explicit limit.
"""
from __future__ import annotations

from typing import Mapping

TASK_MAX_TICKS: Mapping[str, int] = {
    "checkout_grocery_at_checkout_counter": 4200,
    "checkout_grocery_at_self_checkout_counter": 6300,
    "clean_up_desktop": 9200,
    "collect_folders_into_box": 11900,
    "load_grocery_from_storage_to_freezer_shelf": 25800,
    "mop_supermarket_floor": 4500,
    "pick_grocery_from_left_shelf_to_cart": 7400,
    "pick_grocery_from_refrigerator_high_level_to_cart": 12000,
    "pick_grocery_from_refrigerator_low_level_to_cart": 13300,
    "pick_grocery_from_right_shelf_to_cart": 6600,
    "pick_produce_from_shelf_to_bucket": 6400,
    "step_on_trash_bin_and_throw_trash": 9800,
    "heat_meal_box": 31400,
    "load_paper_to_printer": 11800,
    "load_produce_from_cold_storage_to_shelf": 41000,
    "load_water_bottle_onto_dispenser": 8200,
    "make_coffee": 39000,
    "open_door_and_put_folder_on_the_desk": 14000,
    "pick_up_stapler_from_ground_and_put_on_desk": 9100,
    "pour_trash_from_trash_bin_into_trash_cart": 38700,
    "cut_vegetables": 20200,
    "flip_patty": 7400,
    "make_soup": 19600,
    "pour_wine_into_glass": 9900,
    "scoop_ice_into_shaker": 9300,
    "serve_dish": 7100,
    "shake_cocktail": 22000,
    "tap_beer": 7300,
    "wash_plate": 6500,
    "wipe_table": 2700,
    "clean_up_dog_poop": 19300,
    "clean_up_cheese_before_robot_vacuum": 10000,
    "make_chocolate_toast": 43200,
    "wash_toilet": 4700,
    "put_dirty_plates_into_dishwasher": 33600,
    "put_pizza_from_refrigerator_to_oven": 33600,
    "catch_falling_box_from_shelf": 4000,
    "flatten_carton_into_bin": 33900,
    "kick_box_into_zone": 2300,
    "pick_parcel_from_conveyor": 5800,
    "pick_up_box_from_workstation_to_shelf": 4800,
    "pick_up_tool_from_table_to_box": 6900,
    "put_box_to_lower_level": 5000,
    "tape_up_box": 22500,
    "unload_cargo_from_truck": 26800,
    "weigh_parcel_and_put_onto_cart": 12600,
    "collect_toys_from_ground_to_box": 24900,
    "insert_flower_into_vase": 9700,
    "open_car_trunk_and_unload_bags": 11400,
    "put_shoes_onto_shelf": 14300,
}


def max_ticks_for(activity: str | None) -> int:
    """The measured tick budget for *activity*; raises ``ValueError`` if it has none."""
    task = str(activity or "").strip()
    if task not in TASK_MAX_TICKS:
        raise ValueError(f"no measured max_ticks budget for activity {activity!r}; pass --max-ticks explicitly")
    return TASK_MAX_TICKS[task]
