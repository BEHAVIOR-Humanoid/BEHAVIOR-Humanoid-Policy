"""Which scene each task is set in.

Scenes are looked up by BHDDL activity name.
Unknown activities use :data:`DEFAULT_SCENE`.
"""

from __future__ import annotations

from typing import Mapping

#: Fallback for tasks absent from :data:`TASK_SCENES`.
DEFAULT_SCENE = "supermarket"

#: task (bhddl activity) -> scene.
TASK_SCENES: Mapping[str, str] = {
    "pick_grocery_from_refrigerator_low_level_to_cart": "supermarket",
    "pick_grocery_from_refrigerator_high_level_to_cart": "supermarket",
    "pick_grocery_from_right_shelf_to_cart": "supermarket",
    "checkout_grocery_at_self_checkout_counter": "supermarket",
    "mop_supermarket_floor": "supermarket",
    "checkout_grocery_at_checkout_counter": "supermarket",
    "load_grocery_from_storage_to_freezer_shelf": "supermarket",
    "load_produce_from_cold_storage_to_shelf": "supermarket",
    "pick_grocery_from_left_shelf_to_cart": "supermarket",
    "pick_produce_from_shelf_to_bucket": "supermarket",
    "pour_trash_from_trash_bin_into_trash_cart": "office",
    "step_on_trash_bin_and_throw_trash": "office",
    "open_door_and_put_folder_on_the_desk": "office",
    "load_paper_to_printer": "office",
    "collect_folders_into_box": "office",
    "clean_up_desktop": "office",
    "load_water_bottle_onto_dispenser": "office",
    "heat_meal_box": "office",
    "make_coffee": "office",
    "pick_up_stapler_from_ground_and_put_on_desk": "office",
    "cut_vegetables": "restaurant",
    "flip_patty": "restaurant",
    "make_soup": "restaurant",
    "pour_wine_into_glass": "restaurant",
    "scoop_ice_into_shaker": "restaurant",
    "serve_dish": "restaurant",
    "shake_cocktail": "restaurant",
    "tap_beer": "restaurant",
    "wash_plate": "restaurant",
    "wipe_table": "restaurant",
    "clean_up_dog_poop": "house",
    "clean_up_cheese_before_robot_vacuum": "house",
    "make_chocolate_toast": "house",
    "wash_toilet": "house",
    "put_dirty_plates_into_dishwasher": "house",
    "put_pizza_from_refrigerator_to_oven": "house",
    "collect_toys_from_ground_to_box": "house",
    "insert_flower_into_vase": "house",
    "open_car_trunk_and_unload_bags": "house",
    "put_shoes_onto_shelf": "house",
    "catch_falling_box_from_shelf": "warehouse",
    "flatten_carton_into_bin": "warehouse",
    "kick_box_into_zone": "warehouse",
    "pick_parcel_from_conveyor": "warehouse",
    "pick_up_box_from_workstation_to_shelf": "warehouse",
    "pick_up_tool_from_table_to_box": "warehouse",
    "put_box_to_lower_level": "warehouse",
    "tape_up_box": "warehouse",
    "unload_cargo_from_truck": "warehouse",
    "weigh_parcel_and_put_onto_cart": "warehouse",
}


def scene_for(task: str | None) -> str:
    """The scene *task* is set in, or :data:`DEFAULT_SCENE` if it is not listed."""
    if not task:
        return DEFAULT_SCENE
    return TASK_SCENES.get(str(task).strip(), DEFAULT_SCENE)
