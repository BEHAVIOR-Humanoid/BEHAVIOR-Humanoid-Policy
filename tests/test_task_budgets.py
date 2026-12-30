"""A tick is one 50 Hz control step. The table is five times each task's measured mean
episode duration, converted to control ticks and rounded up to 100 ticks.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.language.stage_language import DEFAULT_CATALOG_ROOT  # noqa: E402
from behavior_humanoid_policy.rollout.task_budgets import TASK_MAX_TICKS, max_ticks_for  # noqa: E402

#: The fixed limit every rollout used before the measured budgets.
OLD_FIXED_MAX_TICKS = 2000

#: Mean teleoperation duration in 50 Hz control ticks for the tasks that keep an earlier
#: evaluation limit. Kept here so the checked-in limits remain derivable.
MEASURED_MEAN_TICKS = {
    "checkout_grocery_at_checkout_counter": 836.4,
    "clean_up_desktop": 1834.4,
    "collect_folders_into_box": 2368.6,
    "mop_supermarket_floor": 892.2,
    "pick_grocery_from_right_shelf_to_cart": 1312.4,
    "pick_produce_from_shelf_to_bucket": 1278.4,
    "step_on_trash_bin_and_throw_trash": 1945.0,
}

#: Mean teleoperation duration in seconds (every episode recorded at 50 fps).
UPDATED_MEAN_SECONDS = {
    "load_grocery_from_storage_to_freezer_shelf": 103.0113,
    "pick_grocery_from_refrigerator_high_level_to_cart": 47.9714,
    "pick_grocery_from_refrigerator_low_level_to_cart": 53.0786,
    "heat_meal_box": 125.2410,
    "load_paper_to_printer": 47.1872,
    "load_produce_from_cold_storage_to_shelf": 163.6466,
    "load_water_bottle_onto_dispenser": 32.7362,
    "pick_grocery_from_left_shelf_to_cart": 29.4154,
    "checkout_grocery_at_self_checkout_counter": 24.9709,
    "make_coffee": 155.7196,
    "open_door_and_put_folder_on_the_desk": 55.6543,
    "pick_up_stapler_from_ground_and_put_on_desk": 36.1977,
    "pour_trash_from_trash_bin_into_trash_cart": 154.6647,
    "cut_vegetables": 80.6352,
    "flip_patty": 29.3192,
    "make_soup": 78.1678,
    "pour_wine_into_glass": 39.3777,
    "scoop_ice_into_shaker": 36.8101,
    "serve_dish": 28.3924,
    "shake_cocktail": 87.9399,
    "tap_beer": 28.9308,
    "wash_plate": 25.8762,
    "wipe_table": 10.6170,
    "clean_up_dog_poop": 77.1320,
    "clean_up_cheese_before_robot_vacuum": 39.6182,
    "make_chocolate_toast": 172.7050,
    "wash_toilet": 18.4569,
    "put_dirty_plates_into_dishwasher": 134.3659,
    "put_pizza_from_refrigerator_to_oven": 134.0888,
    "catch_falling_box_from_shelf": 15.6743,
    "flatten_carton_into_bin": 135.3429,
    "kick_box_into_zone": 9.1413,
    "pick_parcel_from_conveyor": 23.1764,
    "pick_up_box_from_workstation_to_shelf": 18.9441,
    "pick_up_tool_from_table_to_box": 27.4420,
    "put_box_to_lower_level": 19.8845,
    "tape_up_box": 89.7633,
    "unload_cargo_from_truck": 106.8601,
    "weigh_parcel_and_put_onto_cart": 50.1953,
    "collect_toys_from_ground_to_box": 99.2457,
    "insert_flower_into_vase": 38.7033,
    "open_car_trunk_and_unload_bags": 45.2163,
    "put_shoes_onto_shelf": 56.9042,
}


class TableTest(unittest.TestCase):
    def test_saved_budgets_round_up_to_100_without_shortening_five_times_mean(self) -> None:
        self.assertEqual(set(TASK_MAX_TICKS),
                         set(MEASURED_MEAN_TICKS) | set(UPDATED_MEAN_SECONDS))
        for task, mean in MEASURED_MEAN_TICKS.items():
            with self.subTest(task=task):
                ticks = max_ticks_for(task)
                self.assertEqual(ticks, math.ceil(5 * mean / 100) * 100)

    def test_new_tasks_get_five_times_collection_duration_rounded_up_to_100(self) -> None:
        for task, seconds in UPDATED_MEAN_SECONDS.items():
            with self.subTest(task=task):
                ticks = max_ticks_for(task)
                self.assertEqual(ticks, math.ceil(5 * seconds * 50 / 100) * 100)

    def test_the_long_tasks_get_more_than_the_old_fixed_default(self) -> None:
        """The bug this table exists to fix.

        2000 was below the MEAN demo length for both pick_grocery_from_refrigerator
        tasks, so a rollout there was cut off before the median human demo would have
        finished -- it could only succeed on the shortest episodes, and a 0/20 measured
        the budget rather than the policy.
        """
        for task in ("pick_grocery_from_refrigerator_low_level_to_cart",
                     "pick_grocery_from_refrigerator_high_level_to_cart"):
            with self.subTest(task=task):
                self.assertGreater(UPDATED_MEAN_SECONDS[task] * 50, OLD_FIXED_MAX_TICKS)
                self.assertGreater(TASK_MAX_TICKS[task], 5 * OLD_FIXED_MAX_TICKS)

    def test_every_catalog_task_has_a_measured_budget_above_the_old_default(self) -> None:
        catalog = {path.parent.name for path in DEFAULT_CATALOG_ROOT.glob("*/language.json")}
        self.assertEqual(len(catalog), 50)
        self.assertEqual(set(TASK_MAX_TICKS), catalog)
        for task in catalog:
            with self.subTest(task=task):
                self.assertGreater(max_ticks_for(task), OLD_FIXED_MAX_TICKS)

    def test_no_budget_is_below_its_own_mean(self) -> None:
        """Whatever else changes, a rollout must outlast the average demonstration."""
        means = dict(MEASURED_MEAN_TICKS)
        means.update({task: seconds * 50 for task, seconds in UPDATED_MEAN_SECONDS.items()})
        for task, mean in means.items():
            with self.subTest(task=task):
                self.assertGreater(TASK_MAX_TICKS[task], mean)


class LookupTest(unittest.TestCase):
    def test_trash_task_uses_rounded_evaluation_budget(self) -> None:
        self.assertEqual(max_ticks_for("step_on_trash_bin_and_throw_trash"), 9800)

    def test_known_task(self) -> None:
        self.assertEqual(max_ticks_for("checkout_grocery_at_checkout_counter"), 4200)
        self.assertEqual(max_ticks_for("pick_grocery_from_refrigerator_low_level_to_cart"), 13300)

    def test_unknown_task_needs_an_explicit_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "pass --max-ticks explicitly"):
            max_ticks_for("a_task_nobody_has_recorded")

    def test_missing_activity(self) -> None:
        for activity in (None, "", "  "):
            with self.subTest(activity=activity), self.assertRaises(ValueError):
                max_ticks_for(activity)

    def test_warehouse_catch_budget(self) -> None:
        self.assertEqual(max_ticks_for("catch_falling_box_from_shelf"), 4000)

    def test_surrounding_whitespace(self) -> None:
        self.assertEqual(max_ticks_for("  mop_supermarket_floor  "), 4500)


if __name__ == "__main__":
    unittest.main()
