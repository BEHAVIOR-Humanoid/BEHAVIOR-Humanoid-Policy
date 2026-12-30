import json
import sys
import types
import unittest
from unittest.mock import Mock

import numpy as np
import pytest

from language_fixture import trial_env
from behavior_humanoid_policy.language.rollout import goal_map, task_instruction, unify_goal
from behavior_humanoid_policy.language.stage_language import DEFAULT_CATALOG_ROOT, StageLanguageError, load_catalog


def renamed_goal(goal, mapping):
    return [renamed_goal(g, mapping) for g in goal] if isinstance(goal, list) else mapping.get(goal, goal)


def parsed_problem(goal, definition=1):
    """TaskEnv._conditions (bhddl.activity.Conditions) of a problem whose goal is ``goal``, a
    catalog's goal_expression: one top-level expression, or an ``and`` of several."""
    top = goal[1:] if goal[0] == 'and' else [goal]
    return types.SimpleNamespace(goal_conditions=top, definition=definition)


class GoalUnificationTests(unittest.TestCase):
    def test_literal_equality_is_the_identity_map(self):
        for path in sorted(DEFAULT_CATALOG_ROOT.glob('*/language.json')):
            goal = json.loads(path.read_text())['goal_expression']
            mapping = unify_goal(goal, json.loads(json.dumps(goal)))
            self.assertTrue(mapping and all(a == b for a, b in mapping.items()), path.parent.name)

    def test_object_symbols_rename_one_to_one(self):
        goal = ['seq', ['grab', 'cart.n.01_1'], ['inside', 'grocery.n.01_1', 'cart.n.01_1'],
                ['forall', ['?x', '-', 'grocery.n.01'], ['ontop', '?x', 'table.n.01_1']]]
        live = renamed_goal(goal, {'grocery.n.01_1': 'hld_grocery.n.01_1', 'grocery.n.01': 'hld_grocery.n.01'})
        self.assertEqual(unify_goal(goal, live), {'cart.n.01_1': 'cart.n.01_1', 'grocery.n.01_1': 'hld_grocery.n.01_1',
                                                  'grocery.n.01': 'hld_grocery.n.01', 'table.n.01_1': 'table.n.01_1'})
        cases = {
            # Another tree: one term more, or a list for a token.
            'terms against': ['seq', ['grab', 'cart.n.01_1'], ['inside', 'grocery.n.01_1', 'cart.n.01_1', 'x.n.01_1'], goal[3]],
            'against': ['seq', 'cart.n.01_1', goal[2], goal[3]],
            # Another predicate, variable or other non-object token.
            '"inside" against "ontop"': ['seq', goal[1], ['ontop', 'grocery.n.01_1', 'cart.n.01_1'], goal[3]],
            r'"\?x" against "\?y"': ['seq', goal[1], goal[2], ['forall', ['?y', '-', 'grocery.n.01'], ['ontop', '?x', 'table.n.01_1']]],
            # An object where the catalog has none.
            r'"grocery.n.01_1" against "\?x"': ['seq', goal[1], ['inside', '?x', 'cart.n.01_1'], goal[3]],
            # One catalog symbol for two live ones.
            'stands for hld_cart.n.01_1 elsewhere, here for cart.n.01_1': renamed_goal(
                goal[:2], {'cart.n.01_1': 'hld_cart.n.01_1'}) + goal[2:],
            # Two catalog symbols for one live one: not one to one.
            'both stand for cart.n.01_1': renamed_goal(goal, {'grocery.n.01_1': 'cart.n.01_1'}),
        }
        for message, other in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(StageLanguageError, message):
                    unify_goal(goal, other)

    def test_a_quantifier_variable_is_never_an_object_symbol(self):
        from behavior_humanoid_policy.language.rollout import is_object_symbol
        self.assertTrue(is_object_symbol('grocery.n.01_1') and is_object_symbol('hld_grocery.n.01'))
        self.assertFalse(is_object_symbol('?grocery.n.01'))
        goal = ['forall', ['?grocery.n.01', '-', 'grocery.n.01'], ['inside', '?grocery.n.01', 'bag.n.01_1']]
        # The variable must match as written; its type may be renamed like any object symbol.
        live = ['forall', ['?grocery.n.01', '-', 'hld_grocery.n.01'], ['inside', '?grocery.n.01', 'bag.n.01_1']]
        self.assertEqual(unify_goal(goal, live), {'grocery.n.01': 'hld_grocery.n.01', 'bag.n.01_1': 'bag.n.01_1'})
        renamed_variable = ['forall', ['?hld_grocery.n.01', '-', 'hld_grocery.n.01'],
                            ['inside', '?hld_grocery.n.01', 'bag.n.01_1']]
        with self.assertRaisesRegex(StageLanguageError, r'"\?grocery.n.01" against "\?hld_grocery.n.01"'):
            unify_goal(goal, renamed_variable)

    def test_the_live_problem_is_read_from_the_simulator(self):
        catalog = load_catalog(DEFAULT_CATALOG_ROOT, 'pick_grocery_from_left_shelf_to_cart')
        rename = {'packaged_good.n.01_1': 'hld_packaged_good.n.01_1'}
        env = types.SimpleNamespace(_conditions=parsed_problem(renamed_goal(catalog['goal_expression'], rename)))
        self.assertEqual({a: b for a, b in goal_map(env, catalog).items() if a != b}, rename)
        # Nothing to compare: no parsed problem, or a catalog without its goal.
        self.assertIsNone(goal_map(types.SimpleNamespace(), catalog))
        self.assertIsNone(goal_map(env, {k: v for k, v in catalog.items() if k != 'goal_expression'}))
        env._conditions = parsed_problem(catalog['goal_expression'][:-1])
        with self.assertRaisesRegex(StageLanguageError, r"goal \(BHDDL problem 1\) differs .* beyond renaming"):
            goal_map(env, catalog)


COCKTAIL = "shake_cocktail"
DRINKS = ("bottle_of_vodka_1", "bottle_of_gin_2", "highball_glass_1")
TRASH = "step_on_trash_bin_and_throw_trash"
PRODUCE = "load_produce_from_cold_storage_to_shelf"


def test_roles_are_filled_by_display_name_without_positions_or_load_order():
    env = trial_env(COCKTAIL)
    bodies = {key: object() for key in DRINKS}
    env.loaded_objects = lambda: bodies
    expected = ("Pour the bottle of gin and the bottle of vodka into the cocktail shaker, put on the lid, "
                "shake, remove the lid, pour the cocktail into the highball glass, and put the shaker "
                "on the bar counter.")
    assert task_instruction(env) == expected
    bodies = dict(reversed(bodies.items()))
    assert task_instruction(env) == expected
    bodies = {"bottle_of_gin_1": None, "bottle_of_vodka_2": None, "highball_glass_1": None}
    assert task_instruction(env) == expected
    text = task_instruction(trial_env(TRASH, "paper_ball_1", "fast_food_cup_2"))
    assert text.startswith("Pick up the McDonald's cup and the paper ball,")
    repeated = task_instruction(trial_env(TRASH, "paper_ball_1", "paper_ball_2"))
    assert "the paper ball and the paper ball" in repeated


def test_generic_terms_require_valid_mixed_groups():
    assert "pour the produce onto" in task_instruction(trial_env(PRODUCE, "apple_1", "tomato_2"))
    assert "pour the apple onto" in task_instruction(trial_env(PRODUCE, "apple_1", "apple_2"))
    soup = ("box_of_chicken_broth_1", "onion_aa_1", "onion_ab_1", "cucumber_ba_1", "cucumber_bb_1")
    assert "pot with the vegetables," in task_instruction(trial_env("make_soup", *soup))
    for env in (trial_env(PRODUCE), trial_env(PRODUCE, "apple_1", "tomato_3"),
                trial_env(PRODUCE, "apple_1", "tomato_1"), trial_env("make_soup", *soup[:-1])):
        with pytest.raises(StageLanguageError):
            task_instruction(env)


def test_missing_problem_wrong_goal_and_legacy_body_names_cannot_supply_language():
    env = trial_env(COCKTAIL, *DRINKS)
    env._conditions.goal_conditions[0][0] = "different"
    with pytest.raises(StageLanguageError, match="goal"):
        task_instruction(env)
    del env._conditions
    with pytest.raises(StageLanguageError, match="goal"):
        task_instruction(env)
    for wrong in (types.SimpleNamespace(), types.SimpleNamespace(bhddl_activity="unknown_task"),
                  trial_env("pick_grocery_from_left_shelf_to_cart", "bagged_food_114_1")):
        with pytest.raises(StageLanguageError):
            task_instruction(wrong)
    env = trial_env(COCKTAIL)
    env.loaded_objects = lambda: None
    with pytest.raises(StageLanguageError, match="loaded body names"):
        task_instruction(env)
    del env.loaded_objects
    with pytest.raises(StageLanguageError, match="loaded_objects"):
        task_instruction(env)


def test_xr1_rebinds_once_after_each_reset_and_invalidates_actions_on_failure(tmp_path, monkeypatch):
    from behavior_humanoid_policy.policy.xr1 import eval_adapter

    (tmp_path / "training_stage_language.json").write_text("{")
    client = Mock()
    client.ping.return_value = dict(backend="xr1", state_shape=[48], action_shape=[30, 80], image_shape=[224, 224, 3])
    client.act.side_effect = [np.full((30, 80), k, np.float32) for k in range(3)]
    inference = types.SimpleNamespace(split_policy_action=lambda values: values)
    monkeypatch.setitem(sys.modules, "behavior_humanoid.rollout.policy_inference", inference)
    monkeypatch.setitem(sys.modules, "behavior_humanoid_policy.serving.client",
                        types.SimpleNamespace(RemotePolicyClient=Mock(return_value=client)))
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setattr(eval_adapter, "checkpoint_dir", lambda checkpoint: checkpoint)
    monkeypatch.setenv("XR1_PROMPT", "untrusted")
    monkeypatch.setenv("XR1_ACTION_STEPS", "2")
    monkeypatch.setenv("XR1_ENDPOINT", "mock")
    runtime = eval_adapter.Xr1Runtime(tmp_path, "cpu")
    obs = np.zeros((224, 224, 3), np.uint8), np.zeros(48, np.float32)
    with pytest.raises(StageLanguageError, match="reset_trial"):
        runtime.select(*obs)
    env = trial_env(COCKTAIL, *DRINKS)
    env.loaded_objects = Mock(wraps=env.loaded_objects)
    runtime.reset_trial(env, 1)
    assert "the bottle of gin and the bottle of vodka" in runtime.prompt
    env.loaded_objects.side_effect = AssertionError("read objects mid-trial")
    assert runtime.select(*obs)[1]
    assert not runtime.select(*obs)[1]
    assert runtime.select(*obs)[1]
    env.loaded_objects.assert_called_once()
    assert [call.args[2] for call in client.act.call_args_list] == [runtime.prompt] * 2
    for failed in (trial_env(COCKTAIL, *DRINKS[:-1]), types.SimpleNamespace(bhddl_activity="unknown_task")):
        with pytest.raises(StageLanguageError):
            runtime.reset_trial(failed, 2)
        assert runtime.prompt is None
        with pytest.raises(StageLanguageError, match="reset_trial"):
            runtime.select(*obs)
        assert client.act.call_count == 2
    runtime.reset_trial(trial_env(TRASH, "paper_ball_1", "fast_food_cup_2"), 3)
    values, fresh = runtime.select(*obs)
    assert fresh and (values == 2).all()
    assert client.act.call_args.args[2].startswith("Pick up the McDonald's cup and the paper ball")
    assert client.reset.call_count == 4
