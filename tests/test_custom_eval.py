from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from language_fixture import trial_env
from behavior_humanoid_policy.custom import JointTargets, SonicAction
from behavior_humanoid_policy.rollout.custom_eval import CustomRuntime
from behavior_humanoid_policy.rollout.settle import settle


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    def build(space):
        monkeypatch.setenv("POLICY_BACKEND", "custom")
        monkeypatch.setenv("BODY_CONTROL", space)
        monkeypatch.setenv("BHP_CUSTOM_FACTORY", "example_submission:load")
        if space == "sonic":
            (tmp_path / "dataset_fps.json").write_text('{"fps": 25}')
        load = Mock()
        monkeypatch.setitem(sys.modules, "example_submission", SimpleNamespace(load=load))
        policy = CustomRuntime(tmp_path)
        policy.load(device="cpu")
        load.assert_called_once_with(tmp_path, device="cpu")
        return policy, load.return_value
    return build


def images(policy):
    return {key: np.full((224, 224, 3), i + 1, np.uint8) for i, key in enumerate(policy.image_keys)}


def test_sonic_binds_this_trials_objects_and_preserves_action_order(runtime):
    policy, model = runtime("sonic")
    assert policy.hz == 25
    env = trial_env("pick_grocery_from_left_shelf_to_cart")
    data = np.arange(80, dtype=np.float32)
    model.step.return_value = SonicAction(*np.split(data, [64, 71, 78]))
    for seed, (asset, name) in enumerate([("bag_of_ground_coffee", "ground coffee"), ("box_of_penne_pasta", "penne pasta")]):
        env.loaded_objects = lambda: {f"{asset}_1": (0., 1., 2.)}
        policy.reset_trial(env, seed)
        model.reset.assert_called_with(seed=seed, activity=env.bhddl_activity)
        frames = images(policy)
        state = np.arange(48, dtype=np.float32)
        action, fresh = policy.select(frames, state)
        assert fresh and action.dtype == np.float32 and not np.shares_memory(action, data)
        np.testing.assert_array_equal(action, data)
        obs, = model.step.call_args.args
        assert set(obs) == {"instruction", "images", "state"}
        assert name in obs["instruction"] and "{" not in obs["instruction"]
        assert set(obs["images"]) == {"left", "wrist_left", "wrist_right"}
        assert not np.shares_memory(obs["state"], state)
        for camera, frame in obs["images"].items():
            source = frames[f"observation.images.{camera}"]
            np.testing.assert_array_equal(frame, source)
            assert not np.shares_memory(frame, source)
    env.loaded_objects = lambda: {}
    with pytest.raises(ValueError, match="invalid objects"):
        policy.reset_trial(env, 3)
    with pytest.raises(ValueError, match="reset_trial"):
        policy.select(frames, state)
    assert model.step.call_count == 2


@pytest.fixture
def sync():
    with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
        from test_simulator_contract import simulator_evaluator

    with simulator_evaluator() as evaluator:
        yield evaluator


def test_direct_feedback_and_settle_use_command_order(runtime, monkeypatch, sync):
    monkeypatch.setitem(sys.modules, "torch", None)
    policy, model = runtime("joint")
    assert policy.hz == 50
    state = {name: np.arange(width, dtype=float) + i * 100 for i, (name, width) in enumerate(sync.STATE_LAYOUT)}
    joints = np.arange(45)
    joints[22:29] = [33, 32, 31, 34, 35, 36, 37]
    joints[36:43] = [45, 46, 47, 50, 51, 48, 49]
    compiled = SimpleNamespace(actuator_trnid=joints[:, None],
                               jnt_dofadr=np.arange(52), jnt_qposadr=np.arange(52) + 1)
    env = SimpleNamespace(bhddl_activity="make_coffee", model=compiled, get_pos=lambda: state,
                          step=Mock(return_value=(False, {})))
    model.settle_target.side_effect = lambda obs: obs["body_pos"]
    model.step.side_effect = lambda obs: JointTargets(*(obs["proprio"][f"{key}_pos"]
                                                     for key in ("body", "left_hand", "right_hand", "neck")))
    policy.reset_trial(env, 42)
    assert settle(env, None, 2, body_target=policy.settle_target) == 2
    action, fresh = policy.select(images(policy), np.arange(48, dtype=np.float32), state)
    assert [call[0] for call in model.method_calls] == ["reset", "settle_target", "settle_target", "step"]
    obs, = model.step.call_args.args
    assert fresh and set(obs) == {"instruction", "images", "state", "proprio"}
    assert "portafilter" in obs["instruction"]
    assert set(obs["proprio"]) == set(state) - {"root_pos", "root_vel"}
    for feedback in (model.settle_target.call_args.args[0], obs["proprio"]):
        for key, value in feedback.items():
            assert value.dtype == np.float32 and not np.shares_memory(value, state[key])
        for key, order in (("left_hand", [2, 1, 0, 3, 4, 5, 6]), ("right_hand", [0, 1, 2, 5, 6, 3, 4])):
            for suffix in ("pos", "vel"):
                field = f"{key}_{suffix}"
                np.testing.assert_array_equal(feedback[field], state[field][order])
    for target, key in zip(action, ("body_pos", "left_hand_pos", "right_hand_pos", "neck_pos")):
        np.testing.assert_array_equal(target, obs["proprio"][key])
        assert not np.shares_memory(target, obs["proprio"][key])
    env.bhddl_activity = "unknown"
    with pytest.raises(ValueError):
        policy.reset_trial(env, 43)
    with pytest.raises(ValueError, match="reset_trial"):
        policy.settle_target(state)
    assert model.settle_target.call_count == 2
    env.bhddl_activity = "make_coffee"
    policy.reset_trial(env, 44)
    model.settle_target.side_effect = lambda obs: np.zeros((1, 29))
    with pytest.raises(ValueError, match="settle_target"):
        policy.settle_target(state)


@pytest.mark.parametrize("bad", [
    np.zeros(80), JointTargets(np.zeros(29), np.zeros(7), np.zeros(7), np.zeros(2)),
    SonicAction(np.zeros((1, 64)), np.zeros(7), np.zeros(7), np.zeros(2)),
    SonicAction(np.zeros(64), np.full(7, np.nan), np.zeros(7), np.zeros(2)),
    SonicAction(np.zeros(64), np.zeros(7), np.zeros(7), [1e100, 0]),
    SonicAction(np.zeros(64), np.zeros(7), np.zeros(7), ["1", "2"]),
])
def test_bad_return_fails_before_step(runtime, bad):
    policy, model = runtime("sonic")
    policy.reset_trial(SimpleNamespace(bhddl_activity="make_coffee"), 7)
    model.step.return_value = bad
    with pytest.raises((TypeError, ValueError)):
        policy.select(images(policy), np.zeros(48, np.float32))
