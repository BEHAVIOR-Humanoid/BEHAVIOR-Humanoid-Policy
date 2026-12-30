"""Run custom policies through a real v1 server without a simulator or GPU."""

from contextlib import closing, contextmanager
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import Mock

import numpy as np
import pytest

from shell_harness import ClusterHarness, REPO_ROOT
from behavior_humanoid_policy.custom import JointTargets, SonicAction
from behavior_humanoid_policy.rollout.settle import settle
from behavior_humanoid_policy.serving.client import RemotePolicyClient, RemotePolicyError
from behavior_humanoid_policy.serving.remote import load
from behavior_humanoid_policy.serving.server import serve

FACTORY = "behavior_humanoid_policy.serving.remote:load"


class Backend:
    backend_name = "test"
    image_keys = ("left", "wrist_left", "wrist_right")
    image_shape = (224, 224, 3)
    state_shape = (48,)
    action_shape = (4, 80)

    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def act(self, image, state, prompt, *, proprio=None):
        self.calls.append((image, state, prompt, proprio))
        return np.arange(np.prod(self.action_shape), dtype=np.float32).reshape(self.action_shape)

    def close(self):
        pass


@contextmanager
def running(backend, monkeypatch):
    with TemporaryDirectory() as folder:
        endpoint = f"ipc://{folder}/policy.sock"
        monkeypatch.setenv("BHP_REMOTE_ENDPOINT", endpoint)
        monkeypatch.setenv("BHP_REMOTE_TIMEOUT_S", "5")
        thread = Thread(target=serve, args=(backend, endpoint), daemon=True)
        thread.start()
        try:
            yield endpoint
        finally:
            RemotePolicyClient(endpoint).close(shutdown=True)
            thread.join(5)
            assert not thread.is_alive()


@pytest.mark.parametrize("space,width,kind", [("sonic", 80, SonicAction), ("joint", 45, JointTargets)])
def test_remote_chunk_and_reset(space, width, kind, monkeypatch, tmp_path):
    backend = Backend()
    backend.action_space = space
    backend.action_shape = (4, width)
    if space == "joint":
        backend.settle_target = Mock(side_effect=lambda q: q["body_pos"] + q["body_vel"])
    monkeypatch.delenv("BHP_SETTLE_TICKS", raising=False)
    monkeypatch.setenv("BODY_CONTROL", space)
    images = {key: np.full(backend.image_shape, i, np.uint8) for i, key in enumerate(backend.image_keys)}
    obs = dict(images=images, state=np.arange(48, dtype=np.float32), instruction="Make a cup of coffee.")
    with running(backend, monkeypatch):
        policy = load(tmp_path, device="cpu")
        try:
            policy.reset(seed=7, activity="make_coffee")
            if space == "joint":
                body = np.arange(29, dtype=np.float64)
                obs["proprio"] = {"body_pos": body}
                env = Mock()
                env.get_pos.side_effect = [{"body_pos": body, "body_vel": np.full(29, v)} for v in (1, -2)]
                env.step.return_value = (False, {})
                assert settle(env, None, 2, body_target=policy.settle_target) == 2
                assert backend.settle_target.call_count == 2 and not backend.calls
                for call, velocity in zip(env.step.call_args_list, (1, -2), strict=True):
                    target, left, right, neck = call.args
                    np.testing.assert_array_equal(target, body + velocity)
                    np.testing.assert_array_equal(np.concatenate((left, right, neck)), np.zeros(16))
            for i in range(4):
                action = policy.step(obs)
                assert type(action) is kind
                assert [field.shape for field in action] == [(width - 16,), (7,), (7,), (2,)]
                np.testing.assert_array_equal(np.concatenate(action), np.arange(i * width, (i + 1) * width))
            (frames, state, prompt, proprio), = backend.calls
            assert prompt == obs["instruction"]
            np.testing.assert_array_equal(state, obs["state"])
            for key in images:
                np.testing.assert_array_equal(frames[key], images[key])
            if space == "joint":
                np.testing.assert_array_equal(proprio["body_pos"], body)
            else:
                assert proprio is None
            policy.step(obs)
            assert len(backend.calls) == 2
            policy.reset(seed=8, activity="make_coffee")
            np.testing.assert_array_equal(np.concatenate(policy.step(obs)), np.arange(width))
            assert backend.resets == 2 and len(backend.calls) == 3
        finally:
            policy.close()
        with pytest.raises(RemotePolicyError, match="closed"):
            policy.step(obs)


def test_joint_requires_settle_target_only_when_settling(tmp_path, monkeypatch):
    backend = Backend()
    backend.action_space = "joint"
    backend.action_shape = (4, 45)
    monkeypatch.setenv("BODY_CONTROL", "joint")
    monkeypatch.delenv("BHP_SETTLE_TICKS", raising=False)
    with running(backend, monkeypatch) as endpoint:
        with pytest.raises(ValueError, match="settle_target"):
            load(tmp_path, device="cpu")
        assert not backend.resets and not backend.calls
        monkeypatch.setenv("BHP_SETTLE_TICKS", "0")
        with closing(load(tmp_path, device="cpu")) as policy:
            policy.reset(seed=0, activity="make_coffee")
            assert isinstance(policy.step(dict(images={}, state=np.zeros(48), instruction="Make coffee.")), JointTargets)
        with RemotePolicyClient(endpoint) as client, pytest.raises(RemotePolicyError, match="unknown"):
            client.settle_target({"body_pos": np.zeros(29)})


def test_settle_requires_proprio(monkeypatch):
    backend = Backend()
    backend.settle_target = Mock()
    with running(backend, monkeypatch) as endpoint, RemotePolicyClient(endpoint) as client:
        for payload in ({}, {"proprio": []}):
            with pytest.raises(RemotePolicyError, match="proprio"):
                client.request("settle_target", **payload)
        backend.settle_target.assert_not_called()


@pytest.mark.parametrize("bad", [
    np.zeros((1, 29)), np.full(29, np.nan), np.full(29, 1e39), ["1"] * 29, [True] * 29,
    object(), RuntimeError("controller fault"),
])
def test_invalid_remote_settle_target(bad, tmp_path, monkeypatch):
    backend = Backend()
    backend.action_space = "joint"
    backend.action_shape = (4, 45)
    backend.settle_target = Mock(side_effect=[bad])
    monkeypatch.setenv("BODY_CONTROL", "joint")
    with running(backend, monkeypatch), closing(load(tmp_path, device="cpu")) as policy:
        with pytest.raises(RemotePolicyError):
            policy.settle_target({"body_pos": np.arange(29)})
        policy.reset(seed=7, activity="make_coffee")
        assert backend.resets == 1


def test_joint_targets_without_model_dependencies(monkeypatch):
    backend = Backend()
    backend.action_space = "joint_targets"
    backend.settle_target = lambda q: q["body_pos"] + 1
    backend.action_shape = (4, 45)
    monkeypatch.setenv("BODY_CONTROL", "joint")
    with running(backend, monkeypatch):
        subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path
import numpy as np
from behavior_humanoid_policy.serving.remote import load

policy = load(Path.cwd(), device="cpu")
policy.reset(seed=0, activity="make_coffee")
proprio = {"body_pos": np.zeros(29)}
target = policy.settle_target(proprio)
assert target.dtype == np.float32
np.testing.assert_array_equal(target, np.ones(29))
policy.step(dict(images={}, state=np.zeros(48), instruction="Make coffee.", proprio=proprio))
policy.close()
assert not {"torch", "onnxruntime", "behavior_humanoid.sonic"}.intersection(sys.modules)
"""], cwd=REPO_ROOT / "src", check=True, timeout=30)


def test_three_argument_backend_ignores_proprio(monkeypatch):
    class Legacy(Backend):
        def act(self, image, state, prompt):
            return super().act(image, state, prompt)

    backend = Legacy()
    with running(backend, monkeypatch) as endpoint:
        with RemotePolicyClient(endpoint, action_shape=backend.action_shape) as client:
            assert client.ping()["action_space"] == "sonic"
            client.act({}, np.zeros(48), "Make coffee.", proprio={"body_pos": np.zeros(29)})
            assert len(backend.calls) == 1


@pytest.mark.parametrize("field,value", [
    ("action_space", "joint"), ("action_shape", (4, 45)), ("action_shape", (0, 80)),
    ("action_shape", (80,)), ("state_shape", (47,)),
])
def test_mismatched_server_fails_at_load(field, value, tmp_path, monkeypatch):
    backend = Backend()
    setattr(backend, field, value)
    monkeypatch.setenv("BODY_CONTROL", "sonic")
    with running(backend, monkeypatch), pytest.raises(ValueError, match=field):
        load(tmp_path, device="cpu")
    assert not backend.calls


def test_missing_endpoint(monkeypatch, tmp_path):
    monkeypatch.delenv("BHP_REMOTE_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="BHP_REMOTE_ENDPOINT"):
        load(tmp_path, device="cpu")


@pytest.fixture
def preview(tmp_path):
    harness = ClusterHarness(tmp_path)
    env = harness.env(BH_REPO_ROOT=str(harness.bh_repo), ISAAC_PYTHON=sys.executable,
                      PYTHONPATH=str(harness.repo / "src"), BHP_REMOTE_ENDPOINT="invalid://offline")

    def invoke(*args):
        return subprocess.run([sys.executable, "-B", "-S", "-m", "behavior_humanoid_policy.infer",
                               *args, "--activity", "make_coffee", "--dry-run"],
                              env=env, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    return invoke


@pytest.mark.parametrize("selector,mode", [("--policy", "sonic"), ("--controller", "joint")])
def test_remote_dry_run_without_checkpoint(preview, tmp_path, selector, mode):
    out = tmp_path / "new run"
    result = preview(selector, FACTORY, "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert f"BODY_CONTROL={mode}\n" in result.stdout
    assert f"BHP_CUSTOM_FACTORY={FACTORY}\n" in result.stdout
    argv = shlex.split(result.stdout.split("COMMAND=")[1].splitlines()[0])
    assert argv[argv.index("--checkpoint") + 1] == argv[argv.index("--out") + 1] == str(out)
    assert argv[argv.index("--max-ticks") + 1] == "39000"
    assert ("--decoder" in argv) == (mode == "sonic")
    assert not out.exists()


def test_local_factory_can_run_without_checkpoint_in_parallel(preview):
    result = preview("--policy", "example:load", "--out", "run", "--workers", "2")
    assert result.returncode == 0, result.stderr
    assert "ROLLOUT_WORKERS=2" in result.stdout


def test_custom_cli_errors(preview, tmp_path):
    for factory in ("example:load", FACTORY):
        missing = preview("--policy", factory)
        assert missing.returncode == 2 and "--out" in missing.stderr and "--checkpoint" in missing.stderr
    workers = preview("--controller", FACTORY, "--out", "run", "--n-tries", "1", "--workers", "2")
    assert workers.returncode == 2 and "--workers 1" in workers.stderr
    explicit = preview("--policy", "example:load", "--checkpoint", str(tmp_path), "--out", "run")
    assert explicit.returncode == 2 and "dataset_fps.json" in explicit.stderr
