"""Use a running ZMQ policy server as a custom policy or controller."""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path

import numpy as np

from ..custom import JointTargets, SonicAction
from ..rollout.settle import settle_ticks
from .client import RemotePolicyClient


class _RemotePolicy:
    def __init__(self, client: RemotePolicyClient, action_type: type[SonicAction] | type[JointTargets]):
        self.client = client
        self.action_type = action_type
        self.rows: deque[np.ndarray] = deque()

    def reset(self, *, seed, activity) -> None:
        self.rows.clear()
        self.client.reset()

    def step(self, obs) -> SonicAction | JointTargets:
        if not self.rows:
            chunk = self.client.act(
                obs["images"], obs["state"], obs["instruction"], proprio=obs.get("proprio")
            )
            self.rows.extend(chunk)
        # Both formats end with the left hand, right hand and neck (7, 7, 2).
        return self.action_type(*np.split(self.rows.popleft(), [-16, -9, -2]))

    def settle_target(self, proprio) -> np.ndarray:
        return self.client.settle_target(proprio)

    def close(self) -> None:
        self.rows.clear()
        self.client.close()


def load(checkpoint: Path, *, device: str) -> _RemotePolicy:
    """Check the server's action contract before the first trial."""
    endpoint = os.environ.get("BHP_REMOTE_ENDPOINT", "").strip()
    if not endpoint:
        raise ValueError("BHP_REMOTE_ENDPOINT is required for serving.remote:load")
    mode = os.environ.get("BODY_CONTROL", "sonic")
    if mode == "sonic":
        action_type, width = SonicAction, 80
    elif mode == "joint":
        action_type, width = JointTargets, 45
    else:
        raise ValueError(f"BODY_CONTROL must be sonic or joint, got {mode!r}")

    client = RemotePolicyClient(endpoint)
    try:
        hello = client.ping()
        space = str(hello.get("action_space", "sonic")).strip().lower()
        if space == "joint_targets":
            space = "joint"
        if space != mode:
            raise ValueError(f"Server action_space={space!r} conflicts with BODY_CONTROL={mode}")
        state = hello.get("state_shape")
        if state not in ([48], (48,)):
            raise ValueError(f"Expected state_shape (48,), got {state!r}")
        shape = hello.get("action_shape")
        if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                or type(shape[0]) is not int or shape[0] < 1 or shape[1] != width):
            raise ValueError(f"Expected action_shape (K, {width}) with K > 0, got {shape!r}")
        if mode == "joint" and settle_ticks() and hello.get("supports_settle_target") is not True:
            raise ValueError("Joint warmup requires a server with backend.settle_target(proprio). "
                             "Set BHP_SETTLE_TICKS=0 to skip warmup.")
        client.action_shape = tuple(shape)
        return _RemotePolicy(client, action_type)
    except Exception:
        client.close()
        raise
