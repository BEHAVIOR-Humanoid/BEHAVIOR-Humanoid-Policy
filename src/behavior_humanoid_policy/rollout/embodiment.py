"""The BEHAVIOR humanoid evaluator and its policies share one state and action layout."""
from __future__ import annotations

import os
from typing import Any

EMBODIMENT_ENV = "BHP_ROLLOUT_EMBODIMENT"
DEFAULT_EMBODIMENT = "behavior_humanoid"
STATE_WIDTH, ACTION_WIDTH = 48, 80


def require_default(backend: str, environ=os.environ) -> None:
    """Reject unsupported robot overrides, including when a shim runs directly."""
    name = (environ.get(EMBODIMENT_ENV) or DEFAULT_EMBODIMENT).strip()
    if name != DEFAULT_EMBODIMENT:
        raise ValueError(f"{backend} rollouts require {DEFAULT_EMBODIMENT}, got {EMBODIMENT_ENV}={name!r}")


def check_checkpoint(state_width: int | None, action_width: int | None, checkpoint: Any) -> None:
    """Check declared widths before handing a checkpoint to the simulator."""
    if state_width not in (None, STATE_WIDTH) or action_width not in (None, ACTION_WIDTH):
        raise ValueError(f"{checkpoint} has state/action widths {state_width}/{action_width}, "
                         f"expected {STATE_WIDTH}/{ACTION_WIDTH} for {DEFAULT_EMBODIMENT}")
