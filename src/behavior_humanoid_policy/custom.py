"""Actions returned by custom bhp-infer policies. Both hands use G1 actuator order."""
from typing import NamedTuple

import numpy as np


class SonicAction(NamedTuple):
    """A 64-value SONIC latent and 7 + 7 hand and 2 neck position targets."""

    latent: np.ndarray
    left_hand: np.ndarray
    right_hand: np.ndarray
    neck: np.ndarray


class JointTargets(NamedTuple):
    """G1 position targets in radians, 29 body, 7 + 7 hand and 2 neck values."""

    body: np.ndarray
    left_hand: np.ndarray
    right_hand: np.ndarray
    neck: np.ndarray
