from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import numpy as np

from ..checkpoint.run_layout import custom_identity
from ..custom import JointTargets, SonicAction
from ..policy._eval_shim import RuntimePlan
from ..language.rollout import task_instruction
from ..language.stage_language import StageLanguageError


def _vector(name, value, size):
    values = np.asarray(value)
    if values.shape != (size,) or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real vector of shape ({size},), got {values.shape} {values.dtype}")
    with np.errstate(over="ignore"):
        result = values.astype(np.float32, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite float32 values")
    return result


def _proprio(state, hand_indices):
    result = {name: np.array(state[name], dtype=np.float32, copy=True)
              for name in ("body_pos", "body_vel", "neck_pos", "neck_vel", "root_rot", "root_ang_vel")}
    for hand, indices in hand_indices.items():
        for field in (f"{hand}_pos", f"{hand}_vel"):
            result[field] = np.asarray(state[field], dtype=np.float32)[indices]
    return result


class CustomRuntime:

    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint
        self.prompt = None
        identity = custom_identity(checkpoint, os.environ)
        if identity is None:
            raise ValueError("Use bhp-infer --policy module:load or --controller module:load")
        self.factory = identity["factory"]
        self.direct = identity["space"] == "joint"
        self.hz = identity["hz"]
        self.image_keys = tuple("observation.images." + camera for camera in identity["cameras"])
        self.description = f"{self.factory} ({identity['space']})"

    def load(self, *, device: str):
        module, name = self.factory.split(":")
        load = getattr(importlib.import_module(module), name)
        self.policy = load(self.checkpoint, device=device)
        self.torch = sys.modules.get("torch")
        required = ("reset", "step", "settle_target") if self.direct else ("reset", "step")
        for method in required:
            if not callable(getattr(self.policy, method, None)):
                raise TypeError(f"{self.factory} must return an object with a {method} method")
        if self.direct:
            self.settle_target = self._settle_target
        return self

    def reset_trial(self, env, seed):
        self.prompt = None
        if self.direct:
            from behavior_humanoid.g1 import hand_command_indices
            self.hand_indices = hand_command_indices(env.model)
        text = task_instruction(env)
        self.policy.reset(seed=seed, activity=env.bhddl_activity)
        self.prompt = text

    def _settle_target(self, state):
        if self.prompt is None:
            raise StageLanguageError("Call reset_trial with the current task before settling")
        body = self.policy.settle_target(_proprio(state, self.hand_indices))
        return _vector("settle_target", body, 29)

    def select(self, image, state, robot_state=None):
        if self.prompt is None:
            raise StageLanguageError("Call reset_trial with the current task before selecting actions")
        images = {key.rsplit(".", 1)[1]: image[key].copy() for key in self.image_keys}
        obs = {"images": images, "state": state.copy(), "instruction": self.prompt}
        if self.direct:
            obs["proprio"] = _proprio(robot_state, self.hand_indices)
        action = self.policy.step(obs)
        expected = JointTargets if self.direct else SonicAction
        if type(action) is not expected:
            raise TypeError(f"{self.factory}.step must return {expected.__name__}, got {type(action).__name__}")
        widths = (29 if self.direct else 64, 7, 7, 2)
        fields = tuple(_vector(key, value, n) for key, value, n in zip(expected._fields, action, widths))
        return (fields if self.direct else np.concatenate(fields)), True


def runtime_factory(checkpoint: Path) -> RuntimePlan:
    actor = CustomRuntime(checkpoint.expanduser().resolve())
    return RuntimePlan(actor.checkpoint, actor.hz, actor.load, direct=actor.direct)
