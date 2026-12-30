"""Run this file with the trainer's own interpreter (including each torchrun worker).
Hooks are process-local and are never serialized into inference processors/models.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import inspect
import math
import os
from pathlib import Path
import runpy
import sys
from typing import Mapping


DEFAULT_STATE_NOISE = 0.05


def state_noise_std(env: Mapping[str, str]) -> float:
    """Standard deviation in normalized state units; zero disables augmentation."""
    value = float(env.get("BHP_STATE_NOISE", str(DEFAULT_STATE_NOISE)))
    if not math.isfinite(value) or value < 0:
        raise ValueError("BHP_STATE_NOISE must be finite and nonnegative")
    return value


def noisy_state(state, std: float):
    import torch

    if std == 0:
        return state
    # Float32 sampling avoids low-precision RNG artifacts; preserve the input dtype.
    noise = torch.randn_like(state, dtype=torch.float32) * std
    return (state.float() + noise).to(dtype=state.dtype)


def install_lerobot_noise(trainer, std: float) -> None:
    """Augment after normalization, before pi05 turns state into prompt tokens.

    The same preprocessor is used for periodic rollout evaluation. Suspend its hook
    explicitly during evaluation: policy.training alone is insufficient because the
    next training batch is preprocessed BEFORE update_policy calls policy.train().
    """
    if std == 0:
        return
    from lerobot.processor import NormalizerProcessorStep
    from lerobot.types import TransitionKey
    from lerobot.utils.constants import OBS_STATE

    enabled = True
    make_processors = trainer.make_pre_post_processors
    evaluate = trainer.eval_policy_all

    @wraps(make_processors)
    def make_with_hook(*args, **kwargs):
        pre, post = make_processors(*args, **kwargs)
        indices = [i for i, step in enumerate(pre.steps) if isinstance(step, NormalizerProcessorStep)]
        if len(indices) != 1:
            raise RuntimeError("State noise requires exactly one LeRobot normalizer")

        def augment(index, transition):
            if enabled and index == indices[0]:
                observation = dict(transition[TransitionKey.OBSERVATION])
                observation[OBS_STATE] = noisy_state(observation[OBS_STATE], std)
                transition[TransitionKey.OBSERVATION] = observation

        pre.register_after_step_hook(augment)
        return pre, post

    @wraps(evaluate)
    def evaluate_clean(*args, **kwargs):
        nonlocal enabled
        previous, enabled = enabled, False
        try:
            return evaluate(*args, **kwargs)
        finally:
            enabled = previous

    trainer.make_pre_post_processors = make_with_hook
    trainer.eval_policy_all = evaluate_clean


def allow_new_wandb_run_on_resume() -> None:
    """Let a resume into a new run directory start its own wandb run.

    LeRobot passes wandb.init(resume="must") whenever cfg.resume is set, which only
    continues a run that already exists; train gives each resumed run a fresh
    id, so wandb refuses it. "allow" continues the run if it exists, otherwise creates it.
    """
    import wandb

    init = wandb.init

    @wraps(init)
    def init_allowing_new(*args, **kwargs):
        if kwargs.get("resume") == "must":
            kwargs["resume"] = "allow"
        return init(*args, **kwargs)

    wandb.init = init_allowing_new


@contextmanager
def lerobot_wrist_views():
    """Filter in memory before LeRobot builds temporal queries, decoders and policy inputs."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    from behavior_humanoid_policy.data.schema import WRIST_IMAGE_KEYS, require_wrist_views

    load = LeRobotDatasetMetadata._load_metadata

    @wraps(load)
    def load_training_metadata(meta):
        load(meta)
        features = meta.features
        require_wrist_views(features)
        cameras = meta.camera_keys
        selected = {key: spec for key, spec in features.items() if key not in cameras}
        selected.update((key, features[key]) for key in WRIST_IMAGE_KEYS)
        meta.info["features"] = selected
        if meta.stats is not None:
            for key in cameras:
                if key not in WRIST_IMAGE_KEYS:
                    meta.stats.pop(key, None)

    LeRobotDatasetMetadata._load_metadata = load_training_metadata
    try:
        yield
    finally:
        LeRobotDatasetMetadata._load_metadata = load


def install_psi0_noise(model_type, std: float) -> None:
    """Psi0's forward receives normalized states from SonicActionStateTransform."""
    if std == 0:
        return
    forward = model_type.forward
    signature = inspect.signature(forward)
    if "states" not in signature.parameters:
        raise RuntimeError("Psi0Model.forward no longer accepts states; update the noise adapter")

    @wraps(forward)
    def forward_with_noise(self, *args, **kwargs):
        import torch

        if not self.training or not torch.is_grad_enabled():
            return forward(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.arguments["states"] = noisy_state(bound.arguments["states"], std)
        return forward(*bound.args, **bound.kwargs)

    model_type.forward = forward_with_noise


def install_dreamzero_noise(transform_type, std: float) -> None:
    """Add noise after DreamZero's StateActionTransform normalized the state."""
    if std == 0:
        return
    prepare = transform_type._prepare_state

    @wraps(prepare)
    def prepare_with_noise(self, data):
        state, state_mask, n_state_tokens = prepare(self, data)
        if not getattr(self, "training", False) or "state" not in data:
            return state, state_mask, n_state_tokens
        try:
            import torch

            if torch.is_tensor(state):
                noisy = noisy_state(state, std)
                state = torch.where(torch.as_tensor(state_mask, device=state.device), noisy, state)
            else:
                import numpy as np

                array = np.asarray(state)
                noise = np.random.normal(0.0, std, size=array.shape).astype(np.float32)
                state = np.where(state_mask, array.astype(np.float32) + noise, array).astype(array.dtype)
        except ImportError:  # pragma: no cover - DreamZero always has torch
            raise RuntimeError("DreamZero state noise requires numpy and torch")
        return state, state_mask, n_state_tokens

    transform_type._prepare_state = prepare_with_noise


def main() -> None:
    backend = sys.argv.pop(1)
    std = state_noise_std(os.environ)
    print(f"[bhp] {backend}: training state noise std={std} (normalized units)", flush=True)
    if backend == "lerobot":
        from lerobot.scripts import lerobot_train

        install_lerobot_noise(lerobot_train, std)
        # Running this file as a script imports sibling modules by their top-level names.
        if __package__:
            from . import ema, rate
        else:
            import ema
            import rate
        ema.install_from_env(lerobot_train, os.environ)
        rate.install_lerobot_dataset(lerobot_train)
        if "--resume=true" in sys.argv:
            allow_new_wandb_run_on_resume()
        with lerobot_wrist_views():
            lerobot_train.main()
    elif backend == "psi0":
        script = Path(sys.argv.pop(1)).resolve()
        # Match scripts/train.py's import path and load its environment before psi imports.
        sys.path.insert(0, str(script.parent))
        from dotenv import load_dotenv

        load_dotenv(script.parent.parent / ".env")
        from psi.models.psi0 import Psi0Model

        install_psi0_noise(Psi0Model, std)
        sys.argv[0] = str(script)
        runpy.run_path(str(script), run_name="__main__")
    elif backend == "dreamzero":
        script = Path(sys.argv.pop(1)).resolve()
        from dreamzero.groot.vla.model.dreamzero.transform.dreamzero_cotrain import DreamTransform

        install_dreamzero_noise(DreamTransform, std)
        sys.argv[0] = str(script)
        runpy.run_path(str(script), run_name="__main__")
    else:
        raise ValueError(f"Unknown training backend: {backend}")


if __name__ == "__main__":
    main()
