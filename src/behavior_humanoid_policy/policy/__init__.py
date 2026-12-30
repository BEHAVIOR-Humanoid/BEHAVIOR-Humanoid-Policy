"""Training recipes, importable without any trainer."""

from __future__ import annotations

from . import act, diffusion, dreamzero, gr00t, pi05, psi0, xr1
from ._shared import SharedTrainingConfig, policy_cli_args


TRAINING_CONFIGS: dict[str, type[SharedTrainingConfig]] = {
    "diffusion": diffusion.TrainingConfig,
    "act": act.TrainingConfig,
    "pi05": pi05.TrainingConfig,
    "psi0": psi0.TrainingConfig,
    "gr00t": gr00t.TrainingConfig,
    "dreamzero": dreamzero.TrainingConfig,
    "xr1": xr1.TrainingConfig,
}

def training_config_type(policy_type: str) -> type[SharedTrainingConfig]:
    try:
        return TRAINING_CONFIGS[policy_type]
    except KeyError as error:
        supported = ", ".join(sorted(TRAINING_CONFIGS))
        raise ValueError(f"No training config for policy {policy_type!r}; choose one of: {supported}") from error


def get_training_config(policy_type: str) -> SharedTrainingConfig:
    return training_config_type(policy_type)()


def dataset_format(policy: str) -> str:
    """Conversion format for paths.dataset_dir. DreamZero consumes GR00T data."""
    recipe = training_config_type(policy)
    return recipe.DATASET_FLAVOR or recipe.TRAINER


def rollout_backend(name: str) -> str:
    """Resolve an explicit policy name to POLICY_BACKEND."""
    recipe = TRAINING_CONFIGS.get(name)
    if recipe is None:
        raise ValueError(f"unknown policy {name!r}")
    return recipe.TRAINER


def training_config_cli_args(policy_type: str) -> list[str]:
    return policy_cli_args(get_training_config(policy_type))


__all__ = [
    "TRAINING_CONFIGS",
    "SharedTrainingConfig",
    "act",
    "diffusion",
    "dreamzero",
    "gr00t",
    "pi05",
    "psi0",
    "xr1",
    "training_config_type",
    "get_training_config",
    "dataset_format",
    "rollout_backend",
    "training_config_cli_args",
]
