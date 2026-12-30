from __future__ import annotations

from importlib.resources import files
import json
import os

from .._yaml import load_yaml


STEP_OPTIONS = {
    "act": {"action_steps": "ACT_N_ACTION_STEPS"},
    "diffusion": {"action_steps": "DIFFUSION_N_ACTION_STEPS", "inference_steps": "DIFFUSION_INFERENCE_STEPS"},
    "pi05": {"action_steps": "PI05_N_ACTION_STEPS", "inference_steps": "PI05_INFERENCE_STEPS"},
    "gr00t": {"action_steps": "GR00T_EXEC_HORIZON"},
    "xr1": {"action_steps": "XR1_ACTION_STEPS"},
    "dreamzero": {"action_steps": "DREAMZERO_ACTION_STEPS"},
    "psi0": {"action_steps": "PSI0_ACTION_STEPS", "inference_steps": "PSI0_INFERENCE_STEPS"},
}


def step_override(name: str | None, key: str, value: int) -> tuple[str, str]:
    if key not in STEP_OPTIONS.get(name, {}):
        raise ValueError(f"{key} requires a compatible --policy")
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return STEP_OPTIONS[name][key], str(value)


def policy_steps(policies: dict, name: str | None) -> dict:
    if not isinstance(policies, dict):
        raise ValueError("policies must be a mapping")
    for model, settings in policies.items():
        if model not in STEP_OPTIONS or not isinstance(settings, dict):
            raise ValueError(f"invalid rollout settings for policy {model!r}")
        for key, value in settings.items():
            step_override(model, key, value)
    return policies.get(name, {})


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate key in deploy.yml")
    return result


def deploy_defaults() -> dict:
    path = files(__package__).joinpath("deploy.yml")
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except json.JSONDecodeError:
        data = load_yaml(path)
    if not isinstance(data, dict) or data.keys() - {"renderer"} != {"seed", "n_tries", "policies"}:
        raise ValueError(f"{path}: expected seed, n_tries and policies")
    if data.setdefault("renderer", "isaac") != "isaac":
        raise ValueError(f"{path}: renderer must be isaac")
    if type(data["seed"]) is not int or type(data["n_tries"]) is not int or data["n_tries"] < 1:
        raise ValueError(f"{path}: invalid seed or n_tries")
    policy_steps(data["policies"], None)
    return data


def rollout_steps(name: str, limit: int | None = None, *, key="action_steps", optional=False, env=None) -> int | None:
    variable = STEP_OPTIONS[name][key]
    raw = (os.environ if env is None else env).get(variable, "").strip()
    if limit is not None and limit < 1:
        raise ValueError(f"{name} needs a positive step limit")
    if not raw:
        default = deploy_defaults()["policies"].get(name, {}).get(key)
        if default is None:
            if optional:
                return None
            raise ValueError(f"deploy.yml: missing {key} for {name}")
        return min(default, limit) if limit is not None else default
    if not raw.isdecimal() or int(raw) < 1 or (limit is not None and int(raw) > limit):
        expected = f"1..{limit}" if limit is not None else "a positive integer"
        raise ValueError(f"{variable} must be {expected}, got {raw!r}")
    return int(raw)
