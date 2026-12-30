"""Apply LeRobot rollout settings and supply language to pi0.5."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path

from ..policy._eval_shim import RuntimePlan, run_isaac
from ..policy._inference import rollout_steps
from .embodiment import check_checkpoint, require_default
from ..language.rollout import task_instruction
from ..language.stage_language import StageLanguageError


def apply_action_steps(policy, config) -> None:
    """Apply rollout overrides without changing the model's prediction horizon."""
    name = config.type
    if name == "diffusion":
        # Diffusion's predicted trajectory starts at the oldest observation.
        limit = config.horizon - config.n_obs_steps + 1
    elif name in ("act", "pi05"):
        limit = config.chunk_size
    else:
        return

    steps = rollout_steps(name, limit, optional=name != "pi05")
    if name == "act" and steps not in (None, 1) and config.temporal_ensemble_coeff is not None:
        raise ValueError("ACT temporal ensembling requires ACT_N_ACTION_STEPS=1")

    if name != "act":
        max_steps = config.num_train_timesteps if name == "diffusion" else None
        denoising = rollout_steps(name, max_steps, key="inference_steps", optional=True)
        if denoising is not None:
            config.num_inference_steps = policy.config.num_inference_steps = denoising
            if name == "diffusion":
                # LeRobot copies this value when constructing the sampler.
                policy.diffusion.num_inference_steps = denoising
            print(f"[{name}] denoising for {denoising} steps per chunk", flush=True)

    if steps is not None:
        config.n_action_steps = policy.config.n_action_steps = steps
        policy.reset()
        print(f"[{name}] executing {steps} of {limit} available actions per chunk", flush=True)


def checkpoint_widths(model_dir) -> tuple[int | None, int | None]:
    """The state and action widths a LeRobot checkpoint's ``config.json`` declares (None: not
    declared, or no readable config.json)."""
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return None, None
    if not isinstance(config, dict):
        return None, None

    def width(features, key: str) -> int | None:
        feature = features.get(key) if isinstance(features, dict) else None
        shape = feature.get("shape") if isinstance(feature, dict) else None
        ok = isinstance(shape, list) and len(shape) == 1 and isinstance(shape[0], int)
        return shape[0] if ok and not isinstance(shape[0], bool) else None

    return (width(config.get("input_features"), "observation.state"),
            width(config.get("output_features"), "action"))


def runtime_factory(checkpoint: Path) -> RuntimePlan:
    require_default("lerobot")
    from behavior_humanoid.rollout.policy_eval_sync import (
        LeRobotRuntime, infer_checkpoint_hz, resolve_checkpoint_dir,
    )

    model_dir = resolve_checkpoint_dir(checkpoint)
    check_checkpoint(*checkpoint_widths(model_dir), model_dir)

    class LanguageRuntime(LeRobotRuntime):
        def __init__(self, model_dir, device):
            super().__init__(model_dir, device)
            apply_action_steps(self.policy, self.config)
            if self.config.type != "pi05":
                return
            self.prompt = None
            predict = self.predict_action

            def predict_with_language(*args, **kwargs):
                kwargs["task"] = self.prompt
                return predict(*args, **kwargs)

            self.predict_action = predict_with_language

        def reset(self):
            self.prompt = None
            super().reset()

        def reset_trial(self, env, seed):
            self.reset()
            if self.config.type == "pi05":
                self.prompt = task_instruction(env)

        def select(self, image, state):
            if self.config.type == "pi05" and self.prompt is None:
                raise StageLanguageError("Call reset_trial with the current task before selecting actions")
            return super().select(image, state)

    return RuntimePlan(model_dir, infer_checkpoint_hz(model_dir), partial(LanguageRuntime, model_dir))


def main(argv: list[str] | None = None) -> int:
    return run_isaac(__spec__.name, argv)


if __name__ == "__main__":
    raise SystemExit(main())
