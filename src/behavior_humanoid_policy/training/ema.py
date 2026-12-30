"""Exponential moving average (EMA) of the policy weights, hooked into ``lerobot-train``.

LeRobot 0.5.1's training loop has no EMA. ``training/noise.py lerobot`` installs this one
around three functions of ``lerobot.scripts.lerobot_train`` when ``BHP_EMA=1`` (set by
``train.main`` from a recipe's ``ema*`` fields, ``policy/_shared.ema_env``):

* ``update_policy``: after each optimizer step the main process updates fp32 shadow
  weights of the unwrapped policy. DDP replicas are identical, so one copy is enough.
* ``save_checkpoint``: ``pretrained_model/`` gets the EMA weights (what inference, rollout
  and the Hugging Face push read); the raw weights and the EMA state go to
  ``training_state/`` for resume.
* ``load_training_state``: notes the checkpoint a resumed run continues, so the first
  update can restore the raw weights and the EMA from it.

The resume half (raw weights back into the policy) is installed whatever ``BHP_EMA`` is,
so an EMA checkpoint resumed without EMA still continues from its raw weights.

Checkpoint layout (``checkpoints/<step>/``) of an EMA run:

``pretrained_model/model.safetensors``
    EMA weights (cast to the parameter dtype); buffers are the live model's.
``training_state/raw_model.safetensors``
    The raw (optimized) weights and buffers, which a resume continues training from.
``training_state/ema_state.json``
    EMA step count, last decay and schedule.
``training_state/ema_shadow.safetensors``
    The fp32 shadow, only when some parameter is not fp32 (otherwise it equals
    ``pretrained_model/model.safetensors`` exactly, and resume reads it from there).

The schedule is Diffusion Policy's ``EMAModel`` (diffusion_policy/model/diffusion/
ema_model.py): before update ``k`` (0-based), ``s = max(0, k - update_after_step - 1)``,
decay ``0`` when ``s == 0``, else ``clamp(1 - (1 + s / inv_gamma) ** -power, min, max)``.
``power=None`` is a constant ``max`` decay from ``update_after_step`` on (openpi's EMA).
Parameters of BatchNorm modules, and frozen parameters, are copied, not averaged.

Runs in the trainer's own interpreter, so it imports nothing from this package.
"""

from __future__ import annotations

from functools import wraps
import gc
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

RAW_WEIGHTS = "raw_model.safetensors"
EMA_STATE = "ema_state.json"
EMA_SHADOW = "ema_shadow.safetensors"
#: Steps between ``[bhp] ema`` log lines; the decay also goes to wandb with each log.
LOG_EVERY = 1000


class EmaSettings:
    def __init__(self, *, max_decay: float = 0.9999, min_decay: float = 0.0, power: float | None = 0.75,
                 inv_gamma: float = 1.0, update_after_step: int = 0) -> None:
        if not 0 <= min_decay <= max_decay < 1:
            raise ValueError("EMA decays must satisfy 0 <= min_decay <= max_decay < 1")
        if power is not None and not (math.isfinite(power) and power > 0):
            raise ValueError("EMA power must be positive, or None for a constant decay")
        if not (math.isfinite(inv_gamma) and inv_gamma > 0):
            raise ValueError("EMA inv_gamma must be positive")
        if int(update_after_step) < 0:
            raise ValueError("EMA update_after_step cannot be negative")
        self.max_decay = float(max_decay)
        self.min_decay = float(min_decay)
        self.power = None if power is None else float(power)
        self.inv_gamma = float(inv_gamma)
        self.update_after_step = int(update_after_step)

    def as_dict(self) -> dict[str, Any]:
        return {"max_decay": self.max_decay, "min_decay": self.min_decay, "power": self.power,
                "inv_gamma": self.inv_gamma, "update_after_step": self.update_after_step}

    def decay(self, optimization_step: int) -> float:
        """The decay update number *optimization_step* (0-based) applies."""
        if self.power is None:
            return self.max_decay if optimization_step >= self.update_after_step else 0.0
        step = max(0, optimization_step - self.update_after_step - 1)
        if step <= 0:
            return 0.0
        value = 1 - (1 + step / self.inv_gamma) ** -self.power
        return max(self.min_decay, min(value, self.max_decay))


def settings_from_env(env: Mapping[str, str]) -> EmaSettings | None:
    """``BHP_EMA*`` -> settings, or None when EMA is off (``BHP_EMA`` unset or 0)."""
    if (env.get("BHP_EMA") or "0").strip().lower() in {"0", "false", "no", "off", ""}:
        return None
    power = (env.get("BHP_EMA_POWER") or "0.75").strip().lower()
    return EmaSettings(
        max_decay=float(env.get("BHP_EMA_MAX_DECAY") or 0.9999),
        min_decay=float(env.get("BHP_EMA_MIN_DECAY") or 0.0),
        power=None if power in {"none", "constant"} else float(power),
        inv_gamma=float(env.get("BHP_EMA_INV_GAMMA") or 1.0),
        update_after_step=int(env.get("BHP_EMA_UPDATE_AFTER_STEP") or 0),
    )


def _copied_names(model) -> set[str]:
    """Parameters copied rather than averaged: those of BatchNorm modules."""
    from torch.nn.modules.batchnorm import _BatchNorm

    names = set()
    for prefix, module in model.named_modules():
        if isinstance(module, _BatchNorm):
            names.update(f"{prefix}.{name}" if prefix else name
                         for name, _ in module.named_parameters(recurse=False))
    return names


class EMA:
    """fp32 shadow parameters of *model* (buffers are always the live model's)."""

    def __init__(self, model, settings: EmaSettings, *, shadow: Mapping[str, Any] | None = None,
                 optimization_step: int = 0) -> None:
        import torch

        self.settings = settings
        self.optimization_step = int(optimization_step)
        self.decay = 0.0
        self._copied = _copied_names(model)
        params = dict(model.named_parameters())
        if shadow is not None and set(shadow) != set(params):
            raise ValueError("EMA shadow does not match the model's parameters")
        source = shadow if shadow is not None else params
        with torch.no_grad():
            self.shadow = {name: source[name].detach().to(device=p.device, dtype=torch.float32, copy=True)
                           for name, p in params.items()}

    def step(self, model) -> float:
        import torch

        self.decay = decay = self.settings.decay(self.optimization_step)
        averaged_ema, averaged_new = [], []
        with torch.no_grad():
            for name, param in model.named_parameters():
                ema = self.shadow[name]
                if name in self._copied or not param.requires_grad or decay == 0.0:
                    ema.copy_(param.detach().to(dtype=ema.dtype))
                else:
                    averaged_ema.append(ema)
                    averaged_new.append(param.detach().to(dtype=ema.dtype))
            if averaged_ema:
                torch._foreach_mul_(averaged_ema, decay)
                torch._foreach_add_(averaged_ema, averaged_new, alpha=1 - decay)
        self.optimization_step += 1
        return decay

    def state(self) -> dict[str, Any]:
        return {"optimization_step": self.optimization_step, "decay": self.decay,
                "settings": self.settings.as_dict()}

    def swap_into(self, model) -> dict[str, Any]:
        """Put the EMA weights into *model*; returns what ``restore`` needs to undo it.

        An fp32 parameter trades storage with its shadow (no copy, no extra memory); any
        other parameter is cast from the shadow, its raw values kept on the CPU.
        """
        import torch

        backup = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                shadow = self.shadow[name]
                if shadow.dtype == param.dtype and shadow.device == param.device:
                    backup[name] = ("swapped", param.data)
                    param.data = shadow
                else:
                    backup[name] = ("copied", param.detach().to("cpu", copy=True))
                    param.copy_(shadow.to(dtype=param.dtype))
        return backup

    def restore(self, model, backup: Mapping[str, Any]) -> None:
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                how, raw = backup[name]
                if how == "swapped":
                    self.shadow[name] = param.data
                    param.data = raw
                else:
                    param.copy_(raw.to(device=param.device))


def save_ema_files(training_state: Path, model, ema: EMA | None) -> None:
    """The raw weights, plus the EMA state, into *training_state*; before LeRobot's own files."""
    import torch
    from safetensors.torch import save_file, save_model

    training_state.mkdir(parents=True, exist_ok=True)
    save_model(model, str(training_state / RAW_WEIGHTS))
    gc.collect()  # the serialized weights (one model's size in host RAM) before LeRobot's save
    if ema is None:
        return
    shadow = training_state / EMA_SHADOW
    if any(p.dtype != torch.float32 for p in model.parameters()):
        save_file({name: t.contiguous() for name, t in ema.shadow.items()}, str(shadow))
    elif shadow.exists():
        shadow.unlink()
    (training_state / EMA_STATE).write_text(json.dumps(ema.state(), indent=2) + "\n")


def restore_from_checkpoint(checkpoint: Path, model, settings: EmaSettings | None) -> EMA | None:
    """On resume: raw weights back into *model* (loaded from ``pretrained_model``) and the EMA.

    Must run before *model* is updated: when there is no separate shadow file, the shadow
    is what ``pretrained_model`` held, i.e. the parameters *model* was loaded with.
    """
    from safetensors.torch import load_file, load_model

    training_state = Path(checkpoint) / "training_state"
    raw, state = training_state / RAW_WEIGHTS, training_state / EMA_STATE
    ema = None
    if settings is not None:
        if state.is_file():
            if not raw.is_file():
                raise FileNotFoundError(f"{training_state} has {EMA_STATE} but no {RAW_WEIGHTS}; "
                                        "the checkpoint is incomplete")
            saved = json.loads(state.read_text())
            shadow_file = training_state / EMA_SHADOW
            shadow = (load_file(str(shadow_file)) if shadow_file.is_file()
                      else dict(model.named_parameters()))
            ema = EMA(model, settings, shadow=shadow, optimization_step=int(saved["optimization_step"]))
            ema.decay = float(saved.get("decay", 0.0))
            print(f"[bhp] ema: resumed at EMA step {ema.optimization_step} from {checkpoint}", flush=True)
        else:
            print(f"[bhp] ema: {checkpoint} has no EMA state (trained without EMA); "
                  "the EMA starts afresh from its weights", flush=True)
    if raw.is_file():
        # Straight onto the model's device: no host copy of the weights.
        load_model(model, str(raw), device=str(next(model.parameters()).device))
        print(f"[bhp] resumed the raw weights from {raw}", flush=True)
    return ema


def install_lerobot_ema(trainer, settings: EmaSettings | None, *, log_every: int = LOG_EVERY) -> None:
    """Wrap ``trainer`` (``lerobot.scripts.lerobot_train``); see the module docstring."""
    update = trainer.update_policy
    save = trainer.save_checkpoint
    load_state = trainer.load_training_state
    update_sig = inspect.signature(update)
    save_sig = inspect.signature(save)
    load_sig = inspect.signature(load_state)
    state: dict[str, Any] = {"resume_from": None, "started": False, "ema": None}

    @wraps(load_state)
    def load_state_noting_checkpoint(*args, **kwargs):
        state["resume_from"] = Path(load_sig.bind(*args, **kwargs).arguments["checkpoint_dir"])
        return load_state(*args, **kwargs)

    @wraps(update)
    def update_with_ema(*args, **kwargs):
        bound = update_sig.bind(*args, **kwargs).arguments
        accelerator = bound["accelerator"]
        main = accelerator.is_main_process
        model = accelerator.unwrap_model(bound["policy"])
        if not state["started"]:
            state["started"] = True
            # Every rank loads the raw weights; only the main process keeps the EMA.
            ema = None
            if state["resume_from"] is not None:
                ema = restore_from_checkpoint(state["resume_from"], model, settings if main else None)
            if main and settings is not None:
                if ema is None:
                    ema = EMA(model, settings)
                state["ema"] = ema
                print(f"[bhp] ema: on, {settings.as_dict()}; fp32 shadow of "
                      f"{sum(t.numel() for t in ema.shadow.values()):,} parameters", flush=True)
        tracker, output = update(*args, **kwargs)
        ema = state["ema"]
        if ema is not None:
            decay = ema.step(model)
            output = dict(output or {})
            output["ema_decay"] = decay
            if ema.optimization_step == 1 or ema.optimization_step % log_every == 0:
                print(f"[bhp] ema: step {ema.optimization_step} decay {decay:.6f}", flush=True)
        return tracker, output

    @wraps(save)
    def save_with_ema(*args, **kwargs):
        bound = save_sig.bind(*args, **kwargs).arguments
        model = bound["policy"]
        ema = state["ema"]
        if settings is None or ema is None:
            # EMA off: LeRobot's own checkpoint, raw weights in pretrained_model.
            return save(*args, **kwargs)
        save_ema_files(Path(bound["checkpoint_dir"]) / "training_state", model, ema)
        backup = ema.swap_into(model)
        try:
            result = save(*args, **kwargs)
        finally:
            ema.restore(model, backup)
        print(f"[bhp] ema: checkpoint {bound['checkpoint_dir']} holds EMA weights "
              f"(step {ema.optimization_step}, decay {ema.decay:.6f}); raw weights in "
              f"training_state/{RAW_WEIGHTS}", flush=True)
        return result

    trainer.load_training_state = load_state_noting_checkpoint
    trainer.update_policy = update_with_ema
    trainer.save_checkpoint = save_with_ema


def install_from_env(trainer, env: Mapping[str, str] = os.environ) -> EmaSettings | None:
    settings = settings_from_env(env)
    install_lerobot_ema(trainer, settings)
    return settings
