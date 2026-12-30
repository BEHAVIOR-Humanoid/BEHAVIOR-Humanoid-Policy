"""Training-loop configuration shared by all LeRobot policy families."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar, Mapping

from ..data.schema import read_info, task_roots
from ._recipe import Recipe
from .checkpoints import CheckpointLayout


def cli_value(value: Any) -> str:
    """Serialize a Python config value in the format expected by Draccus."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, tuple):
        return json.dumps(list(value), separators=(",", ":"))
    return str(value)


@dataclass(frozen=True)
class SharedTrainingConfig:
    """Top-level ``lerobot-train`` settings shared by every policy."""

    #: Which trainer consumes this recipe's argv. "lerobot" recipes are serialized into
    #: a ``lerobot-train`` command by ``train.build_train_command``; anything else
    #: owns its whole argv through ``build_command`` (see ``policy/psi0/train_adapter.py``). Tests gate
    #: the lerobot-specific command invariants on this rather than on a name blocklist.
    TRAINER: ClassVar[str] = "lerobot"
    BATCH_IS_GLOBAL: ClassVar[bool] = False
    RESUME_FLAG: ClassVar[str] = "--resume_from"
    NPROC_ENV: ClassVar[str | None] = None
    DATASET_FLAVOR: ClassVar[str | None] = None
    CHECKPOINTS: ClassVar[CheckpointLayout] = CheckpointLayout("", ("checkpoints/",))

    #: Shared field name -> top-level flag. A name absent from the mapping falls back to
    #: ``--<name>``; a name mapped to ``None`` is never emitted, which is how a recipe
    #: declares that its trainer has no equivalent knob.
    SHARED_FLAGS: ClassVar[Mapping[str, str | None]] = {
        "wandb_enable": "--wandb.enable",
        "wandb_project": "--wandb.project",
        "wandb_mode": "--wandb.mode",
        "wandb_disable_artifact": "--wandb.disable_artifact",
    }

    RECIPE: ClassVar[Recipe]
    seed: int
    cudnn_deterministic: bool
    num_workers: int
    batch_size: int
    steps: int
    epochs: float | None
    resume_from: str | None
    eval_freq: int
    log_freq: int
    tolerance_s: float
    save_checkpoint: bool
    save_freq: int
    use_policy_training_preset: bool
    wandb_disable_artifact: bool
    wandb_enable: bool
    wandb_project: str
    wandb_mode: str | None

    #: Recipe fields counted in optimizer steps that must equal ``steps`` (pi0.5's cosine
    #: decay length). When ``epochs`` derives the steps, these are set to the same value.
    STEP_LINKED_FIELDS: ClassVar[tuple[str, ...]] = ()

    #: Whether ``resume_from`` works: None means LeRobot recipes only (lerobot-train resumes
    #: them). Another trainer opts in with True and its own ``resume_args``/``prepare_resume``.
    RESUMABLE: ClassVar[bool | None] = None

    #: Checkpoints saved across one run. The launcher sets the save interval to
    #: ceil(steps / this); every trainer also saves at its final step.
    CHECKPOINTS_PER_RUN: ClassVar[int] = 5

    @classmethod
    def defaults_for(cls, *, multitask: bool) -> "SharedTrainingConfig":
        recipe = cls.RECIPE.values
        values = {name: recipe["training"][name] for name in recipe["constructor"]}
        if multitask:
            values.update(recipe["multitask"])
        return cls(**values)

    @classmethod
    def for_dataset(cls, dataset_root: Path | None) -> "SharedTrainingConfig":
        return cls.defaults_for(multitask=dataset_root is not None and dataset_is_multitask(dataset_root))

    @classmethod
    def fixed_save_freq(cls, dataset_root: Path | None) -> int | None:
        """Merged datasets may pin an interval instead of saving a fifth of the run."""
        save_freq = cls.RECIPE.values["multitask"].get("save_freq")
        if save_freq is None or dataset_root is None or not dataset_is_multitask(dataset_root):
            return None
        return int(save_freq)

    @classmethod
    def mixed_precision(cls, command: list[str]) -> str:
        """Accelerate's mixed-precision mode for this recipe's final ``command`` (LeRobot
        recipes): ``"no"``, or ``"bf16"`` for autocast over fp32 weights (pi0.5)."""
        return "no"

    @classmethod
    def supports_resume(cls) -> bool:
        return cls.TRAINER == "lerobot" if cls.RESUMABLE is None else bool(cls.RESUMABLE)

    @classmethod
    def resume_args(cls, checkpoint: str) -> list[str]:
        """Trainer arguments that continue ``checkpoint`` (a non-LeRobot recipe's ``resume_from``)."""
        return []

    @classmethod
    def prepare_resume(cls, checkpoint: Path, output_dir: Path, job_name: str, command: list[str]) -> None:
        """Run just before launch: check ``checkpoint`` fits ``command`` and stage it where the trainer looks."""
        return None

    def launch_gpus(self, explicit: int | None = None) -> int:
        value = explicit
        if value is None and self.NPROC_ENV and (raw := os.environ.get(self.NPROC_ENV)):
            try:
                value = int(raw)
            except ValueError as error:
                raise ValueError(f"{self.NPROC_ENV} must be a positive integer") from error
        if value is None:
            value = self.num_gpus
        if value < 1:
            raise ValueError("The training GPU count must be positive")
        return value

    def effective_batch(self) -> int:
        """Samples per optimizer step across all workers."""
        batch = self.batch_size if self.BATCH_IS_GLOBAL else self.batch_size * self.num_gpus
        return batch * getattr(self, "gradient_accumulation_steps", 1)

    @classmethod
    def training_frames(cls, dataset_root: Path) -> int:
        """Frames one epoch covers: ``total_frames`` of the dataset the trainer reads."""
        return dataset_total_frames(dataset_root)

    def steps_for_epochs(self, frames: int) -> int:
        """``ceil(epochs x frames / effective batch)``: optimizer updates for ``epochs`` passes,
        rounded up to whole thousands (``round_up_to_thousands``)."""
        if self.epochs is None:
            raise ValueError("steps_for_epochs needs epochs")
        return round_up_to_thousands(max(1, math.ceil(self.epochs * int(frames) / self.effective_batch())))

    @classmethod
    def flag_for(cls, name: str) -> str | None:
        """The flag this recipe emits for field *name*; ``None`` when its trainer has none."""
        for item in fields(cls):
            if item.name != name:
                continue
            if name in {shared.name for shared in fields(SharedTrainingConfig)}:
                return cls.SHARED_FLAGS.get(name, f"--{name}")
            return item.metadata.get("flag", f"--policy.{name}")
        raise KeyError(name)

    def with_arg_overrides(self, args: list[str], *, only: set[str] | None = None) -> "SharedTrainingConfig":
        """This config with the scalar values that *args* overrides, last occurrence winning.

        Used to size an ``epochs`` run from the batch, GPU and accumulation values the
        trainer will actually see. Booleans, tuples and ``None`` defaults are left alone:
        their spelling varies by trainer, and none of them changes the step count.
        With an explicit set of launch fields, reject malformed values before submission.
        """
        changes: dict[str, Any] = {}
        for item in fields(self):
            if not item.init or (only is not None and item.name not in only):
                continue
            current = getattr(self, item.name)
            if isinstance(current, bool) or not isinstance(current, (int, float, str)):
                continue
            flag = type(self).flag_for(item.name)
            raw = arg_value(args, flag) if flag else None
            if raw is None:
                if only is not None and flag and has_flag(args, flag):
                    raise ValueError(f"{flag} needs a value")
                continue
            try:
                changes[item.name] = type(current)(raw)
            except ValueError as error:
                if only is not None:
                    raise ValueError(f"Invalid value for {flag}: {raw!r}") from error
        return replace(self, **changes)

    @classmethod
    def launcher_flags(cls) -> tuple[str, ...]:
        """The flags of this recipe's ``launcher_flag`` fields, which the trainer never sees."""
        return tuple(item.metadata["flag"] for item in fields(cls) if item.metadata.get("launcher"))

    def with_launcher_args(self, args: list[str]) -> tuple["SharedTrainingConfig", list[str]]:
        """This config with the ``launcher_flag`` fields *args* sets, and *args* without them.

        The last occurrence wins, as for every other override. A recipe whose launcher fields
        imply trainer arguments rewrites the returned arguments in its own override.
        """
        args = list(args)
        changes: dict[str, Any] = {}
        for item in fields(self):
            if not item.metadata.get("launcher"):
                continue
            flag = item.metadata["flag"]
            if not has_flag(args, flag):
                continue
            raw = arg_value(args, flag)
            if raw is None:
                raise ValueError(f"{flag} needs a value")
            current = getattr(self, item.name)
            if isinstance(current, bool):
                changes[item.name] = raw.strip().lower() in {"1", "true", "yes"}
            else:
                changes[item.name] = raw if current is None else type(current)(raw)
            args = without_flag(args, flag)
        return (replace(self, **changes) if changes else self), args

    def validate(self) -> None:
        # A shared field a recipe's trainer has no knob for is redeclared as None (see
        # SHARED_FLAGS) and is not emitted, so there is nothing to range-check.
        for name in ("steps", "batch_size", "log_freq", "save_freq"):
            value = getattr(self, name)
            if value is None:
                continue
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.epochs is not None and not (math.isfinite(float(self.epochs)) and float(self.epochs) > 0):
            raise ValueError("epochs must be a positive number")
        if self.num_workers is not None and self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if self.eval_freq is not None and self.eval_freq < 0:
            raise ValueError("eval_freq cannot be negative")
        if self.tolerance_s is not None and self.tolerance_s <= 0:
            raise ValueError("tolerance_s must be positive")
        if self.wandb_mode not in {None, "online", "offline", "disabled"}:
            raise ValueError("wandb_mode must be None, online, offline, or disabled")
        if self.resume_from is not None:
            if not type(self).supports_resume():
                raise ValueError(f"resume_from is not supported by the {type(self).TRAINER} trainer")
            if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(self.resume_from)) or "/../" in f"{self.resume_from}/":
                raise ValueError("resume_from must be an absolute checkpoint directory path")

    def for_command(self, extra_args: list[str], command: list[str]) -> "SharedTrainingConfig":
        if self.TRAINER != "lerobot":
            return self
        config, _ = self.with_launcher_args(extra_args)
        return config.with_arg_overrides(command)

    def prepare_command(self, command: list[str], output_dir: Path) -> list[str]:
        return command

    def prepare_run(self, dataset_root: Path, run_dir: Path, command: list[str], *,
                    resuming: bool) -> dict[str, str]:
        env = self.run_env(os.environ)
        if self.NPROC_ENV:
            env[self.NPROC_ENV] = str(self.num_gpus)
        if self.TRAINER == "lerobot":
            env["ACCELERATE_MIXED_PRECISION"] = self.mixed_precision(command)
            env.update(ema_env(self))
        return env

    def preflight(self, dataset_root: Path) -> None:
        """Policy-specific environment checks, run just before lerobot-train launches.

        The default is a no-op: most policies fail loudly on their own. Override it
        where a policy's own failure mode is silent or badly misreported. Not called
        for ``--dry-run``, so printing the command stays possible on a machine that
        cannot actually train.
        """
        return None

    @classmethod
    def finalize_args(cls, pairs: list[str]) -> list[str]:
        """Last chance to leave strict ``(flag, value)`` pair form.

        The default is identity: draccus takes two tokens for every flag, so lerobot
        recipes never need this. A recipe whose trainer wants 1-token booleans or
        n-token tuples rewrites them here, driven by its own field metadata. It runs
        over recipe pairs only -- user ``extra_args`` are appended untouched.
        """
        return pairs

    @classmethod
    def run_cwd(cls, output_dir: Path) -> Path:
        """Working directory for the training subprocess."""
        return Path(output_dir).parent

    @classmethod
    def run_env(cls, env: Mapping[str, str]) -> dict[str, str]:
        """Keep Transformers model artifacts out of W&B, while preserving metric logging."""
        from ..training.wandb_logging import logging_env
        return logging_env(env)

    def cli_args(self) -> list[str]:
        self.validate()
        args: list[str] = []
        for item in fields(SharedTrainingConfig):
            value = getattr(self, item.name)
            if value is None:
                continue
            flag = type(self).SHARED_FLAGS.get(item.name, f"--{item.name}")
            if flag is None:
                continue
            args.extend([flag, cli_value(value)])
        return args


def launcher_only() -> Any:
    """A recipe field with no trainer flag (``metadata={"flag": None}``)."""
    return field(metadata={"flag": None})


def launcher_flag(flag: str) -> Any:
    """A recipe field the launcher reads from the command line, like ``--epochs``.

    It is overridden the way every recipe field is, by its flag in the run's extra arguments
    (``bhp-train ... -- <flag> <value>`` or ``BHP_EXTRA_ARGV``), but the
    launcher consumes it (``SharedTrainingConfig.with_launcher_args``) and never passes it to
    the trainer: the recipe turns it into the trainer flags it implies.
    """
    return field(metadata={"flag": flag, "launcher": True})


def has_flag(args: list[str], flag: str) -> bool:
    """True when *args* gives *flag* in any form ``arg_value`` reads."""
    key = flag.removeprefix("--")
    return any(
        token == flag or token.startswith(flag + "=") or token.lstrip("+").startswith(key + "=")
        for token in args
    )


def without_flag(args: list[str], flag: str) -> list[str]:
    """*args* minus every ``flag value`` pair and ``flag=value`` / Hydra ``key=value`` token."""
    key = flag.removeprefix("--")
    out: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == flag:
            has_value = index + 1 < len(args) and not args[index + 1].startswith("--")
            index += 2 if has_value else 1
            continue
        if not (token.startswith(flag + "=") or token.lstrip("+").startswith(key + "=")):
            out.append(token)
        index += 1
    return out


def validate_ema(config: SharedTrainingConfig) -> None:
    if not getattr(config, "ema", False):
        return
    if not 0 <= config.ema_min_decay <= config.ema_max_decay < 1:
        raise ValueError("ema decays must satisfy 0 <= ema_min_decay <= ema_max_decay < 1")
    if config.ema_power is not None and not (math.isfinite(config.ema_power) and config.ema_power > 0):
        raise ValueError("ema_power must be positive, or None for a constant decay")
    if not (math.isfinite(config.ema_inv_gamma) and config.ema_inv_gamma > 0):
        raise ValueError("ema_inv_gamma must be positive")
    if config.ema_update_after_step < 0:
        raise ValueError("ema_update_after_step cannot be negative")


def ema_env(config: SharedTrainingConfig) -> dict[str, str]:
    """``BHP_EMA*`` for the trainer (``training.ema.settings_from_env``); ``BHP_EMA=0`` when off."""
    if not getattr(config, "ema", False):
        return {"BHP_EMA": "0"}
    validate_ema(config)
    return {
        "BHP_EMA": "1",
        "BHP_EMA_MAX_DECAY": repr(float(config.ema_max_decay)),
        "BHP_EMA_MIN_DECAY": repr(float(config.ema_min_decay)),
        "BHP_EMA_POWER": "none" if config.ema_power is None else repr(float(config.ema_power)),
        "BHP_EMA_INV_GAMMA": repr(float(config.ema_inv_gamma)),
        "BHP_EMA_UPDATE_AFTER_STEP": str(int(config.ema_update_after_step)),
    }


def round_up_to_thousands(steps: int) -> int:
    """*steps* rounded up to a multiple of 1000 (from 1000 on), so step counts and checkpoints
    read in whole k steps (50k, 100k, ... 494k); smaller counts are kept as they are."""
    steps = int(steps)
    return steps if steps < 1000 else -(-steps // 1000) * 1000


def dataset_is_multitask(dataset_root: Path) -> bool:
    activities: set[str] = set()
    for task in task_roots(Path(dataset_root)):
        activities.update(_activities(task))
        if len(activities) > 1:
            return True
    return False


def _activities(root: Path) -> set[str]:
    """Read just episode instructions for sizing, including during Slurm submission."""
    manifest = root / "conversion_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        return {str(e["activity"]) for e in data.get("episodes") or [] if e.get("activity")}
    if not (root / "meta/episodes").is_dir():
        return set()
    import pyarrow.parquet as pq
    from ..language.stage_language import activities_for

    texts = (text for path in sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))
             for row in pq.read_table(path, columns=["tasks"])["tasks"].to_pylist() for text in row)
    return set(activities_for(texts).values())


def dataset_total_frames(dataset_root: Path) -> int:
    tasks = task_roots(Path(dataset_root))
    if not tasks:
        raise FileNotFoundError(f"No meta/info.json under {dataset_root}; cannot size training in epochs")
    total = 0
    for task in tasks:
        frames = read_info(task).get("total_frames")
        if type(frames) is not int or frames < 1:
            raise ValueError(f"{task}/meta/info.json has no positive total_frames; cannot size training in epochs")
        total += frames
    return total


def arg_value(args: list[str], flag: str) -> str | None:
    """The last value *args* gives *flag*: ``--flag v``, ``--flag=v`` or Hydra ``flag=v``."""
    key = flag.removeprefix("--")
    value = None
    for index, token in enumerate(args):
        if token == flag:
            if index + 1 < len(args) and not args[index + 1].startswith("--"):
                value = args[index + 1]
        elif token.startswith(flag + "="):
            value = token[len(flag) + 1 :]
        elif token.lstrip("+").startswith(key + "="):
            value = token.lstrip("+")[len(key) + 1 :]
    return value


def policy_cli_args(config: SharedTrainingConfig) -> list[str]:
    """Serialize shared fields as top-level flags and added fields as policy flags."""
    config.validate()
    shared_names = {item.name for item in fields(SharedTrainingConfig)}
    args = SharedTrainingConfig.cli_args(config)
    for item in fields(config):
        if item.name in shared_names:
            continue
        value = getattr(config, item.name)
        if value is None:
            continue
        flag = item.metadata.get("flag", f"--policy.{item.name}")
        if flag is None:
            continue
        args.extend([flag, cli_value(value)])
    return args
