"""Xiaomi-Robotics-1 fine-tuning on packed G1 SONIC demonstrations."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import ClassVar

from ...paths import REPO_ROOT, SRC_ROOT
from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig
from ..checkpoints import HF_PREFIX, CheckpointLayout
from ...data.schema import WRIST_IMAGE_KEYS, dimensions, require_wrist_views

UPSTREAM_COMMIT = "0dd7aef8dc87296246aae812a1f59ccb708e5546"
FORMAT = "bhp-xr1-v1"
ROLLOUT_FILES = ("xr1_checkpoint.json", "model_states.pt", "run_config.json", "stats.json",
                 "processor/config.json", "processor/tokenizer.json")
STATE_DIM, ACTION_DIM, HORIZON, FPS = 48, 80, 30, 50


def xr1_root() -> Path:
    return Path(
        os.environ.get(
            "XR1_ROOT", str(REPO_ROOT.parent / "Xiaomi-Robotics-1")
        )
    ).expanduser()


def xr1_python() -> Path:
    return Path(
        os.environ.get("XR1_PYTHON", str(xr1_root() / ".venv/bin/python"))
    ).expanduser()


def xr1_home() -> Path:
    if override := os.environ.get("XR1_HOME"):
        return Path(override).expanduser()
    if data := os.environ.get("DATA_ROOT"):
        shared = Path(data).expanduser() / "xr1_home"
        if (shared / "assets.json").is_file():
            return shared
    return REPO_ROOT / "checkpoints/xr1"


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"xr1: cannot read {path}: {error}") from error


def check_dataset(root: Path, *, check_files: bool = True) -> dict:
    """Set check_files=False to validate metadata only."""
    root = Path(root)
    info = read_json(root / "meta/info.json")
    if (
        info.get("codebase_version") != FORMAT
        or info.get("fps") != FPS
        or info.get("action_horizon") != HORIZON
    ):
        raise ValueError(f"xr1 requires {FORMAT}, {FPS} Hz and horizon {HORIZON}")
    from .model import TRAIN_CAMERAS

    if info.get("cameras") != list(TRAIN_CAMERAS):
        raise ValueError(f"xr1: expected cameras in prompt order {list(TRAIN_CAMERAS)}")

    require_wrist_views(info.get("features", {}))
    state_dim, action_dim = dimensions(info)
    for key, shape in (
        ("observation.state", [state_dim]),
        ("action", [action_dim]),
        *((key, [224, 224, 3]) for key in WRIST_IMAGE_KEYS),
    ):
        if info.get("features", {}).get(key, {}).get("shape") != shape:
            raise ValueError(f"xr1: invalid {key} shape, expected {shape}")
    if info.get("total_frames", 0) < 1 or info.get("total_episodes", 0) < 1:
        raise ValueError("xr1: empty dataset")
    stats = read_json(root / "meta/stats.json")
    for name, rows, width in (
        ("mean", HORIZON, action_dim),
        ("std", HORIZON, action_dim),
        ("q01", 1, state_dim),
        ("q99", 1, state_dim),
    ):
        values = stats.get(name, [])
        if len(values) != rows or any(len(row) != width for row in values):
            raise ValueError(f"xr1: {name} must have shape ({rows}, {width})")
        if any(
            not isinstance(x, (int, float)) or not math.isfinite(x)
            for row in values
            for x in row
        ):
            raise ValueError(f"xr1: non-finite {name}")
    if any(x < 0 for row in stats["std"] for x in row):
        raise ValueError("xr1: negative standard deviation")
    if any(a > b for a, b in zip(stats["q01"][0], stats["q99"][0])):
        raise ValueError("xr1: inverted state quantiles")
    from ...language.stage_language import dataset_language

    dataset_language(root)
    if check_files:
        from .data import validate_episodes

        manifest = read_json(root / "conversion_manifest.json")
        if manifest.get("status") != "completed" or manifest.get("format") != FORMAT:
            raise ValueError("xr1: conversion has not completed")
        validate_episodes(root, info, manifest["episodes"])
    return info


def checkpoint_dir(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    candidates = (
        [path]
        if (path / "xr1_checkpoint.json").is_file()
        else TrainingConfig.CHECKPOINTS.numbered_children(path)
    )
    for candidate in candidates:
        marker = candidate / "xr1_checkpoint.json"
        if not marker.is_file():
            continue
        meta = read_json(marker)
        action_shape, state_shape = meta.get("action_shape", []), meta.get("state_shape", [])
        if (meta.get("format") != FORMAT or len(action_shape) != 2
            or action_shape[0] != HORIZON or len(state_shape) != 1
            or any(type(x) is not int or x < 1 for x in (*action_shape, *state_shape))):
            raise ValueError(f"xr1: incompatible checkpoint {candidate}")
        if all((candidate / f).is_file() for f in ROLLOUT_FILES):
            return candidate
    raise ValueError(f"xr1: no complete checkpoint under {path}")


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    RESUME_FLAG: ClassVar[str] = "--resume"
    TRAINER: ClassVar[str] = "xr1"
    CHECKPOINTS: ClassVar[CheckpointLayout] = CheckpointLayout(HF_PREFIX, ("",))
    SHARED_FLAGS: ClassVar[dict] = {
        "wandb_disable_artifact": None,  # Lightning uses log_model=False.
        "wandb_enable": "--wandb_enable",
        "wandb_project": "--wandb_project",
        "wandb_mode": "--wandb_mode",
        "eval_freq": None,
        "cudnn_deterministic": None,
        "tolerance_s": None,
        "save_checkpoint": None,
        "use_policy_training_preset": None,
    }

    seed: int
    batch_size: int
    steps: int
    epochs: float | None
    save_freq: int
    log_freq: int
    # Data loader workers per GPU, as upstream (mibot/data/datamodule/base_datamodule.py); zero
    # is supported for debugging. Each worker builds whole batches, ~80 ms of CPU per wrist
    # sample, so 8 supply ~100 samples/s per GPU from 8 of an H200's 16 CPUs.
    num_workers: int
    # Batches each data loader worker prepares ahead, as upstream: a buffer against slow reads,
    # not more throughput.
    prefetch_factor: int = field(metadata={"flag": "--prefetch_factor"})
    wandb_disable_artifact: bool | None  # Checkpoint uploads are disabled in the Lightning logger.
    # Log training metrics to W&B; model checkpoints stay on the cluster.
    wandb_enable: bool
    # Evaluation uses the separate simulator rollout job.
    eval_freq: int | None
    # Not exposed by this training entry point.
    cudnn_deterministic: bool | None
    # Packed video frames use exact integer indices.
    tolerance_s: float | None
    # Checkpointing is required for automated rollout.
    save_checkpoint: bool | None
    # Not a LeRobot training preset.
    use_policy_training_preset: bool | None
    num_gpus: int = field(metadata={"flag": "--num_gpus"})
    # Effective batch = batch_size * num_gpus * accumulation.
    gradient_accumulation_steps: int = field(metadata={"flag": "--gradient_accumulation_steps"})
    # Peak full-finetune learning rate.
    learning_rate: float = field(metadata={"flag": "--learning_rate"})
    # Cosine schedule floor.
    min_learning_rate: float = field(metadata={"flag": "--min_learning_rate"})
    # Optimizer updates before peak learning rate.
    warmup_steps: int = field(metadata={"flag": "--warmup_steps"})
    # AdamW decay for non-bias/non-norm weights.
    weight_decay: float = field(metadata={"flag": "--weight_decay"})
    # Packed token budget; overflow is an error.
    max_length: int = field(metadata={"flag": "--max_length"})
    # Upstream action-prefix training augmentation.
    async_train: bool = field(metadata={"flag": "--async_train"})
    # Freeze language transformer and LM head; robot projections/action head still train.
    freeze_language_backbone: bool = field(metadata={"flag": "--freeze_language_backbone"})
    # Freeze the vision encoder including its visual merger; language is controlled separately.
    freeze_vision_encoder: bool = field(metadata={"flag": "--freeze_vision_encoder"})
    # Adam state and update on the CPU (DeepSpeedCPUAdam) instead of the GPU (FusedAdam).
    # The L40S runs needed it; on H200 it left the GPUs under 50% busy. On the GPU, ZeRO-2
    # splits the state across GPUs: 4.72B trainable parameters x 12 bytes, ~14 GB per GPU on 4.
    offload_optimizer: bool = field(metadata={"flag": "--offload_optimizer"})
    # Keep the newest complete checkpoints.
    save_total_limit: int = field(metadata={"flag": "--save_total_limit"})
    # A complete checkpoint directory; restores optimizer and step.
    resume: str | None = field(metadata={"flag": RESUME_FLAG})

    def validate(self):
        super().validate()
        for name in (
            "num_gpus",
            "prefetch_factor",
            "gradient_accumulation_steps",
            "max_length",
            "save_total_limit",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if not 0 < self.min_learning_rate <= self.learning_rate or not math.isfinite(
            self.learning_rate
        ):
            raise ValueError(
                "learning rates must be finite and 0 < min_learning_rate <= learning_rate"
            )
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")

    def preflight(self, dataset_root):
        check_dataset(dataset_root)
        for p in (
            xr1_python(),
            xr1_root() / "xr1/mibot/models/VLA/XR1.py",
            xr1_home() / "processor/config.json",
            xr1_home() / "checkpoints/Xiaomi-Robotics-1-5B/model_states.pt",
        ):
            if not p.is_file():
                raise ValueError(f"xr1: missing {p}; run src/behavior_humanoid_policy/policy/xr1/setup_env.sh")
        pin = xr1_root() / ".bhp-xr1-pin"
        if not pin.is_file() or pin.read_text().strip() != UPSTREAM_COMMIT:
            raise ValueError(
                "xr1: checkout is not prepared at the supported revision; run "
                "src/behavior_humanoid_policy/policy/xr1/setup_env.sh"
            )

    @classmethod
    def build_command(
        cls,
        *,
        dataset_root,
        output_dir,
        job_name,
        recipe_args,
        extra_args,
    ):
        if dataset_root is None:
            raise ValueError(
                "xr1 requires a local dataset. Pass a LeRobot v3.0 task, a scene or a packed XR1 directory to --dataset"
            )
        args = [*recipe_args, *extra_args]
        count = cls().num_gpus
        for i, token in enumerate(args):
            if token == "--num_gpus":
                count = int(args[i + 1])
            elif token.startswith("--num_gpus="):
                count = int(token.split("=", 1)[1])
        if count < 1:
            raise ValueError("num_gpus must be positive")
        return [
            str(xr1_python()),
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={count}",
            "--module",
            "behavior_humanoid_policy.policy.xr1.trainer",
            "--dataset",
            str(dataset_root),
            "--output",
            str(output_dir),
            "--job_name",
            job_name,
            *args,
        ]

    @classmethod
    def run_cwd(cls, output_dir):
        return xr1_root() / "xr1"

    @classmethod
    def run_env(cls, env):
        result = super().run_env(env)
        result["PYTHONPATH"] = os.pathsep.join(
            (
                str(SRC_ROOT),
                str(xr1_root() / "xr1"),
                result.get("PYTHONPATH", ""),
            )
        )
        result["XR1_HOME"] = str(xr1_home().resolve())
        # The interpreter runs without its venv activated, so the venv's tools (ninja, which
        # DeepSpeed needs to JIT-compile FusedAdam on the first step) are not on PATH.
        venv_bin = str(xr1_python().parent)
        result["PATH"] = os.pathsep.join(p for p in (venv_bin, result.get("PATH", "")) if p)
        result.setdefault("TOKENIZERS_PARALLELISM", "false")
        result.setdefault("HF_HUB_OFFLINE", "1")
        return result
