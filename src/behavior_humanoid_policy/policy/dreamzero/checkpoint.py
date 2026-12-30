"""Lightweight checkpoint inspection shared by training and rollout."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..checkpoints import HF_PREFIX, CheckpointLayout

LAYOUT = CheckpointLayout(HF_PREFIX, ())
LORA_TARGETS = "q,k,v,o,ffn.0,ffn.2"


def weight_files(path: Path) -> list[Path]:
    """Require every shard, not merely one file from a partially written checkpoint."""
    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Empty safetensors index: {index}")
        names = sorted(set(mapping.values()))
        if any(Path(name).name != name for name in names):
            raise ValueError(f"Invalid shard filename in {index}")
        files = [path / name for name in names]
    else:
        files = [path / "model.safetensors"]
    for file in files:
        if not file.is_file():
            raise ValueError(f"Missing DreamZero weights: {file}")
    return files


def checkpoint_complete(path: Path) -> bool:
    try:
        if not all((path / name).is_file() for name in (
            "config.json", "experiment_cfg/conf.yaml", "experiment_cfg/metadata.json"
        )):
            return False
        weight_files(path)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def dreamzero_checkpoint_dir(checkpoint: Path) -> tuple[Path, str]:
    """Resolve rollout weights independently of the optimizer state used for resume."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_dir():
        raise ValueError(f"{checkpoint} is not a directory")
    is_step = checkpoint.name.startswith(LAYOUT.prefix)
    if checkpoint_complete(checkpoint):
        return checkpoint, checkpoint.name.removeprefix(LAYOUT.prefix) if is_step else "final"
    if not is_step:
        for candidate in LAYOUT.numbered_children(checkpoint):
            if checkpoint_complete(candidate):
                return candidate, candidate.name.removeprefix(LAYOUT.prefix)
    raise ValueError(
        f"{checkpoint} has no complete DreamZero checkpoint (requires config.json, "
        "experiment_cfg/conf.yaml, experiment_cfg/metadata.json, and model safetensors)"
    )


def training_settings(path: Path) -> dict:
    """Read saved mode from resolved Hydra config, including legacy full runs."""
    import yaml

    path = Path(path)
    conf = path / "experiment_cfg/conf.yaml"
    if conf.is_file():
        cfg = yaml.safe_load(conf.read_text()) or {}
        head = (cfg.get("action_head_cfg") or {}).get("config", {})
        # Older Hydra dumps may retain the head only in model config.json.
        if (path / "config.json").is_file():
            model = json.loads((path / "config.json").read_text())
            head = {**(model.get("action_head_cfg") or {}).get("config", {}), **head}
        mode = cfg.get("train_architecture", head.get("train_architecture", "full"))
        return dict(
            train_architecture=mode,
            num_views=cfg.get("num_views"),
            lora_rank=int(head.get("lora_rank", 4)),
            lora_alpha=int(head.get("lora_alpha", 4)),
            lora_target_modules=head.get("lora_target_modules", LORA_TARGETS),
            pretrained_model_path=cfg.get("pretrained_model_path"),
            save_lora_only=bool(cfg.get("save_lora_only", False)),
        )
    metadata = path / "dreamzero_run_metadata.json"
    if metadata.is_file():
        record = json.loads(metadata.read_text())
        if "training" in record:
            return record["training"]
        # Before LoRA support, metadata already recorded the full launch argv.
        values = dict(token.lstrip("+").split("=", 1)
                      for token in record.get("command", []) if "=" in token)
        return dict(train_architecture=values.get("train_architecture", "full"),
                    pretrained_model_path=values.get("pretrained_model_path"))
    return {}


def resumable(path: Path) -> bool:
    if not checkpoint_complete(path) or not (path / "trainer_state.json").is_file():
        return False
    # HF stores optimizer/scheduler separately; DeepSpeed stores both in its tag.
    if (path / "optimizer.pt").is_file() and (path / "scheduler.pt").is_file():
        return True
    latest = path / "latest"
    if latest.is_file():
        tag = latest.read_text().strip()
        if not tag or Path(tag).name != tag:
            return False
        state = path / tag
        return bool(list(state.glob("*optim_states.pt"))) and bool(list(state.glob("*model_states.pt")))
    return False


def resume_checkpoint(output: Path) -> Path | None:
    candidates = LAYOUT.numbered_children(output)
    for path in candidates:
        if resumable(path):
            return path
    if candidates:
        raise ValueError(f"No complete resumable DreamZero checkpoint in {output}")
    return None


def rollout_base(path: Path) -> Path | None:
    settings = training_settings(path)
    if not settings.get("save_lora_only", False):
        return None
    base = os.environ.get("DREAMZERO_BASE_PATH") or settings.get("pretrained_model_path")
    if not base:
        raise ValueError("DreamZero adapter checkpoint requires its pretrained base; set DREAMZERO_BASE_PATH")
    base = Path(base).expanduser().resolve()
    weight_files(base)
    return base
