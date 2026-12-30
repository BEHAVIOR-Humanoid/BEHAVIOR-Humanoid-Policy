"""Weight loading for the pinned DreamZero patch, with explicit coverage checks.

The adapter is trained against DreamZero-AgiBot, not raw Wan. Always restore
that base into the unwrapped G1 model before creating PEFT layers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .checkpoint import weight_files

G1_MODULES = ("state_encoder", "action_encoder", "action_decoder")


def _g1_key(name: str) -> bool:
    return any(name.startswith(f"action_head.model.{module}.") for module in G1_MODULES)


def _load_weights(model, path: Path, *, adapter: bool = False) -> None:
    from safetensors.torch import load_file

    expected = model.state_dict()
    required = ({name for name, param in model.named_parameters() if param.requires_grad}
                if adapter else set(expected))
    seen = set()
    skipped = set()
    for file in weight_files(path):
        shard = load_file(str(file), device="cpu")
        selected = {}
        for name, tensor in shard.items():
            if name in seen:
                raise ValueError(f"Duplicate DreamZero weight: {name}")
            seen.add(name)
            if name not in expected:
                raise ValueError(f"Unexpected DreamZero weight: {name}")
            if adapter and name not in required:
                raise ValueError(f"Adapter checkpoint contains frozen weight: {name}")
            if tensor.shape != expected[name].shape:
                if not adapter and _g1_key(name):
                    skipped.add(name)
                    continue
                raise ValueError(f"DreamZero weight shape mismatch: {name}: {tensor.shape} != {expected[name].shape}")
            selected[name] = tensor
        model.load_state_dict(selected, strict=False)
        del selected, shard
    missing = required - seen
    if not adapter:
        # New embodiment-specific weights may be absent from the old base.
        missing = {name for name in missing if not _g1_key(name)}
    if missing:
        raise ValueError(f"Incomplete DreamZero {'adapter' if adapter else 'base'}: {sorted(missing)[:12]}")
    print(f"[dreamzero] loaded {'adapter' if adapter else 'base'}: {len(seen) - len(skipped)} tensors; "
          f"reinitialized G1 tensors: {len(skipped)}", flush=True)


def log_trainable_parameters(model) -> dict[str, int]:
    # ds_numel records the full tensor size for ZeRO-3 partitioned parameters.
    size = lambda p: int(getattr(p, "ds_numel", p.numel()))
    counts = {
        "trainable": sum(size(p) for p in model.parameters() if p.requires_grad),
        "total": sum(size(p) for p in model.parameters()),
    }
    print(f"[dreamzero] mode={model.action_head.train_architecture}; "
          f"trainable={counts['trainable']:,}; total={counts['total']:,}", flush=True)
    return counts


def record_training_stats(model, output_dir: str, step: int) -> None:
    """Record each worker's actual peak memory, not an estimate from parameter size."""
    import torch

    stats = dict(log_trainable_parameters(model), step=step,
                 train_architecture=model.action_head.train_architecture)
    if torch.cuda.is_available():
        stats.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved())
    path = Path(output_dir) / f"dreamzero_runtime_rank{os.environ.get('RANK', '0')}.json"
    path.write_text(json.dumps(stats, indent=2) + "\n")


def load_base_and_inject(model, path: str | Path) -> None:
    """Training and inference share exactly the same base-before-PEFT ordering."""
    _load_weights(model, Path(path))
    head = model.action_head
    if head.train_architecture == "lora":
        if not head.config.defer_lora_injection:
            raise ValueError("DreamZero base loading requires deferred LoRA injection")
        head.inject_lora_after_loading()
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        if not any("lora_" in name for name in trainable):
            raise ValueError("DreamZero LoRA injection created no trainable adapters")
        for module in G1_MODULES:
            if not all(p.requires_grad for p in getattr(head.model, module).parameters()):
                raise ValueError(f"DreamZero G1 {module} must remain fully trainable")
        for name in trainable:
            if "lora_" not in name and not any(
                name.startswith(f"action_head.model.base_model.model.{module}.")
                for module in G1_MODULES
            ):
                raise ValueError(f"Unexpected trainable DreamZero LoRA parameter: {name}")
    log_trainable_parameters(model)


def adapter_state_dict(model, gathered: dict) -> dict:
    """Filter the gathered dictionary (never the local ZeRO partition)."""
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    missing = names - gathered.keys()
    if missing:
        raise ValueError(f"Gathered state is missing trainable parameters: {sorted(missing)[:12]}")
    return {name: gathered[name] for name in sorted(names)}


def load_lora_checkpoint(model_cls, config_cls, checkpoint: str, base: str | None):
    """Return an unmerged PEFT model; GrootSimPolicy merges it exactly once."""
    if not base:
        raise ValueError("DreamZero LoRA inference requires the original pretrained base")
    weight_files(Path(base))
    weight_files(Path(checkpoint))
    config_dict = json.loads((Path(checkpoint) / "config.json").read_text())
    cfg = config_dict["action_head_cfg"]
    inner = cfg.get("config", cfg)
    if inner.get("train_architecture") != "lora":
        raise ValueError("Expected a DreamZero LoRA model config")
    inner["defer_lora_injection"] = True
    inner["skip_component_loading"] = True
    model = model_cls(config_cls(**config_dict))
    load_base_and_inject(model, base)
    _load_weights(model, Path(checkpoint), adapter=True)
    return model
