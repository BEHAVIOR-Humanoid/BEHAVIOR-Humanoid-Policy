#!/usr/bin/env python
"""Bake a local pi0.5 checkpoint whose action head matches this repo's action space.

``lerobot/pi05_base`` ships a 32-wide action head; our datasets have an 80-D action.
Pointing ``--policy.pretrained_path`` straight at the hub repo "works" only because
PyTorch copies every compatible tensor before raising on the three mismatched ones,
and LeRobot swallows that exception and prints a warning. That is fragile, and it
leaves a second problem unfixed: when ``pretrained_path`` is set, LeRobot builds the
tokenizer step from the checkpoint's own ``policy_preprocessor.json``, which
hard-codes ``max_length: 200``. Our 48-D state alone tokenizes to roughly 190-260
tokens before the task text, so prompts get silently truncated.

This script fixes both at once, offline and verifiably:

  1. download pi05_base (weights + processor JSONs), recording the revision
  2. widen the three action tensors to ``max_action_dim``, keeping the pretrained
     32-block and zero-initializing the new slices
  3. raise the baked preprocessor's tokenizer ``max_length``
  4. measure real prompt lengths with the paligemma tokenizer and fail if they
     would not fit (this also warms the gated tokenizer's cache)
  5. write ``provenance.json``, which the recipe's preflight verifies

After this, ``load_state_dict(strict=True)`` succeeds outright and the training log
says ``All keys loaded successfully!``.

That bake is ``checkpoints/pi05_base_a80``, the ``pretrained`` action_init: the pretrained
32-block with zero padding. ``--action-init`` bakes the other variants the recipe can
train from (the recipe's ``ACTION_INIT_BASES``), each its own directory:

  new_projections  checkpoints/pi05_base_a80_newproj    (the recipe's default)
      ``action_in_proj`` and ``action_out_proj`` (weight and bias) fresh
  new_expert       checkpoints/pi05_base_a80_newexpert
      also ``gemma_expert.*`` and ``time_mlp_*`` fresh; the VLM stays pretrained
  pretrained       checkpoints/pi05_base_a80

A variant has exactly the tensors and shapes of ``pi05_base_a80``, so it is derived from
it without loading it: the safetensors file is copied and only the replaced tensors' byte
ranges are overwritten. The fresh values come from building just those modules with the
constructors LeRobot's ``PI05Pytorch`` and ``PaliGemmaWithExpertModel`` use, under a fixed
seed (``--seed``) that ``provenance.json`` records with the source and the tensor names.
When ``pi05_base_a80`` is missing it is downloaded and baked first.

Usage:
    HF_TOKEN=hf_... python -m behavior_humanoid_policy.policy.pi05.prepare_base          # new_projections (default)
    python -m behavior_humanoid_policy.policy.pi05.prepare_base --action-init new_expert
    python -m behavior_humanoid_policy.policy.pi05.prepare_base --action-init pretrained
    python -m behavior_humanoid_policy.policy.pi05.prepare_base [--action-init ...] --verify
    python -m behavior_humanoid_policy.policy.pi05.prepare_base [--action-init ...] --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from behavior_humanoid_policy.language.stage_language import catalog_instructions
from behavior_humanoid_policy.policy.pi05 import train_adapter as pi05


# Only what LeRobot actually reads; skips the eval-results and README blobs.
DOWNLOAD_PATTERNS = [
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
]

# The three tensors whose shape depends on the action dimension, and which axis
# carries it. Matched by suffix: hub keys are un-prefixed, but PI05Policy holds
# the network at ``.model``, so a re-exported checkpoint may carry that prefix.
ACTION_TENSORS = {
    "action_in_proj.weight": 1,  # [expert_width, action_dim]
    "action_out_proj.weight": 0,  # [action_dim, expert_width]
    "action_out_proj.bias": 0,  # [action_dim]
}

SOURCE_ACTION_DIM = 32  # What pi05_base was trained with.

TOKEN_HEADROOM = 8

#: The seed fresh tensors are drawn with unless --seed says otherwise; provenance records it.
DEFAULT_INIT_SEED = 0

#: The processor and config files a derived variant copies from its source unchanged.
COPIED_FILES = ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")

#: Tensors re-initialized per action_init, by suffix (any prefix, as ACTION_TENSORS).
PROJECTION_TENSORS = ("action_in_proj.weight", "action_in_proj.bias",
                      "action_out_proj.weight", "action_out_proj.bias")
TIME_MLP_TENSORS = ("time_mlp_in.weight", "time_mlp_in.bias", "time_mlp_out.weight", "time_mlp_out.bias")
EXPERT_MARKER = "gemma_expert."


def resolve_tensor_key(keys: list[str], suffix: str) -> str:
    matches = [key for key in keys if key == suffix or key.endswith("." + suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one tensor ending in {suffix!r}, found {matches}")
    return matches[0]


def widen(tensor, axis: int, new_dim: int):
    """Grow ``axis`` to ``new_dim``, keeping the pretrained block and zeroing the rest.

    Zero-init (rather than random) is deterministic and leaves the first
    ``SOURCE_ACTION_DIM`` output dims behaving exactly as pretrained at step 0;
    gradients train the new slices immediately.
    """
    import torch

    old_dim = tensor.shape[axis]
    if old_dim == new_dim:
        return tensor, False
    if old_dim != SOURCE_ACTION_DIM:
        raise ValueError(f"expected source dim {SOURCE_ACTION_DIM} on axis {axis}, got {old_dim}")
    if new_dim < old_dim:
        raise ValueError(f"refusing to shrink action dim {old_dim} -> {new_dim}")

    shape = list(tensor.shape)
    shape[axis] = new_dim
    grown = torch.zeros(shape, dtype=tensor.dtype)
    index = [slice(None)] * tensor.ndim
    index[axis] = slice(0, old_dim)
    grown[tuple(index)] = tensor
    return grown, True


def download(out_dir: Path, revision: str | None) -> str:
    from huggingface_hub import snapshot_download

    print(f"[prepare_pi05] downloading {pi05.PRETRAINED_REPO_ID} -> {out_dir}")
    snapshot_download(
        pi05.PRETRAINED_REPO_ID,
        revision=revision,
        allow_patterns=DOWNLOAD_PATTERNS,
        local_dir=str(out_dir),
    )
    from huggingface_hub import HfApi

    resolved = HfApi().model_info(pi05.PRETRAINED_REPO_ID, revision=revision).sha
    print(f"[prepare_pi05] revision {resolved}")
    return resolved


def widen_action_head(model_path: Path, max_action_dim: int) -> dict[str, dict]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    print(f"[prepare_pi05] widening action head to {max_action_dim} in {model_path.name}")
    with safe_open(str(model_path), framework="pt") as handle:
        metadata = handle.metadata()
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}

    report: dict[str, dict] = {}
    for suffix, axis in ACTION_TENSORS.items():
        key = resolve_tensor_key(list(tensors), suffix)
        before = list(tensors[key].shape)
        grown, changed = widen(tensors[key], axis, max_action_dim)
        tensors[key] = grown
        report[key] = {"before": before, "after": list(grown.shape), "changed": changed}
        print(f"[prepare_pi05]   {key}: {before} -> {list(grown.shape)}")

    save_file(tensors, str(model_path), metadata=metadata)
    return report


def patch_preprocessor(preprocessor_path: Path, max_length: int) -> None:
    """Raise the tokenizer step's max_length -- the value that takes effect at runtime.

    ``pi05_prepare_state_tokenizer_processor_step`` is deliberately left alone: its
    ``max_state_dim`` only pads, so 32 is a passthrough for our 48-D state.
    """
    with preprocessor_path.open("r", encoding="utf-8") as handle:
        preprocessor = json.load(handle)

    patched = False
    for step in preprocessor.get("steps") or []:
        if step.get("registry_name") == "tokenizer_processor":
            step.setdefault("config", {})["max_length"] = max_length
            patched = True
    if not patched:
        raise ValueError(f"{preprocessor_path} has no tokenizer_processor step to patch")

    with preprocessor_path.open("w", encoding="utf-8") as handle:
        json.dump(preprocessor, handle, indent=2)
        handle.write("\n")
    print(f"[prepare_pi05] preprocessor tokenizer max_length -> {max_length}")


def align_processor_steps(out_dir: Path) -> list[str]:
    """Rename processor steps to the installed LeRobot's registry names (pi05.PROCESSOR_ALIASES).

    Fails on a step that is neither registered nor a known alias: guessing a replacement
    could silently change what the processor does.
    """
    from lerobot.processor import ProcessorStepRegistry
    import lerobot.policies.pi05.processor_pi05  # noqa: F401  registers pi0.5's own steps

    renamed = []
    for name in pi05.PROCESSOR_FILES:
        path = out_dir / name
        processor = json.loads(path.read_text(encoding="utf-8"))
        for step in processor.get("steps") or []:
            registry_name = step.get("registry_name")
            if registry_name is None:
                continue
            try:
                ProcessorStepRegistry.get(registry_name)
                continue
            except KeyError:
                pass
            alias = pi05.PROCESSOR_ALIASES.get(registry_name)
            if alias is None:
                raise SystemExit(f"[prepare_pi05] {name}: step {registry_name!r} is not in this "
                                 "LeRobot's registry and has no known equivalent")
            ProcessorStepRegistry.get(alias)
            step["registry_name"] = alias
            renamed.append(f"{name}: {registry_name} -> {alias}")
        path.write_text(json.dumps(processor, indent=2), encoding="utf-8")
    for line in renamed:
        print(f"[prepare_pi05] processor step {line}")
    return renamed


def patch_config(config_path: Path, config: pi05.TrainingConfig) -> None:
    """Hygiene only -- our training route passes config= from the CLI instead."""
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["max_action_dim"] = config.max_action_dim
    payload["max_state_dim"] = config.max_state_dim
    payload["tokenizer_max_length"] = config.tokenizer_max_length
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)
        handle.write("\n")


def measure_prompt_tokens(state_dim: int, max_length: int) -> dict[str, int]:
    from transformers import AutoTokenizer

    print(f"[prepare_pi05] measuring prompt length with {pi05.TOKENIZER_REPO_ID}")
    tokenizer = AutoTokenizer.from_pretrained(pi05.TOKENIZER_REPO_ID)

    # np.digitize emits 0..255, and -1 for values below q01.
    states = {
        "max_bin": " ".join(["255"] * state_dim),
        "below_q01": " ".join(["-1"] * state_dim),
    }
    measured: dict[str, int] = {}
    for text, task_name in catalog_instructions():
        cleaned = text.strip().replace("_", " ").replace("\n", " ")
        for state_name, state_str in states.items():
            prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
            count = len(tokenizer(prompt)["input_ids"])
            key = f"{task_name}/{state_name}"
            measured[key] = max(count, measured.get(key, 0))

    worst_key = max(measured, key=measured.get)
    worst = measured[worst_key]
    print(f"[prepare_pi05]   worst case {worst} tokens ({worst_key}), cap {max_length}")
    if worst > max_length - TOKEN_HEADROOM:
        raise ValueError(
            f"worst-case prompt is {worst} tokens but tokenizer_max_length is {max_length} "
            f"(need {TOKEN_HEADROOM} tokens of headroom for the ';\\nAction: ' cue). "
            "Raise tokenizer_max_length in src/behavior_humanoid_policy/policy/pi05/train.yaml "
            "and re-run with --force."
        )
    return measured


# Variants: derive new_projections / new_expert from the pretrained bake
def read_header(model_path: Path) -> tuple[dict[str, dict], dict | None, int]:
    """The safetensors header without loading any tensor: ``{key: {dtype, shape,
    data_offsets}}``, its metadata, and the byte offset where the data starts."""
    with open(model_path, "rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(size))
    metadata = header.pop("__metadata__", None)
    return header, metadata, 8 + size


def expert_prefix(keys: list[str]) -> str:
    """The key prefix up to and including ``gemma_expert.`` (one, whatever the outer prefix)."""
    prefixes = {key[: key.index(EXPERT_MARKER) + len(EXPERT_MARKER)]
                for key in keys if key.startswith(EXPERT_MARKER) or "." + EXPERT_MARKER in key}
    if len(prefixes) != 1:
        raise ValueError(f"expected one action-expert prefix ending in {EXPERT_MARKER!r}, found {sorted(prefixes)}")
    return prefixes.pop()


def reinit_keys(keys: list[str], action_init: str) -> list[str]:
    """The checkpoint keys *action_init* replaces, in the order they are generated."""
    if action_init == "pretrained":
        return []
    if action_init not in pi05.ACTION_INIT_BASES:
        raise ValueError(f"unknown action_init {action_init!r}")
    chosen = [resolve_tensor_key(keys, suffix) for suffix in PROJECTION_TENSORS]
    if action_init == "new_expert":
        chosen += [resolve_tensor_key(keys, suffix) for suffix in TIME_MLP_TENSORS]
        prefix = expert_prefix(keys)
        chosen += sorted(key for key in keys if key.startswith(prefix))
    return chosen


def _torch_dtype(name: str):
    import torch

    dtypes = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F64": torch.float64}
    if name not in dtypes:
        raise ValueError(f"cannot re-initialize a {name} tensor (supported: {', '.join(dtypes)})")
    return dtypes[name]


def expert_hf_config(header: dict[str, dict], prefix: str, expert_config=None):
    """The HF Gemma config ``PaliGemmaWithExpertModel`` builds the action expert from.

    *expert_config* is a LeRobot ``GemmaConfig``; None takes the variant ``PI05Config``
    defaults to (``gemma_300m``). Its depth must match the checkpoint's.
    """
    from transformers.models.auto import CONFIG_MAPPING
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import get_gemma_config

    if expert_config is None:
        expert_config = get_gemma_config(PI05Config().action_expert_variant)
    layers = {int(key[len(prefix):].split(".")[2]) for key in header
              if key.startswith(prefix + "model.layers.")}
    if layers != set(range(expert_config.depth)):
        raise ValueError(f"checkpoint has expert layers {sorted(layers)[:3]}..{len(layers)}, "
                         f"the expert config {expert_config.depth}")
    vocab_size = header[prefix + "lm_head.weight"]["shape"][0] if prefix + "lm_head.weight" in header else 257152
    # Exactly PaliGemmaWithExpertModel.__init__'s arguments (use_adarms=[False, True]).
    return CONFIG_MAPPING["gemma"](
        head_dim=expert_config.head_dim,
        hidden_size=expert_config.width,
        intermediate_size=expert_config.mlp_dim,
        num_attention_heads=expert_config.num_heads,
        num_hidden_layers=expert_config.depth,
        num_key_value_heads=expert_config.num_kv_heads,
        vocab_size=vocab_size,
        hidden_activation="gelu_pytorch_tanh",
        dtype="float32",
        use_adarms=True,
        adarms_cond_dim=expert_config.width,
    )


#: How each family of fresh tensors is drawn, for provenance and --verify. "default" is
#: torch.nn.Linear's own init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias.
INIT_RULES = {
    "projections": "torch.nn.Linear default (PI05Pytorch.__init__: action_in_proj, action_out_proj)",
    "time_mlp": "torch.nn.Linear default (PI05Pytorch.__init__: time_mlp_in, time_mlp_out)",
    "expert_layers": "lerobot PiGemma decoder layer as PiGemmaModel builds it: Linear default; "
                     "adaRMS dense.weight zeros, dense.bias Linear default",
    "expert_norm": "PiGemmaRMSNorm(width, cond_dim=width): dense.weight zeros, dense.bias Linear default",
    "expert_lm_head": "normal(0, initializer_range=0.02), transformers' _init_weights for "
                      "GemmaForCausalLM.lm_head (unused by pi0.5)",
}


def fresh_tensors(header: dict[str, dict], action_init: str, seed: int, expert_config=None):
    """Yield ``(key, tensor)`` for every tensor *action_init* replaces, one module at a time.

    Each module is built with the constructor LeRobot 0.5.1 uses for it, in a fixed order
    from one seeded stream, so a seed always gives the same values and ``new_expert``'s
    projections equal ``new_projections``'. The global RNG is left as it was. Shapes and
    names are checked against the checkpoint.
    """
    import torch
    from torch import nn

    keys = list(header)
    width, action_dim = header[resolve_tensor_key(keys, "action_in_proj.weight")]["shape"]

    def emit(prefix: str, module: nn.Module):
        for name, tensor in module.state_dict().items():
            key = prefix + name
            if key not in header:
                raise ValueError(f"built tensor {key} is not in the checkpoint")
            yield key, tensor.detach()

    def outer(suffix: str) -> str:
        return resolve_tensor_key(keys, suffix + ".weight")[: -len(suffix + ".weight")]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # PI05Pytorch.__init__, in its own order.
        yield from emit(outer("action_in_proj") + "action_in_proj.", nn.Linear(action_dim, width))
        yield from emit(outer("action_out_proj") + "action_out_proj.", nn.Linear(width, action_dim))
        if action_init != "new_expert":
            return
        yield from emit(outer("time_mlp_in") + "time_mlp_in.", nn.Linear(width, width))
        yield from emit(outer("time_mlp_out") + "time_mlp_out.", nn.Linear(width, width))

        from lerobot.policies.pi_gemma import PiGemmaRMSNorm, _get_pi_gemma_decoder_layer_base

        prefix = expert_prefix(keys)
        config = expert_hf_config(header, prefix, expert_config)
        layer_type = _get_pi_gemma_decoder_layer_base()  # what PiGemmaModel.__init__ builds
        for index in range(config.num_hidden_layers):
            layer = layer_type(config, index).to(torch.float32)
            yield from emit(f"{prefix}model.layers.{index}.", layer)
            del layer
        norm = PiGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps, cond_dim=config.adarms_cond_dim)
        yield from emit(prefix + "model.norm.", norm)
        if prefix + "lm_head.weight" in header:
            # GemmaForCausalLM's lm_head after post_init: normal(0, initializer_range).
            vocab, hidden = header[prefix + "lm_head.weight"]["shape"]
            lm_head = torch.empty(vocab, hidden, dtype=torch.float32).normal_(0.0, config.initializer_range)
            yield prefix + "lm_head.weight", lm_head


def _drop_cache(handle, offset: int = 0, length: int = 0) -> None:
    try:
        os.posix_fadvise(handle.fileno(), offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def copy_file(source: Path, target: Path, chunk: int = 64 << 20) -> None:
    """Copy in chunks, dropping each from the page cache: a 14.5 GB copy then never holds
    more than one chunk of this job's memory."""
    with open(source, "rb") as src, open(target, "wb") as dst:
        offset = 0
        while True:
            block = src.read(chunk)
            if not block:
                break
            dst.write(block)
            dst.flush()
            _drop_cache(src, offset, len(block))
            offset += len(block)
        os.fsync(dst.fileno())
        _drop_cache(dst)


def overwrite_tensors(model_path: Path, tensors, header: dict[str, dict], data_start: int) -> list[str]:
    """Write each ``(key, tensor)`` over its byte range in *model_path*, in the checkpoint's
    dtype; shape and byte length must match exactly. Returns the keys written."""
    import torch

    written: list[str] = []
    with open(model_path, "r+b") as handle:
        for key, tensor in tensors:
            entry = header[key]
            if list(tensor.shape) != list(entry["shape"]):
                raise ValueError(f"{key}: fresh shape {list(tensor.shape)} != checkpoint {entry['shape']}")
            data = tensor.to(_torch_dtype(entry["dtype"])).contiguous().view(torch.uint8).numpy()
            begin, end = entry["data_offsets"]
            if data.nbytes != end - begin:
                raise ValueError(f"{key}: {data.nbytes} bytes != the checkpoint's {end - begin}")
            handle.seek(data_start + begin)
            handle.write(data.data)
            written.append(key)
            del data, tensor
        handle.flush()
        os.fsync(handle.fileno())
    return written


def header_sha256(model_path: Path) -> str:
    with open(model_path, "rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        return hashlib.sha256(handle.read(size)).hexdigest()


def derive_variant(source_dir: Path, out_dir: Path, action_init: str, seed: int = DEFAULT_INIT_SEED,
                   *, expert_config=None) -> dict:
    """Bake *action_init*'s base in *out_dir* from the pretrained bake in *source_dir*.

    Copies the source's files, overwrites only the re-initialized tensors' bytes in the
    copied ``model.safetensors``, and writes ``provenance.json`` last (the marker the
    preflight reads). Returns the provenance.
    """
    if action_init == "pretrained":
        raise ValueError("the pretrained variant is baked from the hub, not derived")
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    if source_dir.resolve() == out_dir.resolve():
        raise ValueError("a variant must be written to its own directory, not over its source")
    source_provenance = json.loads((source_dir / pi05.PROVENANCE_FILENAME).read_text(encoding="utf-8"))
    if pi05.baked_action_init(source_provenance) != "pretrained":
        raise ValueError(f"{source_dir} was baked for action_init="
                         f"{pi05.baked_action_init(source_provenance)!r}; derive from the pretrained bake")
    source_model = source_dir / "model.safetensors"
    header, _, data_start = read_header(source_model)
    keys = reinit_keys(list(header), action_init)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / pi05.PROVENANCE_FILENAME).unlink(missing_ok=True)  # no stale marker on a failed rebuild
    for name in COPIED_FILES:
        shutil.copyfile(source_dir / name, out_dir / name)
    partial = out_dir / "model.safetensors.partial"
    print(f"[prepare_pi05] copying {source_model} -> {partial}")
    copy_file(source_model, partial)
    print(f"[prepare_pi05] re-initializing {len(keys)} tensors for action_init={action_init} (seed {seed})")
    written = overwrite_tensors(partial, fresh_tensors(header, action_init, seed, expert_config),
                                header, data_start)
    if sorted(written) != sorted(keys):
        missing, extra = sorted(set(keys) - set(written)), sorted(set(written) - set(keys))
        raise ValueError(f"re-initialized tensors differ from the plan: missing {missing[:5]}, extra {extra[:5]}")
    os.replace(partial, out_dir / "model.safetensors")

    provenance = {
        **{key: value for key, value in source_provenance.items()
           if key not in ("baked_at", "action_init", "reinitialized_tensors")},
        "baked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action_init": action_init,
        "init_seed": seed,
        "init_rules": {family: rule for family, rule in INIT_RULES.items()
                       if action_init == "new_expert" or family == "projections"},
        "reinitialized_tensors": keys,
        "derived_from": {
            "path": str(source_dir.resolve()),
            "action_init": "pretrained",
            "baked_at": source_provenance.get("baked_at"),
            "revision": source_provenance.get("revision"),
            "model_bytes": source_model.stat().st_size,
            "header_sha256": header_sha256(source_model),
        },
    }
    (out_dir / pi05.PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_pi05] done: {out_dir}")
    return provenance


def expected_std(key: str, shape: list[int], header: dict[str, dict]) -> float:
    """The standard deviation a fresh tensor's init gives (0 for adaRMS dense weights)."""
    if key.endswith("lm_head.weight"):
        return 0.02
    if ".dense.weight" in key:
        return 0.0
    if key.endswith(".weight"):
        fan_in = shape[1]
    else:  # a Linear bias: U(-1/sqrt(fan_in), ...) with its weight's fan_in
        fan_in = header[key[: -len("bias")] + "weight"]["shape"][1]
    return 1.0 / (3.0 * fan_in) ** 0.5


def bake_pretrained(out_dir: Path, config: pi05.TrainingConfig, args) -> None:
    """The original bake: download pi05_base, widen the head with zeros, patch, measure."""
    provenance_path = out_dir / pi05.PROVENANCE_FILENAME
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance_path.unlink(missing_ok=True)  # never leave a stale marker on a failed rebuild

    revision = download(out_dir, args.revision)
    tensor_report = widen_action_head(out_dir / "model.safetensors", config.max_action_dim)
    patch_preprocessor(out_dir / "policy_preprocessor.json", config.tokenizer_max_length)
    align_processor_steps(out_dir)
    patch_config(out_dir / "config.json", config)

    if args.skip_token_measurement:
        print("[prepare_pi05] WARNING: skipping the prompt-length measurement; prompts may truncate")
        measured = {}
    else:
        measured = measure_prompt_tokens(config.max_state_dim, config.tokenizer_max_length)

    with provenance_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_repo": pi05.PRETRAINED_REPO_ID,
                "revision": revision,
                "baked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "max_action_dim": config.max_action_dim,
                "max_state_dim": config.max_state_dim,
                "tokenizer_max_length": config.tokenizer_max_length,
                "source_action_dim": SOURCE_ACTION_DIM,
                "action_init": "pretrained",
                "reinitialized_tensors": [],
                "widened_tensors": tensor_report,
                "measured_prompt_tokens": measured,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    print(f"[prepare_pi05] done: {out_dir}")


def verify(out_dir: Path, config: pi05.TrainingConfig, action_init: str | None = None,
           source_dir: Path | None = None) -> None:
    """Check a bake: shapes, tokenizer length, processors, and that it is *action_init*'s.

    For a derived variant also spot-checks the fresh tensors' statistics and that a few
    untouched tensors still equal the source's, reading slices only.
    """
    import torch
    from safetensors import safe_open

    provenance_path = out_dir / pi05.PROVENANCE_FILENAME
    if not provenance_path.is_file():
        raise SystemExit(f"{out_dir} has no {pi05.PROVENANCE_FILENAME}; nothing baked yet")

    with provenance_path.open("r", encoding="utf-8") as handle:
        provenance = json.load(handle)
    baked = pi05.baked_action_init(provenance)
    problems = []
    if action_init is not None and baked != action_init:
        problems.append(f"baked for action_init={baked!r}, expected {action_init!r}")

    header, _, _ = read_header(out_dir / "model.safetensors")
    keys = list(header)
    shapes = {suffix: header[resolve_tensor_key(keys, suffix)]["shape"] for suffix in ACTION_TENSORS}
    for suffix, axis in ACTION_TENSORS.items():
        if shapes[suffix][axis] != config.max_action_dim:
            problems.append(f"{suffix} axis {axis} is {shapes[suffix][axis]}, expected {config.max_action_dim}")
    if provenance.get("max_action_dim") != config.max_action_dim:
        problems.append(
            f"provenance max_action_dim {provenance.get('max_action_dim')} != recipe {config.max_action_dim}"
        )
    baked_length = pi05._preprocessor_max_length(out_dir / "policy_preprocessor.json")
    if baked_length != config.tokenizer_max_length:
        problems.append(
            f"preprocessor max_length {baked_length} != recipe {config.tokenizer_max_length}"
        )

    expected = reinit_keys(keys, baked)
    if baked != "pretrained" and sorted(provenance.get("reinitialized_tensors") or []) != sorted(expected):
        problems.append("provenance reinitialized_tensors do not match the action_init's tensor set")
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as handle:
        in_key = resolve_tensor_key(keys, "action_in_proj.weight")
        padding = handle.get_slice(in_key)[:, SOURCE_ACTION_DIM:]
        if baked == "pretrained" and torch.count_nonzero(padding):
            problems.append(f"{in_key}[:, {SOURCE_ACTION_DIM}:] is not zero in the pretrained bake")
        # Spot checks of the fresh tensors: the projections, and for new_expert one layer's
        # attention, an adaRMS dense and the lm_head.
        sample = [key for key in expected if "action_" in key or "time_mlp_in" in key
                  or ".layers.0.self_attn.q_proj" in key or ".layers.0.input_layernorm" in key]
        for key in sample:
            shape = header[key]["shape"]
            values = handle.get_tensor(key).float()
            want = expected_std(key, shape, header)
            got = values.std().item() if values.numel() > 1 else 0.0
            if want == 0.0 and torch.count_nonzero(values):
                problems.append(f"{key} should be zero-initialized")
            # Sampling noise of a std estimate is ~1/sqrt(2n): loose for an 80-value bias.
            elif want and abs(got / want - 1) > max(0.2, 4 / (2 * values.numel()) ** 0.5):
                problems.append(f"{key} std {got:.4g}, expected ~{want:.4g}")
            print(f"[prepare_pi05] fresh {key}: std {got:.4g} (init std {want:.4g})")
        lm_heads = [key for key in expected if key.endswith("lm_head.weight")]
        for key in lm_heads:
            got = handle.get_slice(key)[:2048].float().std().item()
            if not 0.018 <= got <= 0.022:
                problems.append(f"{key} rows 0-2047 std {got:.4g}, expected ~0.02")
            print(f"[prepare_pi05] fresh {key}[:2048]: std {got:.4g} (init std 0.02)")

        source = source_dir or (Path(provenance["derived_from"]["path"]) if provenance.get("derived_from") else None)
        if baked != "pretrained" and source is not None and (source / "model.safetensors").is_file():
            kept = [key for key in keys if key not in set(expected)]
            probes = [kept[0], kept[len(kept) // 2], kept[-1]] + [
                key for key in kept if "time_mlp" in key or key.endswith("embed_tokens.weight")][:2]
            with safe_open(str(source / "model.safetensors"), framework="pt") as original:
                for key in dict.fromkeys(probes):
                    rows = min(header[key]["shape"][0], 256)
                    if not torch.equal(handle.get_slice(key)[:rows], original.get_slice(key)[:rows]):
                        problems.append(f"{key} differs from the source {source}")
                    else:
                        print(f"[prepare_pi05] kept {key}: first {rows} rows equal the source")

    for suffix in ACTION_TENSORS:
        print(f"[prepare_pi05] {suffix}: {shapes[suffix]}")
    print(f"[prepare_pi05] action_init {baked}, seed {provenance.get('init_seed')}, "
          f"{len(expected)} fresh tensors, revision {provenance.get('revision')}, baked {provenance.get('baked_at')}")
    missing = pi05.unresolved_processor_steps(out_dir)
    if missing:
        problems.append(f"processor steps this LeRobot cannot build: {missing} (--align-processors)")
    if problems:
        raise SystemExit("[prepare_pi05] VERIFY FAILED:\n  " + "\n  ".join(problems))
    print("[prepare_pi05] verify OK")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--action-init",
        "--action_init",
        dest="action_init",
        choices=tuple(pi05.ACTION_INIT_BASES),
        default=pi05.DEFAULT_ACTION_INIT,
        help="Which variant to bake (default: %(default)s, the recipe's).",
    )
    parser.add_argument(
        "--out_dir",
        "--out-dir",
        dest="out_dir",
        type=Path,
        default=None,
        help="Where to write it (default: checkpoints/<the variant's directory>).",
    )
    parser.add_argument(
        "--source-dir",
        "--source_dir",
        dest="source_dir",
        type=Path,
        default=None,
        help="The pretrained bake a variant is derived from (default: checkpoints/pi05_base_a80); "
             "baked from the hub first when missing.",
    )
    parser.add_argument("--dataset-dir", type=Path,
                        help="Read state/action dimensions from a converted dataset.")
    parser.add_argument("--action-dim", type=int, help="Projection width (default: recipe width).")
    parser.add_argument("--state-dim", type=int, help="State tokenizer width (default: recipe width).")
    parser.add_argument("--seed", type=int, default=DEFAULT_INIT_SEED,
                        help="Seed of the fresh tensors (default: %(default)s); recorded in provenance.json.")
    parser.add_argument("--revision", default=None, help="Pin a specific hub revision.")
    writes = parser.add_mutually_exclusive_group()
    writes.add_argument("--force", action="store_true", help="Rebuild even if provenance.json exists.")
    writes.add_argument("--no-clobber", action="store_true",
                        help="Refuse to prepare an existing nonempty directory without provenance.json.")
    parser.add_argument("--verify", action="store_true", help="Check an existing bake and exit.")
    parser.add_argument("--align-processors", action="store_true",
                        help="Rename an existing bake's processor steps to this LeRobot's registry names, then verify.")
    parser.add_argument(
        "--skip_token_measurement",
        "--skip-token-measurement",
        dest="skip_token_measurement",
        action="store_true",
        help="Skip the tokenizer check when the gated repo is unreachable (not recommended).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    from dataclasses import replace
    if args.dataset_dir is not None:
        from ...data.schema import dimensions, read_info
        dimensions(read_info(args.dataset_dir))  # A typo must not silently bake the default width.
    config = pi05.TrainingConfig.for_dataset(args.dataset_dir)
    if args.dataset_dir and (args.action_dim is not None or args.state_dim is not None):
        raise ValueError("pass --dataset-dir or explicit dimensions, not both")
    config = replace(config,
                     max_action_dim=args.action_dim if args.action_dim is not None else config.max_action_dim,
                     max_state_dim=args.state_dim if args.state_dim is not None else config.max_state_dim)
    config.validate()
    action_init = args.action_init
    out_dir = (args.out_dir or pi05.base_dir_for(action_init, action_dim=config.max_action_dim)).expanduser().resolve()
    source_dir = (args.source_dir or pi05.base_dir_for("pretrained", action_dim=config.max_action_dim)).expanduser().resolve()

    if args.verify:
        verify(out_dir, config, action_init, args.source_dir)
        return
    if args.align_processors:
        # An existing bake whose processor names this LeRobot lacks; no re-download.
        align_processor_steps(out_dir)
        verify(out_dir, config, action_init, args.source_dir)
        return

    provenance_path = out_dir / pi05.PROVENANCE_FILENAME
    if provenance_path.is_file() and not args.force:
        baked = pi05.baked_action_init(json.loads(provenance_path.read_text(encoding="utf-8")))
        if baked != action_init:
            raise SystemExit(f"[prepare_pi05] {out_dir} holds the action_init={baked} bake, not "
                             f"{action_init}; choose another --out-dir, or --force to replace it")
        verify(out_dir, config, action_init, args.source_dir)
        print(f"[prepare_pi05] {out_dir} is already prepared (action_init={action_init}); "
              "pass --force to rebuild")
        return

    if args.no_clobber:
        for path in ([out_dir] if action_init == "pretrained" else [out_dir, source_dir]):
            if path.is_dir() and not (path / pi05.PROVENANCE_FILENAME).is_file() and any(path.iterdir()):
                raise SystemExit(f"[prepare_pi05] {path} has no provenance.json. "
                                 "Move the incomplete directory before retrying setup.")

    if action_init == "pretrained":
        bake_pretrained(out_dir, config, args)
        print("[prepare_pi05] the training log should now say 'All keys loaded successfully!'")
        return

    if not (source_dir / pi05.PROVENANCE_FILENAME).is_file():
        print(f"[prepare_pi05] no pretrained bake at {source_dir}: baking it from the hub first")
        bake_pretrained(source_dir, config, args)
    verify(source_dir, config, "pretrained")
    derive_variant(source_dir, out_dir, action_init, args.seed)
    verify(out_dir, config, action_init, source_dir)
    print("[prepare_pi05] the training log should now say 'All keys loaded successfully!'")


if __name__ == "__main__":
    main()
