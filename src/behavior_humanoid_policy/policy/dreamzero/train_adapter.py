"""DreamZero training on the repository's existing GR00T v2.1 datasets.

The dataset is *not* converted again.  DreamZero's LeRobot reader can resolve the numeric
``task_index`` column through ``meta/tasks.jsonl``.  The repository-owned ``g1_bh`` data
config names the GR00T modalities directly, including
``annotation.human.task_description``.
"""

from __future__ import annotations

from ...data.schema import WRIST_IMAGE_KEYS, WRIST_VIEWS, dimensions, read_info, sonic_action_ranges

import json
import math
import os
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Literal, Mapping

from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig
from ..checkpoints import CheckpointLayout
from ..gr00t.train_adapter import (
    ACTION_KEY,
    STATE_KEY,
    check_dataset as check_gr00t_dataset,
)
from ...paths import PACKAGE_ROOT, REPO_ROOT, SRC_ROOT
from ...training.noise import state_noise_std
from ...training.rate import checked_fps
from .checkpoint import LAYOUT, LORA_TARGETS, resume_checkpoint, training_settings, weight_files

UPSTREAM_COMMIT = "617f4c9be20fd222e25367c71834e7fce1919673"
EMBODIMENT_TAG = "psix_g1_sonic_neck"
DATA_CONFIG = "dreamzero/g1_bh"
VIDEO_KEYS = tuple(f"video.{view}" for view in WRIST_VIEWS)
TOKENIZER_REPO = "google/umt5-xxl"
BASE_REPO = "GEAR-Dreams/DreamZero-AgiBot"


def dreamzero_root(env: Mapping[str, str] = os.environ) -> Path:
    override = env.get("DREAMZERO_ROOT")
    if override:
        return Path(override).expanduser().absolute()
    return Path(env.get("BHP_REPO_ROOT") or REPO_ROOT).parent / "Psi0-DreamZero"


def dreamzero_python(env: Mapping[str, str] = os.environ) -> Path:
    override = env.get("DREAMZERO_PYTHON")
    if override:
        return Path(override).expanduser()
    return dreamzero_root(env) / ".venv-dreamzero" / "bin" / "python"


def dreamzero_home(env: Mapping[str, str] = os.environ) -> Path:
    override = env.get("DREAMZERO_HOME")
    if override:
        return Path(override).expanduser().absolute()
    if env.get("DATA_ROOT"):
        return Path(env["DATA_ROOT"]).expanduser().absolute() / "dreamzero_home"
    return REPO_ROOT / "checkpoints" / "dreamzero"


def model_env(env: Mapping[str, str]) -> dict[str, str]:
    home = dreamzero_home(env)
    cache = home / "cache"
    return dict(env, DREAMZERO_ROOT=str(dreamzero_root(env)), DREAMZERO_HOME=str(home),
                PSI_HOME=str(home), HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
                XDG_CACHE_HOME=str(cache))


def _model_path(env_name: str, dirname: str) -> str:
    return os.environ.get(env_name, str(dreamzero_home() / "cache" / "checkpoints" / dirname))


def _fail(message: str) -> None:
    raise ValueError(f"dreamzero preflight: {message}")


def _tokenizer_path() -> str:
    return _model_path("DREAMZERO_TOKENIZER_PATH", "umt5-xxl")


def _checked_tokenizer(path: Path, *, optional: bool = False) -> str | None:
    if (path / "tokenizer_config.json").is_file() and any(
        (path / name).is_file() for name in ("tokenizer.json", "spiece.model")
    ):
        return str(path)
    if optional:
        return None
    _fail(f"incomplete {TOKENIZER_REPO} tokenizer at {path}; rerun DreamZero setup")


def rollout_tokenizer() -> str | None:
    """Use the checkpoint's saved path only when the local cache is unavailable."""
    return _checked_tokenizer(
        Path(_tokenizer_path()).expanduser().absolute(), optional="DREAMZERO_TOKENIZER_PATH" not in os.environ
    )


def _hydra_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return "null"
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def _hydra_extra_args(args: list[str]) -> list[str]:
    """Accept both native Hydra overrides and this repo's ``--flag value`` form."""
    out: list[str] = []
    index = 0
    while index < len(args):
        token = str(args[index])
        if not token.startswith("--"):
            out.append(token)
            index += 1
            continue
        flag = token.removeprefix("--")
        if "=" in flag:
            out.append(flag)
            index += 1
            continue
        if index + 1 >= len(args) or str(args[index + 1]).startswith("--"):
            out.append(f"{flag}=true")
            index += 1
            continue
        out.append(f"{flag}={args[index + 1]}")
        index += 2
    return out


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    """DreamZero LoRA or full fine-tuning with four training workers."""

    RESUME_FLAG: ClassVar[str] = "--resume_from_checkpoint"
    TRAINER: ClassVar[str] = "dreamzero"
    NPROC_ENV: ClassVar[str] = "DREAMZERO_NPROC_PER_NODE"
    DATASET_FLAVOR: ClassVar[str] = "gr00t"
    CHECKPOINTS: ClassVar[CheckpointLayout] = LAYOUT
    SHARED_FLAGS: ClassVar[Mapping[str, str | None]] = {
        "wandb_disable_artifact": None,  # Trainer-specific controls, not a CLI flag.
        "seed": "--seed",
        "batch_size": "--per_device_train_batch_size",
        "steps": "--max_steps",
        "log_freq": "--logging_steps",
        "save_freq": "--save_steps",
        "wandb_project": "--wandb_project",
        "num_workers": "--training_args.dataloader_num_workers",
        "cudnn_deterministic": None,
        "eval_freq": None,
        "tolerance_s": None,
        "save_checkpoint": None,
        "use_policy_training_preset": None,
        "wandb_enable": None,
        "wandb_mode": None,
    }

    seed: int
    batch_size: int
    steps: int
    log_freq: int  # Steps between training metric reports.
    save_freq: int
    num_workers: int
    wandb_disable_artifact: bool | None  # Model artifacts are disabled through the trainer environment.
    wandb_project: str
    cudnn_deterministic: bool | None  # DreamZero enables deterministic algorithms itself.
    eval_freq: int | None  # No validation dataset is configured for task-only training.
    tolerance_s: float | None  # LeRobot video-timestamp knob; not exposed by DreamZero.
    save_checkpoint: bool | None  # save_freq controls DreamZero checkpointing.
    use_policy_training_preset: bool | None  # LeRobot-only setting.
    wandb_enable: bool | None  # report_to controls logging in DreamZero.
    wandb_mode: str | None  # DreamZero inherits WANDB_MODE from the environment.

    report_to: str = field(metadata={"flag": "--report_to"})  # Metric logger: wandb or none; model uploads stay disabled.

    num_gpus: int = field(metadata={"flag": None})
    train_architecture: Literal["lora", "full"] = field(metadata={"flag": "--train_architecture"})  # New runs use adapters; resumes retain their saved mode.
    lora_rank: int = field(metadata={"flag": "--action_head_cfg.config.lora_rank"})  # LoRA rank; used only in lora mode.
    lora_alpha: int = field(metadata={"flag": "--action_head_cfg.config.lora_alpha"})  # LoRA scaling alpha; used only in lora mode.
    #: Forward/backward passes accumulated per optimizer update.
    gradient_accumulation_steps: int = field(metadata={"flag": "--gradient_accumulation_steps"})
    #: Full-finetune learning rate used by the reference recipe.
    learning_rate: float = field(metadata={"flag": "--training_args.learning_rate"})
    warmup_ratio: float = field(metadata={"flag": "--training_args.warmup_ratio"})
    weight_decay: float = field(metadata={"flag": "--weight_decay"})  # AdamW weight decay.
    deepspeed: str = field(metadata={"flag": None})  # Bundled ZeRO config; CPU optimizer offload by default.
    num_frames: int = field(metadata={"flag": "--num_frames"})  # Nine observations become 17 latent video frames.
    max_chunk_size: int = field(metadata={"flag": "--max_chunk_size"})  # Maximum causal chunks represented per sample.
    action_horizon: int = field(metadata={"flag": "--action_horizon"})  # Actions predicted by each inference call.
    num_frame_per_block: int = field(metadata={"flag": "--num_frame_per_block"})  # Latent frames generated per causal block.
    num_action_per_block: int = field(metadata={"flag": "--num_action_per_block"})  # Action rows aligned to one causal block.
    num_state_per_block: int = field(metadata={"flag": "--num_state_per_block"})  # Current proprio sample per block.
    max_action_dim: int = field(metadata={"flag": "--max_action_dim"})  # Default; for_dataset reads the action width.
    max_state_dim: int = field(metadata={"flag": "--max_state_dim"})  # Default; for_dataset reads the state width.
    image_width: int = field(metadata={"flag": "--image_resolution_width"})
    image_height: int = field(metadata={"flag": "--image_resolution_height"})
    frame_seqlen: int = field(metadata={"flag": "--frame_seqlen"})
    bf16: bool = field(metadata={"flag": "--bf16"})  # Use bfloat16 model training.
    tf32: bool = field(metadata={"flag": "--tf32"})  # Allow TF32 matrix operations on L40S.
    state_noise: float = field(metadata={"flag": None})  # Normalized training-only proprio noise std; BHP_STATE_NOISE overrides.
    wan_path: str | None = field(metadata={"flag": None})
    tokenizer_path: str | None = field(metadata={"flag": "--tokenizer_path"})  # Local UMT5 tokenizer directory for offline runs.
    #: Local DreamZero-AgiBot initialization checkpoint.
    pretrained_model_path: str | None = field(metadata={"flag": "--pretrained_model_path"})

    def __post_init__(self) -> None:
        if self.wan_path is None:
            object.__setattr__(self, "wan_path", _model_path("DREAMZERO_WAN_PATH", "Wan2.1-I2V-14B-480P"))
        if self.tokenizer_path is None:
            object.__setattr__(self, "tokenizer_path", _tokenizer_path())
        if self.pretrained_model_path is None:
            object.__setattr__(self, "pretrained_model_path", _model_path("DREAMZERO_BASE_PATH", "DreamZero-AgiBot"))

    @classmethod
    def for_dataset(cls, dataset_root: Path | None):
        config = super().for_dataset(dataset_root)
        if dataset_root is None or not (Path(dataset_root) / "meta/info.json").is_file():
            return config
        info = read_info(dataset_root)
        if "observation.state" not in info.get("features", {}):
            return config
        state_dim, action_dim = dimensions(info)
        return replace(config, max_action_dim=action_dim, max_state_dim=state_dim)

    def validate(self) -> None:
        super().validate()
        if self.train_architecture not in {"lora", "full"}:
            raise ValueError("train_architecture must be lora or full")
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ValueError("lora_rank and lora_alpha must be positive")
        if self.num_gpus < 1:
            raise ValueError("num_gpus must be at least 1")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1")
        if self.deepspeed not in {"zero2", "zero2_offload", "zero3", "zero3_offload"}:
            raise ValueError("deepspeed must name a bundled zero2/zero3 configuration")
        if (self.num_frames - 1) != self.max_chunk_size * 8:
            raise ValueError("DreamZero requires num_frames == max_chunk_size * 8 + 1")
        if self.action_horizon != self.num_action_per_block:
            raise ValueError("action_horizon must equal num_action_per_block")
        if self.max_action_dim < 1 or self.max_state_dim < 1:
            raise ValueError("DreamZero state/action dimensions must be positive")
        if (self.image_height, self.image_width, self.frame_seqlen) != (224, 224, 784):
            raise ValueError("DreamZero needs 224x224 views and 784 visual tokens per 448x448 frame")
        if not math.isfinite(self.state_noise) or self.state_noise < 0:
            raise ValueError("state_noise must be finite and nonnegative")

    @classmethod
    def finalize_args(cls, pairs: list[str]) -> list[str]:
        """Turn ``--key value`` pairs into Hydra ``key=value`` tokens."""
        out: list[str] = []
        for index in range(0, len(pairs), 2):
            flag, value = pairs[index : index + 2]
            out.append(f"{flag.removeprefix('--')}={value}")
        return out

    @classmethod
    def executable(cls, num_gpus: int) -> list[str]:
        return [
            str(dreamzero_python()),
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={num_gpus}",
        ]

    @classmethod
    def config_from_overrides(cls, values: Mapping[str, str]) -> "TrainingConfig":
        """Materialize exactly the settings sent to Hydra for validation/preflight."""
        defaults = cls()
        kwargs = {}
        for item in fields(defaults):
            flag = cls.SHARED_FLAGS.get(item.name, item.metadata.get("flag"))
            if not flag:
                continue
            key = flag.removeprefix("--")
            if key not in values:
                continue
            raw = values[key]
            default = getattr(defaults, item.name)
            if isinstance(default, bool):
                if raw not in {"true", "false"}:
                    raise ValueError(f"{key} must be true or false")
                value = raw == "true"
            elif isinstance(default, int):
                value = int(raw)
            elif isinstance(default, float):
                value = float(raw)
            else:
                value = raw
            kwargs[item.name] = value
        config = cls(**kwargs)
        config.validate()
        return config

    @staticmethod
    def command_values(command: list[str]) -> dict[str, str]:
        return dict(token.lstrip("+").split("=", 1) for token in command if "=" in token)

    @classmethod
    def build_command(
        cls,
        *,
        dataset_root: Path | None,
        output_dir: Path,
        job_name: str,
        recipe_args: list[str],
        extra_args: list[str],
        num_gpus: int | None = None,
    ) -> list[str]:
        if dataset_root is None:
            raise ValueError("dreamzero needs --dataset")
        defaults = cls.for_dataset(dataset_root)
        overrides = cls.finalize_args(recipe_args) + _hydra_extra_args(extra_args)
        values = cls.command_values(overrides)
        groups = sonic_action_ranges(defaults.max_action_dim)
        info_path = Path(dataset_root) / "meta/info.json"
        if any(key in {"fps", "train_dataset.fps"} or key.startswith(("fps.", "train_dataset.fps."))
               for key in values):
            raise ValueError("DreamZero derives fps from the training dataset")
        if "num_views" in values or "modality_config_bh.video.modality_keys" in values:
            raise ValueError("DreamZero trains on the left eye and both wrists")
        if info_path.is_file():
            info = read_info(dataset_root)
            fps = checked_fps(info.get("fps"), info_path)
            for key in WRIST_IMAGE_KEYS:
                video = info.get("features", {}).get(key, {})
                video_fps = (video.get("video_info") or video.get("info") or {}).get("video.fps", fps)
                if video_fps != fps:
                    raise ValueError(f"{info_path}: {key} video.fps {video_fps} disagrees with dataset fps {fps}")
            if fps != 50:  # g1_bh.yaml's default for looking up frames by timestamp
                values[f"fps.{EMBODIMENT_TAG}"] = str(fps)
            if "action" in info.get("features", {}):
                _, width = dimensions(info)
                groups = sonic_action_ranges(width)
        values["modality_config_bh.action.modality_keys"] = "[" + ",".join("action." + key for key in groups) + "]"
        values["bh_action_normalization_modes"] = "{" + ",".join(
            f"action.{key}:min_max" for key in groups) + "}"
        explicit = cls.command_values(_hydra_extra_args(extra_args))
        for short in ("lora_rank", "lora_alpha"):
            if short in explicit:
                key = f"action_head_cfg.config.{short}"
                values[key] = explicit[key] = explicit.pop(short)
                values.pop(short, None)
        selected = values.pop("resume_from_checkpoint", None)
        checkpoint = Path(selected).expanduser().resolve() if selected else resume_checkpoint(output_dir)
        if checkpoint is not None:
            from .checkpoint import resumable
            if not resumable(checkpoint):
                raise ValueError(f"Incomplete DreamZero resume checkpoint: {checkpoint}")
        saved = training_settings(checkpoint or output_dir)
        if saved.get("num_views") not in (None, len(VIDEO_KEYS)):
            raise ValueError("DreamZero wrist training needs a new run for a single-view checkpoint")
        protected = {
            "train_architecture": "train_architecture",
            "lora_rank": "action_head_cfg.config.lora_rank",
            "lora_alpha": "action_head_cfg.config.lora_alpha",
            "lora_target_modules": "action_head_cfg.config.lora_target_modules",
            "pretrained_model_path": "pretrained_model_path",
        }
        for name, key in protected.items():
            if name not in saved or saved[name] is None:
                continue
            old = _hydra_value(saved[name])
            if key in explicit and explicit[key].strip("\"'") != old.strip("\"'"):
                raise ValueError(f"Cannot resume DreamZero with different {name}; use a new output directory")
            values[key] = old
        values.setdefault("train_architecture", defaults.train_architecture)
        values.setdefault("pretrained_model_path", str(defaults.pretrained_model_path))
        values.setdefault("tokenizer_path", str(defaults.tokenizer_path))
        values.setdefault("action_head_cfg.config.lora_rank", str(defaults.lora_rank))
        values.setdefault("action_head_cfg.config.lora_alpha", str(defaults.lora_alpha))
        values.setdefault("action_head_cfg.config.lora_target_modules", LORA_TARGETS)
        # A comma-separated string must be quoted to avoid Hydra sweep syntax.
        targets = values["action_head_cfg.config.lora_target_modules"].strip("\"'")
        if targets != LORA_TARGETS:
            raise ValueError(f"DreamZero LoRA targets must be {LORA_TARGETS}")
        values["action_head_cfg.config.lora_target_modules"] = json.dumps(targets)
        effective = cls.config_from_overrides(values)
        mode = effective.train_architecture
        for key, expected in {
            "action_head_cfg.config.train_architecture": mode,
            "save_lora_only": str(mode == "lora").lower(),
            "action_head_cfg.config.defer_lora_injection": str(mode == "lora").lower(),
            "action_head_cfg.config.skip_component_loading": "true",
        }.items():
            if key in explicit and explicit[key] != expected:
                raise ValueError(f"{key} is derived from train_architecture={mode}")
            values[key] = expected
        if num_gpus is None:
            num_gpus = defaults.launch_gpus()
        root = dreamzero_root()
        experiment = root / "src" / "dreamzero" / "groot" / "vla" / "experiment" / "experiment.py"
        noise_entry = PACKAGE_ROOT / "training/noise.py"
        deepspeed = root / "src" / "dreamzero" / "groot" / "vla" / "configs" / "deepspeed" / f"{defaults.deepspeed}.json"
        command = cls.executable(num_gpus)
        command.extend([str(noise_entry), "dreamzero", str(experiment)])
        command.extend(
            [
                f"report_to={effective.report_to}",
                f"data={DATA_CONFIG}",
                "model=dreamzero/vla",
                "model/dreamzero/action_head=wan_flow_matching_action_tf",
                "model/dreamzero/transform=dreamzero_cotrain",
                f"num_views={len(VIDEO_KEYS)}",
                f"image_resolution_width={defaults.image_width}",
                f"image_resolution_height={defaults.image_height}",
                f"frame_seqlen={defaults.frame_seqlen}",
                "relative_action=false",
                "save_strategy=steps",
                "save_total_limit=5",
                "upload_checkpoints=false",
                "eval_bf16=true",
                "dataloader_pin_memory=true",
                "++val_dataset=null",
                f"g1_bh_data_root={Path(dataset_root).expanduser().resolve()}",
                f"output_dir={Path(output_dir).expanduser().resolve()}",
                f"wandb_group={job_name}",
                f"training_args.deepspeed={deepspeed}",
                f"dit_version={defaults.wan_path}",
                f"text_encoder_pretrained_path={defaults.wan_path}/models_t5_umt5-xxl-enc-bf16.pth",
                f"image_encoder_pretrained_path={defaults.wan_path}/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                f"vae_pretrained_path={defaults.wan_path}/Wan2.1_VAE.pth",
            ]
        )
        # Collapse overrides so no duplicate Hydra keys can disagree with metadata.
        prefix = [token for token in command if "=" not in token or token.startswith("--")]
        fixed = cls.command_values([token for token in command if not token.startswith("--")])
        fixed.update(values)
        for key, value in fixed.items():
            plus = "++" if key in {"val_dataset", "action_head_cfg.config.train_architecture", "action_head_cfg.config.skip_component_loading", "action_head_cfg.config.defer_lora_injection"} or any(t.startswith("+") and t.lstrip("+").startswith(key + "=") for t in overrides) else ""
            prefix.append(f"{plus}{key}={value}")
        command = prefix
        if checkpoint:
            command.append(f"++resume_from_checkpoint={checkpoint}")
        return command

    @classmethod
    def run_cwd(cls, output_dir: Path) -> Path:
        return dreamzero_root()

    @classmethod
    def run_env(cls, env: Mapping[str, str]) -> dict[str, str]:
        out = model_env(super().run_env(env))
        out.setdefault("BHP_STATE_NOISE", str(cls().state_noise))
        state_noise_std(out)
        root = dreamzero_root(out)
        pythonpath = [str(SRC_ROOT), str(root / "src" / "dreamzero"), str(root / "src")]
        if out.get("PYTHONPATH"):
            pythonpath.append(out["PYTHONPATH"])
        out["PYTHONPATH"] = os.pathsep.join(pythonpath)
        out.setdefault("PYTHONUNBUFFERED", "1")
        out.setdefault("TOKENIZERS_PARALLELISM", "false")
        out.setdefault("TORCH_COMPILE_DISABLE", "1")
        out.setdefault("HYDRA_FULL_ERROR", "1")
        out.setdefault("ATTENTION_BACKEND", "FA2")
        out.setdefault("OMP_NUM_THREADS", "8")
        return out

    def for_command(self, extra_args: list[str], command: list[str]) -> "TrainingConfig":
        return replace(self.config_from_overrides(self.command_values(command)), num_gpus=self.num_gpus)

    def prepare_run(self, dataset_root: Path, run_dir: Path, command: list[str], *,
                    resuming: bool) -> dict[str, str]:
        run_env = super().prepare_run(dataset_root, run_dir, command, resuming=resuming)
        run_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = run_dir / "dreamzero_run_metadata.json"
        metadata = {
            "policy": "dreamzero",
            "created_at": datetime.now().astimezone().isoformat(),
            "dataset": str(dataset_root),
            "state_noise_normalized_std": float(run_env["BHP_STATE_NOISE"]),
            "dreamzero_root": run_env.get("DREAMZERO_ROOT", os.environ.get("DREAMZERO_ROOT", "")),
            "command": command,
            "training": {
                "train_architecture": self.train_architecture,
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "lora_target_modules": LORA_TARGETS,
                "pretrained_model_path": self.pretrained_model_path,
                "save_lora_only": self.train_architecture == "lora",
            },
        }
        if metadata_path.is_file():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            if previous.get("state_noise_normalized_std") != metadata["state_noise_normalized_std"]:
                raise ValueError(
                    "refusing to resume DreamZero with a different BHP_STATE_NOISE: "
                    f"{previous.get('state_noise_normalized_std')} -> "
                    f"{metadata['state_noise_normalized_std']}"
                )
        else:
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return run_env

    def preflight(self, dataset_root: Path) -> None:
        root = dreamzero_root()
        entry = root / "src" / "dreamzero" / "groot" / "vla" / "experiment" / "experiment.py"
        if not entry.is_file():
            _fail(f"no pinned Psi0/DreamZero checkout at {root}; run src/behavior_humanoid_policy/policy/dreamzero/setup_env.sh")
        if not dreamzero_python().is_file():
            _fail(f"no DreamZero interpreter at {dreamzero_python()}; run src/behavior_humanoid_policy/policy/dreamzero/setup_env.sh")
        config = root / "src" / "dreamzero" / "groot" / "vla" / "configs" / "data" / "dreamzero" / "g1_bh.yaml"
        bundled = Path(__file__).with_name("configs") / "g1_bh.yaml"
        if not config.is_file() or config.read_bytes() != bundled.read_bytes():
            _fail(f"install the current G1 camera config at {config} with scripts/setup_env.sh --policy dreamzero")
        _checked_tokenizer(Path(str(self.tokenizer_path)))
        # The recipe forces skip_component_loading. AgiBot supplies the Wan tensors.
        base = Path(str(self.pretrained_model_path))
        try:
            for shard in weight_files(base):
                if not shard.stat().st_size:
                    raise ValueError(f"empty shard {shard}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            _fail(f"incomplete {BASE_REPO} at {base}: {exc}; rerun DreamZero setup")
        check_dataset(Path(dataset_root), action_horizon=self.action_horizon, check_files=True)


def check_dataset(dataset_root: Path, *, action_horizon: int = 32, check_files: bool = True) -> None:
    """Validate the GR00T tree plus DreamZero's language and temporal requirements."""
    root = Path(dataset_root)
    check_gr00t_dataset(root)
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    modality = json.loads((meta / "modality.json").read_text(encoding="utf-8"))
    annotation = (modality.get("annotation") or {}).get("human.task_description")
    if not isinstance(annotation, dict) or annotation.get("original_key") != "task_index":
        _fail("meta/modality.json must map annotation.human.task_description to task_index")
    tasks = []
    for line in (meta / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            text = str(record.get("task") or "").strip()
            if not text:
                _fail("meta/tasks.jsonl contains an empty task instruction")
            tasks.append((int(record["task_index"]), text))
    if not tasks:
        _fail("meta/tasks.jsonl contains no task instructions")
    features = info.get("features") or {}
    state_dim, action_dim = dimensions(info)
    for key, width in ((STATE_KEY, state_dim), (ACTION_KEY, action_dim)):
        if list((features.get(key) or {}).get("shape") or []) != [width]:
            _fail(f"meta/info.json feature {key!r} must have shape [{width}]")
    for key in WRIST_IMAGE_KEYS:
        if features[key].get("shape") != [224, 224, 3]:
            _fail(f"meta/info.json feature {key!r} must have shape [224, 224, 3]")
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    total = sum(int(ep.get("length") or 0) for ep in episodes)
    if total != int(info.get("total_frames") or -1):
        _fail(f"episode lengths sum to {total}, but meta/info.json declares {info.get('total_frames')}")
    short = [int(ep["episode_index"]) for ep in episodes if int(ep.get("length") or 0) < action_horizon]
    if short:
        _fail(f"episodes {short[:5]} are shorter than DreamZero's {action_horizon}-frame window")
    if not check_files:
        return
    chunk_size = int(info.get("chunks_size") or 0)
    if chunk_size <= 0:
        _fail("meta/info.json chunks_size must be positive")
    data_pattern = str(info.get("data_path") or "")
    video_pattern = str(info.get("video_path") or "")
    try:
        import av
        import pyarrow.parquet as pq
    except ImportError as error:
        _fail(f"checking episode frame counts requires pyarrow and av: {error}")
    task_indices = {index for index, _text in tasks}

    def episode_path(episode_index: int, pattern: str, kind: str, **kwargs) -> Path:
        try:
            path = root / pattern.format(
                episode_index=episode_index, episode_chunk=episode_index // chunk_size, **kwargs
            )
        except (KeyError, ValueError) as error:
            _fail(f"invalid {kind} path template {pattern!r}: {error}")
        if not path.is_file():
            _fail(f"episode {episode_index} is missing {kind}: {path}")
        return path

    for ep in episodes:
        episode_index = int(ep["episode_index"])
        expected_length = int(ep.get("length") or 0)
        parquet = pq.ParquetFile(episode_path(episode_index, data_pattern, "parquet"))
        if parquet.metadata.num_rows != expected_length:
            _fail(
                f"episode {episode_index} metadata length is {expected_length}, but its "
                f"parquet has {parquet.metadata.num_rows} rows"
            )
        table = parquet.read(columns=["task_index"])
        used_tasks = {int(value.as_py()) for value in table.column("task_index").unique()}
        unknown = sorted(used_tasks - task_indices)
        if unknown:
            _fail(
                f"episode {episode_index} uses task_index {unknown}, absent from meta/tasks.jsonl"
            )
        for key in WRIST_IMAGE_KEYS:
            path = episode_path(episode_index, video_pattern, key, video_key=key)
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                video_frames = int(stream.frames or 0)
                if video_frames <= 0:
                    video_frames = sum(1 for _frame in container.decode(video=0))
            if video_frames != expected_length:
                _fail(
                    f"episode {episode_index} metadata length is {expected_length}, but its "
                    f"{key} video has {video_frames} frames"
                )
