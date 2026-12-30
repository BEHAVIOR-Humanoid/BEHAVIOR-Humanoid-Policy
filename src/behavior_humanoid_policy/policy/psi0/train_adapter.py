"""Ψ₀ (Psi-0) training configuration.

EXPERIMENT: finetune USC PSI Lab's Ψ₀ (arXiv 2603.12263, Apache-2.0) on this repo's
80-D SONIC action space. Ψ₀ drives whole-body control through SONIC, the same controller
this project's data is built on, and its SONIC action label splits at indices **64 and
78** -- latent SONIC (64), hand joints (14), optional neck (2). That is exactly this
repo's ``sonic_token(64) + hand_left(7) + hand_right(7) + neck(2)``, in the same order.
Ψ₀ even ships a production recipe at this width:
``scripts/train/psi0/finetune-sonic-neck-realsense.sh`` is ``--model.action-dim=80``.
We differ from it only in ``odim`` (48 vs 45 -- our extra ``projected_gravity(3)``) and
``action_chunk_size`` (50 vs 30, to keep a 1.0 s horizon at this repo's 50 Hz).

Ψ₀ is **not** a LeRobot policy, so unlike every other recipe here this one does not
serialize into ``lerobot-train``. It owns its whole argv (``build_command``) and runs
Ψ₀'s own ``scripts/train.py`` in a separate interpreter. Four invariants this file exists
to protect:

1. **The config module is ``finetune_sonic_psi0_config``, never ``finetune_real_psi0_config``.**
   The "real" variant binds ``ActionStateTransform``, whose ``denormalize_L1_action_err``
   carries ``assert avg_action_errors_denormed.shape[-1] == 36`` ("hardcoded to the G1
   36-D"). Once validation is enabled, ``FinetuneTrainer.evaluate()`` runs at
   ``global_step % validation_steps == 0``, i.e. on the first step, so at ``action_dim=80``
   it dies minutes in.

2. **``stat_path`` must be ABSOLUTE.** ``SonicActionStateTransform`` subclasses
   ``FieldTransform``, not ``ActionStateTransform``, so ``LerobotDataConfig.load_stats``
   skips it (``if not isinstance(self.transform.field, ActionStateTransform): return self``)
   and the *only* loader is its own ``model_post_init`` -> ``resolve_path(stat_path)``.
   That resolves against cwd / asset dir / ``DATA_HOME`` / ``PSI_HOME``, **not** against
   ``root_dir/train_repo_ids[0]``. A path that misses returns silently with
   ``action_min=None``, and training dies at the first batch. ``preflight`` checks it.

3. **``pad_state_dim``/``pad_action_dim`` must be set, not left None.**
   ``finetune_sonic_psi0_config``'s validator asserts ``repack.pad_* == field.pad_*``,
   ``model.odim == repack.pad_state_dim`` and
   ``model.action_chunk_size == repack.action_chunk_size``, unconditionally.

4. **No bake script, unlike pi0.5.** ``FinetuneTrainer.init_models()`` compares
   ``dec_pos.shape[0]`` against ``action_chunk_size`` and
   ``action_proj_out.linear.weight.shape[0]`` against ``action_dim``; on mismatch it loads
   only ``transformer_blocks.*`` and re-initializes ``obs_proj``/``action_proj_in``/
   ``action_proj_out``/``dec_pos`` (~405 k params, 0.08%). Our 50/80 differs from the
   pretrained header's 30/36 by design, so the log line ``"action header size mismatch,
   only loaded transformer blocks"`` is EXPECTED -- its absence is the anomaly.
"""

from __future__ import annotations

from ...data.schema import WRIST_IMAGE_KEYS, dimensions, psi0_widths, read_info

import json
import os
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Mapping

from ...paths import PACKAGE_ROOT, REPO_ROOT
from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig, arg_value, dataset_total_frames
from ..checkpoints import CheckpointLayout
from .split import validation_root

#: The tyro config module, passed as a BARE POSITIONAL immediately after scripts/train.py.
CONFIG_MODULE = "finetune_sonic_psi0_config"
IMAGE_KEYS = ("observation.images.egocentric", *WRIST_IMAGE_KEYS[1:])
IMAGE_KEYS_FLAG = "--data.transform.repack.image-keys"

#: Upstream weights (~6.3 GB), downloaded by setup_env.sh.
PRETRAINED_REPO_ID = "USC-PSI-Lab/psi-model"
VLM_CHECKPOINT = "psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k"
ACTION_HEADER_CHECKPOINT = "psi0/postpre.1by1.pad36.2601131206.ckpt.he30k"

# Weights live beside pi0.5's baked checkpoint, under the repo's gitignored
# checkpoints/. Datasets are stored separately; keeping model weights here means one
# place to look.
DEFAULT_CHECKPOINT_ROOT = str(REPO_ROOT / "checkpoints")


def psi0_root() -> Path:
    """The Ψ₀ checkout. Sibling of this repo by default; PSI0_ROOT overrides."""
    override = os.environ.get("PSI0_ROOT")
    if override:
        return Path(override).expanduser()
    return REPO_ROOT.parent / "Psi0"


def psi0_python() -> Path:
    """Use PSI0_PYTHON or the checkout's .venv."""
    override = os.environ.get("PSI0_PYTHON")
    if override:
        return Path(override).expanduser()
    venv = psi0_root() / ".venv"
    python = venv / "bin" / "python"
    if (venv.exists() or venv.is_symlink()) and (not python.is_file() or not os.access(python, os.X_OK)):
        _fail(f"{python} is missing or not executable. Restore its base Python or set PSI0_PYTHON.")
    return python


def checkpoint_root() -> Path:
    return Path(os.environ.get("PSI0_CHECKPOINT_ROOT", DEFAULT_CHECKPOINT_ROOT)).expanduser()


def _fail(message: str) -> None:
    raise ValueError(f"psi0 preflight: {message}")


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    """Ψ₀ finetuning recipe. Values here feed both the local and SBATCH launchers."""

    TRAINER: ClassVar[str] = "psi0"
    NPROC_ENV: ClassVar[str] = "PSI0_NPROC_PER_NODE"
    CHECKPOINTS: ClassVar[CheckpointLayout] = CheckpointLayout("ckpt_", ("*/checkpoints/", "*/*/checkpoints/"))

    #: Shared knob -> Ψ₀ flag. ``None`` means Ψ₀ has no equivalent and the field is
    #: never emitted; those fields are redeclared as ``None`` below.
    SHARED_FLAGS: ClassVar[Mapping[str, str | None]] = {
        "wandb_disable_artifact": None,  # Trainer-specific controls, not a CLI flag.
        "seed": "--seed",
        "batch_size": "--train.train_batch_size",
        "steps": "--train.max_training_steps",
        "eval_freq": "--train.validation_steps",
        "log_freq": "--log.log_freq",
        "save_freq": "--train.checkpointing_steps",
        "wandb_project": "--wandb.project",
        # Loader field supplied by patches/0001; consumed by upstream finetune.py.
        "num_workers": "--data.num_workers",
        # No upstream equivalent for the remaining shared fields.
        "cudnn_deterministic": None,
        "tolerance_s": None,
        "save_checkpoint": None,
        "use_policy_training_preset": None,
        "wandb_enable": None,
        "wandb_mode": None,
    }

    #: An interrupted run continues from a checkpoints/ckpt_<step> through ``resume_from``.
    RESUMABLE: ClassVar[bool] = True

    batch_size: int
    steps: int
    epochs: float | None
    save_freq: int
    eval_freq: int
    log_freq: int  # >=1; steps between console/W&B metric reports.
    wandb_disable_artifact: bool | None  # Model artifacts are disabled through the trainer environment.
    wandb_project: str

    # --- Loader workers and unsupported shared fields ---
    cudnn_deterministic: bool | None  # No Ψ₀ equivalent; leave None.
    num_workers: int
    num_gpus: int = field(metadata={"flag": None})
    tolerance_s: float | None  # No Ψ₀ equivalent; leave None.
    save_checkpoint: bool | None  # No Ψ₀ equivalent; checkpointing_steps controls it instead.
    use_policy_training_preset: bool | None  # LeRobot-only concept; leave None.
    wandb_enable: bool | None  # Ψ₀ switches W&B on through report_to instead.

    train_name: str = field(metadata={"flag": "--train.name"})  # Selects FinetuneTrainer; "sonic" is deprecated upstream.
    data_parallel: str = field(metadata={"flag": "--train.data_parallel"})  # ddp/deepspeed/fsdp; deepspeed hardcodes ZeRO-3, pure overhead on one GPU.
    mixed_precision: str = field(metadata={"flag": "--train.mixed_precision"})  # bf16/fp16/no.
    gradient_accumulation_steps: int = field(metadata={"flag": "--train.gradient_accumulation_steps"})
    learning_rate: float = field(metadata={"flag": "--train.learning_rate"})
    warmup_steps: int = field(metadata={"flag": "--train.warmup_steps"})  # Linear warmup before cosine decay.
    warmup_ratio: str = field(metadata={"flag": "--train.warmup_ratio"})
    lr_scheduler_type: str = field(metadata={"flag": "--train.lr_scheduler_type"})  # cosine/linear/constant.
    weight_decay: float = field(metadata={"flag": "--train.lr_scheduler_kwargs.weight_decay"})  # AdamW weight decay.
    betas: tuple[float, float] = field(metadata={"flag": "--train.lr_scheduler_kwargs.betas", "psi0": "tuple"})  # AdamW betas; emitted as two tokens.
    max_grad_norm: float = field(metadata={"flag": "--train.max_grad_norm"})  # Gradient clipping norm.
    max_checkpoints_to_keep: int = field(metadata={"flag": "--train.max_checkpoints_to_keep"})  # Keep all five checkpoints (~10 GB each).
    val_num_batches: int = field(metadata={"flag": "--train.val_num_batches"})  # Batches per validation pass.
    val_batch_size: int = field(metadata={"flag": "--train.val_batch_size"})  # Validation batch size.
    report_to: str = field(metadata={"flag": "--log.report_to"})  # "wandb", "tensorboard", or None to disable.

    # --- Repack: how the split columns become one 80-D action ---
    dataset_name: str = field(metadata={"flag": "--data.transform.repack.dataset-name"})  # Tags the batch; shows up in the eval metric names.
    repack_action_chunk_size: int = field(metadata={"flag": "--data.transform.repack.action-chunk-size"})  # Validator: must equal action_chunk_size.
    repack_pad_action_dim: int = field(metadata={"flag": "--data.transform.repack.pad-action-dim"})  # Must equal action_dim; a no-op pad at 80.
    repack_pad_state_dim: int = field(metadata={"flag": "--data.transform.repack.pad-state-dim"})  # Must equal odim; must be set, not None.
    num_past_frames: int = field(metadata={"flag": "--data.transform.repack.num-past-frames"})  # 0 = current frame only.

    action_keys: tuple[str, ...] = field(metadata={"flag": "--data.transform.repack.action-keys", "psi0": "tuple"})  # Dataset action columns in concatenation order; for_dataset omits an absent neck.
    stat_action_keys: tuple[str, ...] = field(metadata={"flag": "--data.transform.field.stat-action-keys", "psi0": "tuple"})  # Normalization columns in the same order as action_keys; derived from the dataset.

    @classmethod
    def for_dataset(cls, dataset_root: Path | None):
        config = super().for_dataset(dataset_root)
        if dataset_root is None or not (Path(dataset_root) / "meta/info.json").is_file():
            return config
        info = read_info(dataset_root)
        if "action.body_token" not in info.get("features", {}):
            return config
        widths = psi0_widths(info)
        state_dim, action_dim = dimensions(info)
        keys = ("action.body_token", "action[:14]") + (("action.neck",) if "action.neck" in widths else ())
        return replace(config, action_dim=action_dim, odim=state_dim,
                       repack_pad_action_dim=action_dim, field_pad_action_dim=action_dim,
                       repack_pad_state_dim=state_dim, field_pad_state_dim=state_dim,
                       action_keys=keys, stat_action_keys=keys)

    action_norm_type: str = field(metadata={"flag": "--data.transform.field.action_norm_type"})  # "bounds" (min/max) or "bounds_q99" (q01/q99).
    field_pad_action_dim: int = field(metadata={"flag": "--data.transform.field.pad-action-dim"})  # Validator: must equal repack_pad_action_dim.
    field_pad_state_dim: int = field(metadata={"flag": "--data.transform.field.pad-state-dim"})  # Validator: must equal repack_pad_state_dim.
    normalize_state: bool = field(metadata={"flag": "--data.transform.field.normalize-state", "psi0": "flag"})  # Min-max the 48-D state to [-1,1] too.

    # --- Images. New runs use 224x224; checkpoint configs pin historical geometry. ---
    img_aug: bool = field(metadata={"flag": "--data.transform.model.img-aug", "psi0": "flag"})  # Photometric augmentation.
    resize_size: tuple[int, int] = field(metadata={"flag": "--data.transform.model.resize.size", "psi0": "tuple"})  # (h, w); a plain squash, aspect not preserved.
    center_crop_size: tuple[int, int] = field(metadata={"flag": "--data.transform.model.center_crop.size", "psi0": "tuple"})  # (h, w); a no-op when equal to resize_size.

    noise_scheduler: str = field(metadata={"flag": "--model.noise-scheduler"})  # Flow matching; Ψ₀'s action expert is trained this way.
    train_diffusion_steps: int = field(metadata={"flag": "--model.train-diffusion-steps"})  # Sampled timesteps during training.
    eval_diffusion_steps: int = field(metadata={"flag": "--model.eval-diffusion-steps"})  # Denoising steps at inference; 10 is their default.
    n_conditions: int = field(metadata={"flag": "--model.n_conditions"})  # Extra conditioning tokens; 0 for the SONIC recipes.
    action_dim: int = field(metadata={"flag": "--model.action-dim"})  # == dataset action width (64 token + 14 hands + 2 neck).
    odim: int = field(metadata={"flag": "--model.odim"})  # == dataset state width (29 body + 14 hands + 2 neck + 3 gravity).
    action_chunk_size: int = field(metadata={"flag": "--model.action-chunk-size"})  # Tp; 1.0 s at this repo's 50 Hz.
    action_exec_horizon: int = field(metadata={"flag": "--model.action-exec-horizon"})  # Ta; 1..action_chunk_size, actions executed per forward pass.
    observation_horizon: int = field(metadata={"flag": "--model.observation-horizon"})  # To; past frames fed to the VLM.
    view_feature_dim: int = field(metadata={"flag": "--model.view_feature_dim"})  # Qwen3-VL-2B out_hidden_size; changing it breaks the backbone.
    rtc: bool = field(metadata={"flag": "--model.rtc", "psi0": "flag"})  # Real-time chunking. Off: their own 80-D recipe passes --model.no-rtc, and RTC masks a delay-length prefix out of the loss.
    max_delay: int = field(metadata={"flag": "--model.max-delay"})  # Only read when rtc is on; ~0.27 s at 50 Hz, their 8/30 scaled.

    # --- Weights. None drops the flag, and Ψ₀ then builds RANDOM weights. ---
    model_name_or_path: str | None = field(metadata={"flag": "--model.model_name_or_path"})  # VLM backbone checkpoint; None resolves to the downloaded pre.fast.* dir.
    pretrained_action_header_path: str | None = field(metadata={"flag": "--model.pretrained-action-header-path"})  # Action expert; None resolves to the downloaded postpre.* dir.

    def __post_init__(self) -> None:
        if self.model_name_or_path is None:
            object.__setattr__(self, "model_name_or_path", str(checkpoint_root() / VLM_CHECKPOINT))
        if self.pretrained_action_header_path is None:
            object.__setattr__(
                self,
                "pretrained_action_header_path",
                str(checkpoint_root() / ACTION_HEADER_CHECKPOINT),
            )

    def validate(self) -> None:
        super().validate()
        if self.num_workers < 1:
            raise ValueError("num_workers must be at least 1 (Psi0 uses persistent workers)")
        if self.action_dim != self.repack_pad_action_dim or self.action_dim != self.field_pad_action_dim:
            raise ValueError(
                f"action_dim={self.action_dim} must equal repack_pad_action_dim="
                f"{self.repack_pad_action_dim} and field_pad_action_dim="
                f"{self.field_pad_action_dim}; finetune_sonic_psi0_config asserts this"
            )
        if self.odim != self.repack_pad_state_dim or self.odim != self.field_pad_state_dim:
            raise ValueError(
                f"odim={self.odim} must equal repack_pad_state_dim={self.repack_pad_state_dim} "
                f"and field_pad_state_dim={self.field_pad_state_dim}"
            )
        if self.action_chunk_size != self.repack_action_chunk_size:
            raise ValueError(
                f"action_chunk_size={self.action_chunk_size} must equal "
                f"repack_action_chunk_size={self.repack_action_chunk_size}"
            )
        if not 0 < self.action_exec_horizon <= self.action_chunk_size:
            raise ValueError("action_exec_horizon must be in 1..action_chunk_size")
        if self.rtc and self.max_delay >= self.action_chunk_size:
            raise ValueError("max_delay must be smaller than action_chunk_size when rtc is on")
        if self.action_norm_type not in {"bounds", "bounds_q99"}:
            raise ValueError("action_norm_type must be bounds or bounds_q99")
        if self.data_parallel not in {"ddp", "deepspeed", "fsdp"}:
            raise ValueError("data_parallel must be ddp, deepspeed or fsdp")

    @classmethod
    def finalize_args(cls, pairs: list[str]) -> list[str]:
        """Rewrite the two forms tyro does not take as ``(flag, value)`` pairs.

        Driven by the same ``metadata["psi0"]`` tag that produced the pair, so the two
        never drift. Everything else passes through, which keeps the strict pair
        invariant true for the recipe's own output (``policy_cli_args``) while letting
        the final command carry 1- and 3-token args.
        """
        kinds = {
            item.metadata["flag"]: item.metadata.get("psi0")
            for item in fields(cls)
            if "flag" in item.metadata
        }
        out: list[str] = []
        for index in range(0, len(pairs), 2):
            flag, value = pairs[index], pairs[index + 1]
            kind = kinds.get(flag)
            if kind == "flag":
                # tyro spells a false boolean by negating the LAST path segment.
                if value == "true":
                    out.append(flag)
                else:
                    head, _, tail = flag.rpartition(".")
                    prefix = f"{head}." if head else ""
                    out.append(f"{prefix}no-{tail.lstrip('-')}" if head else f"--no-{flag[2:]}")
            elif kind == "tuple":
                out.append(flag)
                out.extend(str(item) for item in json.loads(value))
            else:
                out.extend([flag, value])
        return out

    @classmethod
    def resume_args(cls, checkpoint: str) -> list[str]:
        """Ψ₀'s trainer loads model, optimizer, scheduler and RNG from a ckpt_<step> and continues at that step."""
        return ["--train.resume_from_checkpoint", str(checkpoint)]

    @classmethod
    def prepare_resume(cls, checkpoint: Path, output_dir: Path, job_name: str, command: list[str]) -> None:
        checkpoint = Path(checkpoint)
        if cls.CHECKPOINTS.step_text(checkpoint) is None or not checkpoint.is_dir():
            raise ValueError(f"Psi0 resume_from must be a checkpoints/ckpt_<step> directory, not {checkpoint}")
        # accelerate restores random_states_<rank>.pkl for every rank it runs.
        ranks = len(list(checkpoint.glob("random_states_*.pkl")))
        nproc = int(arg_value(command, "--nproc_per_node") or cls.for_dataset(None).launch_gpus())
        if ranks and ranks != nproc:
            raise ValueError(f"{checkpoint} was saved by {ranks} processes; resume it on {ranks} GPUs, not {nproc}")

    @staticmethod
    def _dataset_roots(dataset_root: Path) -> tuple[list[Path], Path | None]:
        dataset_root = Path(dataset_root).expanduser().resolve()
        val_root = validation_root(dataset_root)
        holdout = os.environ.get("PSI0_HOLDOUT_VAL", "").strip().lower() not in ("", "0", "false", "no")
        training = [dataset_root]
        if val_root is not None and not holdout:
            training.append(val_root)
        return training, val_root

    @classmethod
    def train_roots(cls, dataset_root: Path) -> list[Path]:
        """Include the declared validation split in training unless PSI0_HOLDOUT_VAL=1."""
        return cls._dataset_roots(dataset_root)[0]

    @classmethod
    def training_frames(cls, dataset_root: Path) -> int:
        """Every tree in :meth:`train_roots` is sampled, so an epoch covers all of them."""
        return sum(dataset_total_frames(root) for root in cls.train_roots(dataset_root))

    @classmethod
    def executable(cls, num_gpus: int | None = None) -> list[str]:
        nproc = num_gpus if num_gpus is not None else cls.for_dataset(None).launch_gpus()
        return [
            str(psi0_python()), "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1", f"--nproc_per_node={nproc}",
        ]

    @classmethod
    def launcher_args(
        cls,
        *,
        dataset_root: Path,
        output_dir: Path,
        job_name: str,
    ) -> list[str]:
        """The run-dependent block: config module, experiment name, paths.

        ``CONFIG_MODULE`` is a BARE POSITIONAL and must be argv[1] after scripts/train.py:
        ``scripts/train.py`` does ``importlib.import_module(f"psi.config.train.{sys.argv[1]}")``
        before handing the rest to tyro.
        """
        training, val_root = cls._dataset_roots(dataset_root)
        dataset_root = training[0]
        args = [
            CONFIG_MODULE,
            "--exp",
            job_name,
            # Without a timestamp Ψ₀'s run_name ends in the literal ".None".
            "--timestamp",
            datetime.now().strftime("%y%m%d%H%M"),
            "--train.output_dir",
            str(output_dir),
            "--data.root_dir",
            str(dataset_root.parent),
            "--data.train_repo_ids",
            *(root.name for root in training),
        ]
        # LerobotDataConfig.check_repo_ids silently falls back to the TRAIN set when this
        # is empty, which would measure every eval/* metric on training data.
        if val_root is not None:
            args.extend(["--data.val_repo_ids", val_root.name])
        # Absolute: SonicActionStateTransform resolves this itself, NOT under root_dir.
        args.extend(
            ["--data.transform.field.stat-path", str(dataset_root / "meta" / "stats_psi0.json")]
        )
        return args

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
            raise ValueError("psi0 needs --dataset")
        command = cls.executable(num_gpus if num_gpus is not None else cls.for_dataset(dataset_root).launch_gpus())
        command.extend([str(PACKAGE_ROOT / "training/noise.py"), "psi0"])
        command.append(str(psi0_root() / "scripts" / "train.py"))
        command.extend(
            cls.launcher_args(
                dataset_root=dataset_root, output_dir=output_dir, job_name=job_name
            )
        )
        if any(arg.partition("=")[0].replace("_", "-") == IMAGE_KEYS_FLAG for arg in extra_args):
            raise ValueError("Psi0 always trains on the left eye and both wrist cameras")
        command.extend([IMAGE_KEYS_FLAG, *IMAGE_KEYS])
        command.extend(cls.finalize_args(recipe_args))
        command.extend(extra_args)
        return command

    @classmethod
    def run_cwd(cls, output_dir: Path) -> Path:
        """Ψ₀'s scripts/train.py line 4 is ``assert load_dotenv()``, and dotenv searches
        UPWARD from the working directory, so the checkout root is the only cwd where the
        process gets past its own import block."""
        return psi0_root()

    @classmethod
    def run_env(cls, env: Mapping[str, str]) -> dict[str, str]:
        """Repair the two environment assumptions Ψ₀'s own shell launchers make.

        ``scripts/train.py`` treats "SLURM_JOB_ID is set AND stdout is not a tty" as
        "running under sbatch" and then reads ``SLURM_JOB_NUM_NODES`` unguarded:

            os.environ["LOCAL_WORLD_SIZE"] = str(
                int(os.environ["WORLD_SIZE"]) // int(os.environ["SLURM_JOB_NUM_NODES"]))

        Inside a real sbatch job SLURM sets that variable. But any run that merely
        *inherits* SLURM_JOB_ID -- an interactive allocation, ``srun --pty``, a shell on a
        compute node -- with output redirected to a file dies on a bare KeyError before
        parsing a single flag. Defaulting it to one node is correct for every
        single-node launch and is ignored when SLURM already set it.
        """
        out = super().run_env(env)
        out.setdefault("PYTHONUNBUFFERED", "1")
        if "SLURM_JOB_ID" in out:
            out.setdefault("SLURM_JOB_NUM_NODES", "1")
        return out

    def preflight(self, dataset_root: Path) -> None:
        """Catch the four Ψ₀ failures that are silent or hours late."""
        root = psi0_root()
        if not (root / "scripts" / "train.py").is_file():
            _fail(
                f"no Ψ₀ checkout at {root} (no scripts/train.py). Clone it there or set "
                "PSI0_ROOT; scripts/setup_env.sh --policy psi0 does both."
            )
        # scripts/train.py line 4 is `assert load_dotenv()`, which dies before argv parsing.
        if not (root / ".env").is_file():
            _fail(
                f"{root}/.env is missing. Ψ₀'s scripts/train.py opens with "
                "`assert load_dotenv()`, so it exits before parsing any flag. Copy "
                ".env.sample and omit CUDA_LAUNCH_BLOCKING."
            )
        interpreter = psi0_python()
        if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
            _fail(f"no Ψ₀ interpreter at {interpreter} (set PSI0_PYTHON or run scripts/setup_env.sh --policy psi0)")

        check_dataset(dataset_root, action_dim=self.action_dim, odim=self.odim)
        val_root = validation_root(dataset_root)
        if val_root is not None:
            check_dataset(val_root, action_dim=self.action_dim, odim=self.odim)

        for label, path in (
            ("model_name_or_path", self.model_name_or_path),
            ("pretrained_action_header_path", self.pretrained_action_header_path),
        ):
            if path and not Path(path).is_dir():
                _fail(
                    f"{label} does not exist: {path}. Download it with "
                    f"`hf download {PRETRAINED_REPO_ID}` (see scripts/setup_env.sh --policy psi0)."
                )


def check_dataset(dataset_root: Path, *, action_dim: int, odim: int) -> None:
    dataset_root = Path(dataset_root)
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        _fail(f"no meta/info.json under {dataset_root}; convert with bhp-convert-psi0")
    info = json.loads(info_path.read_text(encoding="utf-8"))


    version = str(info.get("codebase_version", ""))
    if not version.startswith("v2."):
        _fail(
            f"{info_path} declares codebase_version {version!r}. Ψ₀'s pinned lerobot fork "
            "reads the v2.x layout (one parquet per episode); the v3.0 datasets need conversion. "
            "Use bhp-dataset --policy psi0 to prepare this layout."
        )

    stats_path = dataset_root / "meta" / "stats_psi0.json"
    if not stats_path.is_file():
        _fail(
            f"{stats_path} is missing. SonicActionStateTransform loads stats in its own "
            "model_post_init and returns SILENTLY when the file is absent, so training "
            "would run to the first batch and then die on `stat_path is not loaded "
            "properly`. policy/psi0/convert.py writes this file."
        )
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    widths = psi0_widths(info)
    missing = [key for key in widths if key not in stats]
    if missing:
        _fail(f"{stats_path} has no stats for {missing}; expected {sorted(widths)}")
    for key, width in widths.items():
        for bound in ("min", "max", "q01", "q99"):
            if bound not in stats[key]:
                _fail(f"{stats_path}: {key} has no {bound!r}")
        found = len(stats[key]["min"])
        if found != width:
            _fail(f"{stats_path}: {key} is {found}-D, expected {width}-D")

    total = sum(width for key, width in widths.items() if key != "observation.state")
    if total != action_dim:
        _fail(f"dataset action width {total} != action_dim {action_dim}")
    if widths["observation.state"] != odim:
        _fail(f"dataset state width {widths['observation.state']} != odim {odim}")

    fps = int(info.get("fps") or 0)
    if fps <= 0:
        _fail(f"{info_path} does not declare a positive fps")

    features = info.get("features") or {}
    for key in IMAGE_KEYS:
        if features.get(key, {}).get("dtype") != "video":
            _fail(f"{info_path} must declare {key} as a video")


def psi0_run_dir(checkpoint: Path) -> tuple[Path, str]:
    """Split a Ψ₀ checkpoint path into its run directory and step.

    Ψ₀ writes ``<output_dir>/<train.name>/<run_name>/checkpoints/ckpt_<step>``; its loader
    wants ``<run_name>``, which is also where training leaves ``argv.txt`` and
    ``run_config.json``. Accept either that directory or a checkpoint inside it.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    layout = TrainingConfig.CHECKPOINTS
    if checkpoint.name.startswith(layout.prefix):
        step = layout.step_text(checkpoint)
        if step is None or checkpoint.parent.name != "checkpoints":
            raise ValueError(f"Expected checkpoints/ckpt_<step> with a numeric step, got {checkpoint}")
        return checkpoint.parent.parent, step
    newest = layout.latest_dir(checkpoint / "checkpoints")
    if newest is None:
        raise ValueError(
            f"{checkpoint} is neither a ckpt_<step> directory nor a run directory "
            "containing checkpoints/ckpt_* -- point --checkpoint at either"
        )
    return checkpoint, newest.name.removeprefix(layout.prefix)
