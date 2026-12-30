"""NVIDIA Isaac-GR00T N1.7 training configuration.

EXPERIMENT: finetune ``nvidia/GR00T-N1.7-3B`` on this repo's 80-D SONIC action space, as a
``NEW_EMBODIMENT`` fine-tune. The action layout needs no reshaping -- GR00T slices one
80-D ``action`` column into four groups by index range, and
``sonic_latent(64) + left_hand(7) + right_hand(7) + neck(2)`` is exactly this repo's
layout in exactly this order.

Like Psi-0 and unlike act/diffusion/pi05, GR00T is **not** a LeRobot policy, so this recipe
does not serialize into ``lerobot-train``. It owns its whole argv (``build_command``) and
runs Isaac-GR00T's ``gr00t/experiment/launch_finetune.py`` in a separate interpreter.

The learning rate in ``train.yaml`` stays fixed when the batch changes.

1. **``batch_size`` is GLOBAL.** ``experiment.py`` computes
   ``per_device = global_batch_size // num_gpus``, so raising ``num_gpus`` without raising
   ``batch_size`` shrinks the per-device batch rather than adding throughput.

2. **``--experiment-name`` nests the output one level.** ``run()`` uses
   ``output_dir / experiment_name`` when the name is set, and bare ``output_dir`` when it
   is not. We set it, so the wandb run carries the run_id like every other recipe here --
   which means checkpoints land at ``<output_dir>/<job_name>/checkpoint-<step>`` and the
   launcher's resolver has to search a level deeper.

3. **The backbone name is sticky.** ``launch_finetune.py`` writes ``model_name`` into every
   checkpoint's ``processor_config.json``, so whatever is used at train time must still
   resolve at inference time. ``nvidia/Cosmos-Reason2-2B`` is gated; the
   ``GR00T_BACKBONE_MODEL_NAME`` hook exists so an ungated Qwen3-VL of the same
   architecture can be substituted, and that substitution has to be made consistently.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import ClassVar, Mapping

from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig
from ..checkpoints import HF_PREFIX, CheckpointLayout
from ...data.schema import WRIST_IMAGE_KEYS, WRIST_VIEWS, dimensions, require_wrist_views, sonic_action_ranges
from ...paths import REPO_ROOT, conda_python
from ...training.noise import state_noise_std

#: Upstream pin. ``setup_env.sh`` clones this commit and applies our patches.
UPSTREAM_COMMIT = "23ace64"
#: nvidia/GR00T-N1.7-3B processor_config.json random_rotation_angle (base_checkpoint_pins).
PRETRAINED_ROTATION_DEGREES = 0
PROCESSOR_FILES = ("processor_config.json", "statistics.json", "embodiment_id.json")

#: Default column widths ``convert.py`` writes.
STATE_DIM = 48
ACTION_DIM = 80

MODALITY_STATE_RANGES: dict[str, tuple[int, int]] = {"proprio": (0, STATE_DIM)}
#: The action group order in ``meta/modality.json``
#: is also the order ``eval_adapter.Gr00tRuntime`` concatenates the model's output in.
MODALITY_ACTION_RANGES: dict[str, tuple[int, int]] = {
    "sonic_latent": (0, 64),
    "left_hand": (64, 71),
    "right_hand": (71, 78),
    "neck": (78, 80),
}

#: The parquet/video column names, matching the LeRobot v3.0 dataset.
VIDEO_KEY = WRIST_IMAGE_KEYS[0]
STATE_KEY = "observation.state"
ACTION_KEY = "action"

#: Colour-jitter keys, in the order the tuple field below stores their values. tyro parses
#: ``dict[str, float]`` as flat key/value tokens, so the pair is rebuilt in finalize_args.
COLOR_JITTER_KEYS = ("brightness", "contrast", "saturation", "hue")

#: Boolean flags that come from SHARED fields, which carry no ``metadata`` for
#: ``finalize_args`` to key on. tyro spells every bool as ``--x`` / ``--no-x``, so emitting
#: ``--use-wandb true`` is a parse error, not a no-op. Recipe-owned bools declare
#: ``metadata={"gr00t": "flag"}`` instead; this set covers the ones that cannot.
SHARED_BOOL_FLAGS = frozenset({"--use-wandb"})

#: Every stat GR00T's ``check_stats_validity`` demands for a float feature. Our
#: ``meta/stats.json`` already carries all six (pi0.5 needs the quantiles), so this passes
#: and ``generate_stats()`` does not rescan the dataset on the first step.
REQUIRED_STATS = ("mean", "std", "min", "max", "q01", "q99")


def gr00t_root() -> Path:
    """The Isaac-GR00T checkout. Sibling of this repo by default; GR00T_ROOT overrides."""
    override = os.environ.get("GR00T_ROOT")
    if override:
        return Path(override).expanduser()
    return REPO_ROOT.parent / "Isaac-GR00T"


def gr00t_python() -> Path:
    """The interpreter that can ``import gr00t``.

    Unlike Psi-0, which ``uv`` gives a checkout-local ``.venv``, GR00T is a plain conda env
    (python 3.10 + torch 2.7.1 cu128 + flash-attn), so there is no in-checkout interpreter
    to look for. GR00T_PYTHON overrides; otherwise the env named by GR00T_CONDA_ENV.
    """
    override = os.environ.get("GR00T_PYTHON")
    if override:
        return Path(override).expanduser()
    return conda_python(os.environ.get("GR00T_CONDA_ENV") or "gr00t", os.environ)


def modality_config_path() -> Path:
    """Our NEW_EMBODIMENT modality config, which launch_finetune.py imports by stem."""
    return Path(__file__).resolve().parent / "modality" / "gr00t_modality.py"


def _fail(message: str) -> None:
    raise ValueError(f"gr00t preflight: {message}")


def _arg_value(args: list[str], flag: str) -> str | None:
    """The value following *flag*, or the ``--flag=value`` form. Last occurrence wins."""
    found: str | None = None
    for index, token in enumerate(args):
        if token == flag and index + 1 < len(args):
            found = args[index + 1]
        elif token.startswith(f"{flag}="):
            found = token.split("=", 1)[1]
    return found


def processor_dir(checkpoint: Path) -> Path:
    """GR00T prefers the processor beside the weights over the processor/ subdirectory."""
    return checkpoint if (checkpoint / "processor_config.json").is_file() else checkpoint / "processor"


def resume_gpu_count(checkpoint: Path, step: str) -> int:
    """Return the saved GPU count, or zero if the training state is incomplete."""
    if not (checkpoint / "trainer_state.json").is_file():
        return 0
    shards = (checkpoint / f"global_step{step}").glob("*optim_states.pt")
    if count := sum(shard.is_file() for shard in shards):
        return count
    # A single GPU runs HF Trainer without DeepSpeed.
    if all((checkpoint / name).is_file() for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth")):
        return 1
    return 0


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    """GR00T N1.7 finetuning recipe. Values here feed both the local and SBATCH launchers."""

    BATCH_IS_GLOBAL: ClassVar[bool] = True
    TRAINER: ClassVar[str] = "gr00t"
    CHECKPOINTS: ClassVar[CheckpointLayout] = CheckpointLayout(HF_PREFIX, ("", "*/"))

    #: Shared knob -> FinetuneConfig flag. ``None`` means GR00T has no equivalent and the
    #: field is never emitted; those fields are redeclared as ``None`` below.
    SHARED_FLAGS: ClassVar[Mapping[str, str | None]] = {
        "wandb_disable_artifact": None,  # Trainer-specific controls, not a CLI flag.
        "batch_size": "--global-batch-size",
        "steps": "--max-steps",
        "save_freq": "--save-steps",
        "num_workers": "--dataloader-num-workers",
        "wandb_enable": "--use-wandb",
        "wandb_project": "--wandb-project",
        # No FinetuneConfig equivalent. `seed` in particular is NOT reachable: it lives on
        # DataConfig, which only launch_train.py exposes, so runs are not seed-pinned.
        "seed": None,
        "cudnn_deterministic": None,
        "eval_freq": None,
        "log_freq": None,
        "tolerance_s": None,
        "save_checkpoint": None,
        "use_policy_training_preset": None,
        "wandb_mode": None,
    }

    #: An interrupted run continues from a checkpoint-<step> through ``resume_from``.
    RESUMABLE: ClassVar[bool] = True

    batch_size: int
    steps: int
    epochs: float | None
    save_freq: int
    num_workers: int
    wandb_disable_artifact: bool | None  # Model artifacts are disabled through the trainer environment.
    wandb_project: str

    # --- Shared fields GR00T has no knob for; None so they are never emitted ---
    seed: int | None
    cudnn_deterministic: bool | None  # No GR00T equivalent; leave None.
    eval_freq: int | None  # FinetuneConfig has no validation loop at all.
    log_freq: int | None  # HF Trainer's logging_steps is not exposed by FinetuneConfig.
    tolerance_s: float | None  # LeRobot-only concept; leave None.
    save_checkpoint: bool | None  # save_steps controls checkpointing instead.
    use_policy_training_preset: bool | None  # LeRobot-only concept; leave None.
    wandb_mode: str | None  # GR00T switches W&B on through use_wandb instead.

    base_model_path: str = field(metadata={"flag": "--base-model-path"})  # Hub id or local dir.
    embodiment_tag: str = field(metadata={"flag": "--embodiment-tag"})  # The only fine-tune-only tag (projector index 10).
    modality_config_path: str | None = field(metadata={"flag": "--modality-config-path"})  # None resolves to modality/gr00t_modality.py beside this file.

    # --- What to train. Defaults freeze the LLM and vision tower. ---
    tune_llm: bool = field(metadata={"flag": "--tune-llm", "gr00t": "flag"})  # Finetune the language backbone.
    tune_visual: bool = field(metadata={"flag": "--tune-visual", "gr00t": "flag"})  # Finetune the vision encoder.
    tune_projector: bool = field(metadata={"flag": "--tune-projector", "gr00t": "flag"})  # Finetune the multimodal projector.
    tune_diffusion_model: bool = field(metadata={"flag": "--tune-diffusion-model", "gr00t": "flag"})  # Finetune the diffusion action head.

    learning_rate: float = field(metadata={"flag": "--learning-rate"})
    gradient_accumulation_steps: int = field(metadata={"flag": "--gradient-accumulation-steps"})  # Forward passes per optimizer step.
    weight_decay: float = field(metadata={"flag": "--weight-decay"})  # AdamW weight decay.
    warmup_ratio: float = field(metadata={"flag": "--warmup-ratio"})

    state_dropout_prob: float = field(metadata={"flag": "--state-dropout-prob"})  # GR00T applies state noise after dropout.
    color_jitter: tuple[float, float, float, float] = field(metadata={"flag": "--color-jitter-params", "gr00t": "kv"})  # (brightness, contrast, saturation, hue). Leaving it unset keeps the PRETRAINED default jitter, not "no jitter".

    shard_size: int = field(metadata={"flag": "--shard-size"})  # Timesteps per shard.
    episode_sampling_rate: float = field(metadata={"flag": "--episode-sampling-rate"})  # Each episode is split into 1/rate pieces of scattered timesteps, and shards are filled from pieces: 0.01 mixes ~40 episodes into a 1024-step shard, upstream's 0.1 only ~4. Relies on patches/0002, which decodes only the frames a shard uses.
    num_shards_per_epoch: int = field(metadata={"flag": "--num-shards-per-epoch"})  # Reduce if VRAM is tight.

    num_gpus: int = field(metadata={"flag": "--num-gpus"})
    save_total_limit: int = field(metadata={"flag": "--save-total-limit"})

    # --- Environment-only knobs. flag=None: GR00T exposes no CLI for these. ---
    action_horizon: int = field(metadata={"flag": None, "env": "G1_SONIC_ACTION_HORIZON"})  # Tp. 40 is N1.7's HARD MAX (max_action_horizon=40), not just a default. Costs the last action_horizon-1 frames of every episode.
    backbone_model_name: str = field(metadata={"flag": None, "env": "GR00T_BACKBONE_MODEL_NAME"})  # GATED. Baked into every checkpoint's processor_config.json, so it must still resolve at inference.
    state_noise: float = field(metadata={"flag": None, "env": "GR00T_STATE_NOISE"})  # Gaussian std in normalized units; 0 disables. BHP_STATE_NOISE overrides the default; GR00T_STATE_NOISE takes precedence.

    def __post_init__(self) -> None:
        if self.modality_config_path is None:
            object.__setattr__(self, "modality_config_path", str(modality_config_path()))

    def validate(self) -> None:
        super().validate()
        if self.num_gpus < 1:
            raise ValueError("num_gpus must be at least 1")
        if self.batch_size % self.num_gpus:
            raise ValueError(
                f"batch_size={self.batch_size} is GLOBAL and must divide evenly by "
                f"num_gpus={self.num_gpus}; experiment.py computes "
                "per_device = batch_size // num_gpus and would silently floor it"
            )
        if not 0 < self.action_horizon <= 40:
            raise ValueError(
                f"action_horizon={self.action_horizon} must be in 1..40; N1.7's head "
                "declares max_action_horizon=40, so 40 is a hard ceiling"
            )
        if not 0.0 <= self.state_dropout_prob < 1.0:
            raise ValueError("state_dropout_prob must be in [0, 1)")
        if not math.isfinite(self.state_noise) or self.state_noise < 0:
            raise ValueError("state_noise must be finite and nonnegative")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if len(self.color_jitter) != len(COLOR_JITTER_KEYS):
            raise ValueError(f"color_jitter must have {len(COLOR_JITTER_KEYS)} values")
        if any(value < 0 for value in self.color_jitter):
            raise ValueError("color_jitter values cannot be negative")

    @classmethod
    def finalize_args(cls, pairs: list[str]) -> list[str]:
        """Rewrite the two forms tyro does not take as ``(flag, value)`` pairs.

        Driven by the same ``metadata["gr00t"]`` tag that produced the pair, so the two
        never drift. Everything else passes through, which keeps the strict pair invariant
        true for the recipe's own output while letting the final command carry 1- and
        n-token args. Raw overrides are normalized separately in ``build_command``.
        """
        kinds: dict[str, str | None] = dict.fromkeys(SHARED_BOOL_FLAGS, "flag")
        kinds.update(
            {
                item.metadata["flag"]: item.metadata.get("gr00t")
                for item in fields(cls)
                if item.metadata.get("flag")
            }
        )
        out: list[str] = []
        for index in range(0, len(pairs), 2):
            flag, value = pairs[index], pairs[index + 1]
            kind = kinds.get(flag)
            if kind == "flag":
                # tyro spells a false boolean as --no-<name>. These are all top-level
                # fields, so there is no nested path to negate inside.
                out.append(flag if value == "true" else f"--no-{flag[2:]}")
            elif kind == "kv":
                # dict[str, float] arrives as flat key/value tokens, not as JSON.
                out.append(flag)
                for key, item in zip(COLOR_JITTER_KEYS, json.loads(value), strict=True):
                    out.extend([key, str(item)])
            else:
                out.extend([flag, value])
        return out

    @classmethod
    def boolean_flags(cls) -> set[str]:
        return set(SHARED_BOOL_FLAGS) | {
            item.metadata["flag"] for item in fields(cls)
            if item.metadata.get("gr00t") == "flag"
        }

    @classmethod
    def normalize_extra_args(cls, args: list[str]) -> list[str]:
        """Accept boolean pairs as well as native tyro switches.

        Leave unrelated arguments in their original form; raw CLI arguments can
        contain variable-length lists that cannot be treated as strict pairs.
        """
        aliases = {flag: (flag, True) for flag in cls.boolean_flags()}
        aliases.update({f"--no-{flag[2:]}": (flag, False) for flag in cls.boolean_flags()})
        out: list[str] = []
        index = 0
        while index < len(args):
            token = args[index]
            flag, separator, value = token.partition("=")
            if flag not in aliases:
                out.append(token)
                index += 1
                continue
            positive, enabled = aliases[flag]
            if not separator and index + 1 < len(args) and args[index + 1].lower() in {"true", "false"}:
                value = args[index + 1]
                index += 1
            if value:
                if value.lower() not in {"true", "false"}:
                    raise ValueError(f"{flag} expects true or false")
                enabled = enabled if value.lower() == "true" else not enabled
            elif separator:
                raise ValueError(f"{flag} expects true or false")
            out.append(positive if enabled else f"--no-{positive[2:]}")
            index += 1
        return out

    @classmethod
    def executable(cls, num_gpus: int) -> list[str]:
        """The interpreter, wrapped in torchrun for a multi-GPU run.

        Single GPU stays a bare ``python`` rather than a one-process torchrun: GR00T picks
        DeepSpeed ZeRO-2 whenever ``num_gpus > 1``, and ZeRO-2 on one card is pure overhead.
        """
        python = str(gr00t_python())
        if num_gpus > 1:
            return [
                python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                f"--nproc_per_node={num_gpus}",
            ]
        return [python]

    @classmethod
    def launcher_args(cls, *, dataset_root: Path, output_dir: Path, job_name: str) -> list[str]:
        """The run-dependent block: dataset, output, run name.

        ``--experiment-name`` nests the run one level (``output_dir/experiment_name``) and
        names the wandb run. We accept the extra level to get the run_id onto the wandb
        run, matching every other recipe here; the launcher's checkpoint resolver searches
        deep enough for it.
        """
        return [
            "--dataset-path",
            str(Path(dataset_root).expanduser().resolve()),
            "--output-dir",
            str(output_dir),
            "--experiment-name",
            job_name,
        ]

    @classmethod
    def resolved_num_gpus(cls, args: list[str]) -> int:
        """Resolve the last CLI override for both the launcher and Slurm allocation."""
        raw = _arg_value(args, "--num-gpus")
        count = int(raw) if raw is not None else cls().num_gpus
        if count < 1:
            raise ValueError("num_gpus must be at least 1")
        return count

    def prepare_command(self, command: list[str], output_dir: Path) -> list[str]:
        from . import stats_merge

        output_dir = output_dir.expanduser().resolve()
        if stats_merge.requested(os.environ):
            command = stats_merge.prepare(command, output_dir)
            print(f"[train_lerobot] GR00T statistics merged with the base checkpoint's: {' '.join(command)}",
                  flush=True)
        else:
            stats_merge.write_init(command, output_dir)
        return command

    @classmethod
    def prepare_resume(cls, checkpoint: Path, output_dir: Path, job_name: str, command: list[str]) -> None:
        """Hard-link ``checkpoint`` into this run, where GR00T's trainer resumes from it.

        experiment.py always calls ``trainer.train(resume_from_checkpoint=True)``, which
        loads the newest ``checkpoint-*`` under ``output_dir/<experiment name>``. Linking
        (not copying) costs no space, and the trainer's rotation of old checkpoints only
        drops this run's links. DeepSpeed ZeRO-2 saves one optimizer shard per GPU, so the
        new job must run on as many GPUs as the one that saved it.
        """
        checkpoint = Path(checkpoint)
        step = cls.CHECKPOINTS.step_text(checkpoint)
        if step is None:
            raise ValueError(f"GR00T resume_from must be a checkpoint-<step> directory, not {checkpoint}")
        saved_gpus = resume_gpu_count(checkpoint, step)
        if not saved_gpus:
            raise ValueError(f"{checkpoint} has no complete optimizer state to resume from")
        num_gpus = cls.resolved_num_gpus(command)
        if saved_gpus != num_gpus:
            raise ValueError(f"{checkpoint} was saved by {saved_gpus} GPUs. "
                             f"Resume it on {saved_gpus} GPUs, not {num_gpus}.")
        run_dir = Path(output_dir) / job_name
        target = run_dir / checkpoint.name
        if target.exists():
            return  # a requeued job: already staged
        if run_dir.is_dir() and any(run_dir.glob(f"{cls.CHECKPOINTS.prefix}*")):
            raise ValueError(f"{run_dir} already has checkpoints; resume into a new run")
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(checkpoint, target, symlinks=True, copy_function=os.link)

    @classmethod
    def build_command(
        cls,
        *,
        dataset_root: Path | None,
        output_dir: Path,
        job_name: str,
        recipe_args: list[str],
        extra_args: list[str],
    ) -> list[str]:
        if dataset_root is None:
            raise ValueError("gr00t needs --dataset")
        extra_args = cls.normalize_extra_args(list(extra_args))
        finalized = cls.finalize_args(recipe_args)
        # An override replaces either polarity of the corresponding default.
        for flag in cls.boolean_flags():
            aliases = {flag, f"--no-{flag[2:]}"}
            if aliases.intersection(extra_args):
                finalized = [token for token in finalized if token not in aliases]
        # Read num_gpus off the FINAL argv rather than the recipe, so a user override in
        # extra_args picks the matching launcher instead of silently disagreeing with it.
        num_gpus = cls.resolved_num_gpus(finalized + list(extra_args))
        command = cls.executable(num_gpus)
        command.append(str(Path(__file__).resolve().with_name("_offline.py")))
        command.append(str(gr00t_root() / "gr00t" / "experiment" / "launch_finetune.py"))
        command.extend(
            cls.launcher_args(dataset_root=dataset_root, output_dir=output_dir, job_name=job_name)
        )
        command.extend(finalized)
        command.extend(extra_args)
        command.extend(cls.base_checkpoint_pins(finalized + list(extra_args)))
        return command

    @classmethod
    def base_checkpoint_pins(cls, args: list[str]) -> list[str]:
        """A local base can carry its own image rotation in processor_config.json.
        Use the pretrained default unless the caller explicitly overrides rotation.
        """
        base = _arg_value(args, "--base-model-path")
        if not base or not Path(base).expanduser().is_dir() or _arg_value(args, "--random-rotation-angle") is not None:
            return []
        return ["--random-rotation-angle", str(PRETRAINED_ROTATION_DEGREES)]

    @classmethod
    def run_cwd(cls, output_dir: Path) -> Path:
        """Run from the checkout, as GR00T's own launchers do."""
        return gr00t_root()

    @classmethod
    def run_env(cls, env: Mapping[str, str]) -> dict[str, str]:
        """Export recipe fields with env metadata unless the caller supplied them."""
        out = super().run_env(env)
        if "BHP_STATE_NOISE" in out:
            out.setdefault("GR00T_STATE_NOISE", str(state_noise_std(out)))
        defaults = cls()
        for item in fields(cls):
            name = item.metadata.get("env")
            if not name:
                continue
            value = getattr(defaults, item.name)
            out.setdefault(name, str(value))
        noise = float(out["GR00T_STATE_NOISE"] or 0)
        if not math.isfinite(noise) or noise < 0:
            raise ValueError("GR00T_STATE_NOISE must be finite and nonnegative")
        out.setdefault("PYTHONUNBUFFERED", "1")
        # A forked dataloader worker warns loudly and disables itself otherwise.
        out.setdefault("TOKENIZERS_PARALLELISM", "false")
        return out

    def preflight(self, dataset_root: Path) -> None:
        """Catch the GR00T failures that are silent, or hours and 3 GB of download late."""
        root = gr00t_root()
        entry = root / "gr00t" / "experiment" / "launch_finetune.py"
        if not entry.is_file():
            _fail(
                f"no Isaac-GR00T checkout at {root} (no {entry.relative_to(root)}). Clone "
                "it there or set GR00T_ROOT; src/behavior_humanoid_policy/policy/gr00t/setup_env.sh does both."
            )
        # The default episode_sampling_rate assumes patches/0002. Without it
        # every shard decodes whole episodes for a few frames each: training still runs,
        # only several times slower, so check for it rather than notice later.
        shards = root / "gr00t" / "data" / "dataset" / "sharded_single_step_dataset.py"
        if not shards.is_file() or "episode_loader.get_episode(" not in shards.read_text(encoding="utf-8"):
            _fail(
                f"the Isaac-GR00T checkout at {root} lacks policy/gr00t/patches/0002 "
                "(decode only the frames a shard uses); run src/behavior_humanoid_policy/policy/gr00t/setup_env.sh"
            )
        interpreter = gr00t_python()
        if not interpreter.is_file():
            _fail(
                f"no GR00T interpreter at {interpreter} (set GR00T_PYTHON or run "
                "src/behavior_humanoid_policy/policy/gr00t/setup_env.sh)"
            )
        modality = Path(str(self.modality_config_path))
        if not modality.is_file():
            _fail(
                f"modality config does not exist: {modality}. launch_finetune.py imports "
                "this file by stem to register the NEW_EMBODIMENT config; without it "
                "training dies on an unregistered embodiment tag."
            )
        # The backbone override is written into every checkpoint's processor_config.json,
        # so a name that only resolves on someone else's account produces checkpoints that
        # cannot be served here. Cheap to state up front; impossible to fix afterwards.
        if not str(self.backbone_model_name).strip():
            _fail("backbone_model_name is empty; set GR00T_BACKBONE_MODEL_NAME")

        check_dataset(Path(dataset_root))


def check_dataset(dataset_root: Path) -> None:
    """Validate the dataset before training.

    GR00T opens ``meta/{info,episodes,tasks,stats,modality}`` unguarded and never looks at
    ``codebase_version``, so a v3.0 tree fails with a bare FileNotFoundError naming a file
    the user has never heard of. Everything checked here is something GR00T will otherwise
    assert on, mostly after loading a 3 GB backbone.
    """
    dataset_root = Path(dataset_root)
    meta = dataset_root / "meta"
    info_path = meta / "info.json"
    if not info_path.is_file():
        _fail(f"no meta/info.json under {dataset_root}; convert with bhp-convert-gr00t")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    version = str(info.get("codebase_version", ""))
    if not version.startswith("v2.1"):
        _fail(
            f"{info_path} declares codebase_version {version!r}. GR00T N1.7 reads the "
            "LeRobot v2.1 layout (one parquet and one mp4 per episode, plus "
            "episodes.jsonl/tasks.jsonl). Use bhp-dataset --policy gr00t to prepare "
            "this layout from a v3.0 dataset."
        )

    for name in ("episodes.jsonl", "tasks.jsonl", "modality.json", "stats.json"):
        if not (meta / name).is_file():
            _fail(
                f"{meta / name} is missing. GR00T's LeRobotEpisodeLoader opens it "
                "unguarded during metadata loading, so training dies before the first "
                "batch. policy/gr00t/convert.py writes it."
            )

    # Per-episode path patterns. A v2.x tree that still carries v3 patterns would have
    # GR00T formatting paths that do not exist, one episode at a time.
    for key, needle in (("data_path", "episode_"), ("video_path", "episode_")):
        pattern = str(info.get(key, ""))
        if needle not in pattern:
            _fail(
                f"{info_path}: {key}={pattern!r} is not a per-episode pattern. GR00T "
                "formats one path per episode and cannot read v3.0's shared chunk files."
            )

    modality = json.loads((meta / "modality.json").read_text(encoding="utf-8"))
    state_dim, action_dim = dimensions(info)
    for section, expected in (("state", {"proprio": (0, state_dim)}), ("action", sonic_action_ranges(action_dim))):
        found = modality.get(section)
        if not isinstance(found, dict):
            _fail(f"{meta / 'modality.json'} has no {section!r} section")
        if set(found) != set(expected):
            _fail(f"{section} groups {sorted(found)} do not match dataset groups {sorted(expected)}")
        for name, (start, end) in expected.items():
            entry = found.get(name)
            if not isinstance(entry, dict):
                _fail(
                    f"{meta / 'modality.json'}: {section}.{name} is missing. The modality "
                    "config in gr00t_modality.py names this group, and a group named "
                    "there but absent here only WARNS, then dies later with "
                    f"'KeyError: {section}.{name} not found in episode data'."
                )
            if (entry.get("start"), entry.get("end")) != (start, end):
                _fail(
                    f"{meta / 'modality.json'}: {section}.{name} is "
                    f"[{entry.get('start')}, {entry.get('end')}), expected [{start}, {end})"
                )

    video = modality.get("video") or {}
    features = info.get("features") or {}
    for view, key in zip(WRIST_VIEWS, WRIST_IMAGE_KEYS):
        entry = video.get(view) if isinstance(video, dict) else None
        if not isinstance(entry, dict) or entry.get("original_key") != key:
            _fail(f"{meta / 'modality.json'} must map video.{view} to {key}")
    require_wrist_views(features)

    stats = json.loads((meta / "stats.json").read_text(encoding="utf-8"))
    # GR00T's own rule, not a hand-picked pair: generate_stats() collects every feature
    # whose declared dtype contains "float" -- which includes `timestamp`, easy to forget --
    # and check_stats_validity requires all six stats for every one of them. Missing any
    # entry regenerates the whole file by scanning every parquet on rank 0 before the first
    # step. Deriving the list the same way is what keeps this check honest.
    float_features = [
        name
        for name, spec in features.items()
        if "float" in str((spec or {}).get("dtype", ""))
    ]
    for key in float_features:
        entry = stats.get(key)
        if not isinstance(entry, dict):
            _fail(
                f"{meta / 'stats.json'} has no stats for {key!r}, which {info_path} "
                "declares as a float feature. GR00T would regenerate the whole file, "
                "costing a full-dataset scan before the first step."
            )
        missing = [name for name in REQUIRED_STATS if name not in entry]
        if missing:
            _fail(
                f"{meta / 'stats.json'}: {key} has no {missing}. GR00T's "
                f"check_stats_validity wants all of {list(REQUIRED_STATS)}."
            )

    for key, width in ((STATE_KEY, state_dim), (ACTION_KEY, action_dim)):
        entry = stats.get(key)
        if not isinstance(entry, dict):
            _fail(f"{meta / 'stats.json'} has no stats for {key!r}")
        found = len(entry["min"])
        if found != width:
            _fail(f"{meta / 'stats.json'}: {key} is {found}-D, expected {width}-D")

    fps = float(info.get("fps") or 0)
    if fps <= 0:
        _fail(f"{info_path} does not declare a positive fps")

    total_episodes = int(info.get("total_episodes") or 0)
    if total_episodes <= 0:
        _fail(f"{info_path} declares {total_episodes} episodes")
