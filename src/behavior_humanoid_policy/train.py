from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from behavior_humanoid_policy.data.schema import task_roots
from behavior_humanoid_policy.paths import PACKAGE_ROOT, REPO_ROOT
from behavior_humanoid_policy.policy import (
    TRAINING_CONFIGS,
    training_config_type,
)
from behavior_humanoid_policy.policy._shared import (
    SharedTrainingConfig, arg_value, dataset_total_frames, has_flag, policy_cli_args, round_up_to_thousands,
    without_flag,
)


DEFAULT_DATASET_PATH = REPO_ROOT / "lerobot_dataset"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "train"

WANDB_ENABLE_ARG = {
    "lerobot": "--wandb.enable=true",
    "gr00t": "--use-wandb",
    "dreamzero": "report_to=wandb",
    "psi0": "--log.report_to=wandb",
    "xr1": "--wandb_enable=true",
}


def resolve_device(device: str) -> str:
    normalized = (device or "auto").lower()
    if normalized != "auto":
        return normalized
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def lerobot_executable(num_gpus: int = 1, mixed_precision: str = "no") -> list[str]:
    """``training/noise.py lerobot``; under ``accelerate launch`` when training on several GPUs.

    LeRobot 0.5.1 trains through an Accelerator: ``batch_size`` is per process, so the
    effective batch is ``batch_size * num_gpus`` and each step consumes that many examples.
    """
    script = [str(PACKAGE_ROOT / "training/noise.py"), "lerobot"]
    if int(num_gpus) <= 1:
        return [sys.executable, *script]
    accelerate = str(Path(sys.executable).with_name("accelerate"))
    # A free rendezvous port, not accelerate's fixed 29500: two jobs that start together on
    # one node otherwise race for it, and the loser dies before training (job 17873036).
    return [accelerate, "launch", "--num_processes", str(int(num_gpus)), "--num_machines", "1",
            "--multi_gpu", "--main_process_port", str(free_port()),
            "--mixed_precision", mixed_precision, "--dynamo_backend", "no", *script]


def with_mixed_precision(command: list[str], mode: str) -> list[str]:
    """Set ``accelerate launch --mixed_precision`` in a finished *command*, if it has one.

    The mode follows the final argv (a ``--policy.dtype`` override changes it), so it is set
    once the command is complete. A single-GPU run has no launcher: main() hands the same
    mode to LeRobot's Accelerator through ``ACCELERATE_MIXED_PRECISION``.
    """
    command = list(command)
    if "--mixed_precision" in command:
        command[command.index("--mixed_precision") + 1] = mode
    return command


def free_port() -> int:
    """A TCP port nothing on this host is listening on right now."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def strip_remainder_separator(extra_args: list[str]) -> list[str]:
    if extra_args and extra_args[0] == "--":
        return extra_args[1:]
    return extra_args


def drop_overridden(config_args: list[str], extra_args: list[str]) -> list[str]:
    """The recipe pairs that *extra_args* does not override, still in pair form.

    Split out of ``merge_config_args`` because a non-lerobot trainer has to rewrite the
    surviving pairs (1-token booleans, n-token tuples) before appending the user's raw
    arguments, and rewriting those raw arguments too would corrupt them.
    """
    override_flags = {
        token.split("=", 1)[0]
        for token in extra_args
        if token.startswith("--")
    }
    kept: list[str] = []
    for index in range(0, len(config_args), 2):
        flag, value = config_args[index : index + 2]
        if flag not in override_flags:
            kept.extend([flag, value])
    return kept


def merge_config_args(config_args: list[str], extra_args: list[str]) -> list[str]:
    """Apply explicit CLI arguments after, and instead of, matching recipe flags."""
    return drop_overridden(config_args, extra_args) + list(extra_args)


#: Launcher-only: consumed by ``resolve_epochs`` and never passed to a trainer.
EPOCHS_FLAG = "--epochs"
#: Launcher-only: a LeRobot checkpoint directory to continue; see ``resume_command``.
RESUME_FLAG = SharedTrainingConfig.RESUME_FLAG


_has_flag = has_flag
_without_flag = without_flag


@dataclass(frozen=True)
class TrainingLaunch:
    sizing_config: SharedTrainingConfig
    extra_args: list[str]
    resumed_run: str | None

    def report(self, steps: int | None) -> None:
        config = self.sizing_config
        workers = config.num_gpus
        batch = config.batch_size // workers if config.BATCH_IS_GLOBAL else config.batch_size
        print(
            f"[bhp-train] workers={workers} batch_per_gpu={batch} "
            f"gradient_accumulation_steps={getattr(config, 'gradient_accumulation_steps', 1)} "
            f"effective_batch={config.effective_batch()} steps={steps if steps is not None else 'deferred'}",
            file=sys.stderr,
        )


def _check_training_manifest(root: Path) -> None:
    """Older standard conversions may omit the embodiment and camera layout."""
    manifest = root / "conversion_manifest.json"
    if not manifest.is_file():
        return
    from behavior_humanoid_policy.data.schema import CAMERA_LAYOUTS, DEFAULT_EMBODIMENT, manifest_camera_layout

    data = json.loads(manifest.read_text(encoding="utf-8"))
    embodiment = data.get("embodiment") or DEFAULT_EMBODIMENT
    if embodiment != DEFAULT_EMBODIMENT:
        raise ValueError(f"{manifest} has unsupported training embodiment {embodiment!r}")
    layout = manifest_camera_layout(data)
    if layout not in CAMERA_LAYOUTS:
        raise ValueError(f"{manifest} has unsupported training camera layout {layout!r}")


def _check_resume_profile(checkpoint: Path) -> None:
    """Old runs saved their training profile inside the run or beside it for LeRobot."""
    filename = "sim2real_regularization.json"
    checkpoint = checkpoint.resolve()
    for directory in (checkpoint, *checkpoint.parents):
        for record in (directory / filename, directory.parent / f"{directory.name}.{filename}"):
            if record.is_file():
                if json.loads(record.read_text(encoding="utf-8")).get("enabled") is not False:
                    raise ValueError(f"Cannot resume {checkpoint} with the unsupported training profile in {record}")
                return


def _lerobot_resume_settings(path: Path) -> dict:
    """A copied checkpoint can retain the image transforms without the run record."""
    settings = json.loads(path.read_text(encoding="utf-8"))
    transforms = (settings.get("dataset") or {}).get("image_transforms") or {}
    if any(name.startswith("s2r_") for name in transforms.get("tfs") or {}):
        raise ValueError(f"Cannot resume with the unsupported training profile in {path}")
    return settings


def resolve_launch(
    config: SharedTrainingConfig, extra_args: list[str], options: argparse.Namespace | None = None,
) -> TrainingLaunch:
    """Translate common options to the recipe's flags before either local or Slurm launch."""
    recipe = type(config)
    extra = list(strip_remainder_separator(extra_args))
    if recipe.TRAINER == "lerobot" and _has_flag(extra, "--policy.input_features"):
        raise ValueError("Training uses the left eye and both wrists. Omit --policy.input_features.")
    gpu_flag = recipe.flag_for("num_gpus")
    explicit = options.num_gpus if options else None
    if gpu_flag and _has_flag(extra, gpu_flag):
        if explicit is not None:
            raise ValueError(f"--num-gpus conflicts with {gpu_flag} after --")
        explicit = _native_int(extra, gpu_flag, config.num_gpus)
    count = config.launch_gpus(explicit)

    resume_flag = recipe.RESUME_FLAG
    if options:
        if options.wandb:
            extra.append(WANDB_ENABLE_ARG[recipe.TRAINER])
            mode_flag = recipe.flag_for("wandb_mode")
            mode = os.environ.get("WANDB_MODE")
            if mode_flag and mode and not _has_flag(extra, mode_flag):
                # LeRobot falls back to online for missing or unrecognized modes, including dryrun.
                mode = {"dryrun": "offline", "run": "online"}.get(mode, mode)
                config = replace(config, wandb_mode=mode)
                extra.append(f"{mode_flag}={mode}")
        batch = options.batch_size
        if batch is not None and recipe.BATCH_IS_GLOBAL:
            batch *= count
        for option, field, value in (
            ("--batch-size", "batch_size", batch),
            ("--steps", "steps", options.steps),
            ("--epochs", "epochs", options.epochs),
            ("--save-every", "save_freq", options.save_every),
            ("--seed", "seed", options.seed),
        ):
            if value is None:
                continue
            flag = recipe.flag_for(field)
            if not flag:
                raise ValueError(f"{option} is not supported by {options.policy_type}")
            if _has_flag(extra, flag):
                raise ValueError(f"{option} conflicts with {flag} after --")
            extra.extend([flag, str(value)])
        if options.resume_from is not None:
            conflicts = {resume_flag, RESUME_FLAG, "--resume"}
            if recipe.TRAINER == "psi0":
                conflicts.add("--train.resume_from_checkpoint")
            if any(_has_flag(extra, flag) for flag in conflicts):
                raise ValueError("--resume-from conflicts with a resume option after --")
            extra.extend([resume_flag, options.resume_from])

    if _has_flag(extra, EPOCHS_FLAG) and any(
        _has_flag(extra, flag) for flag in {recipe.flag_for("steps"), "--steps"}
    ):
        raise ValueError("pass --epochs or a step count, not both")
    if _has_flag(extra, RESUME_FLAG) and not recipe.supports_resume():
        raise ValueError(f"{RESUME_FLAG} is not supported by {recipe.TRAINER}")
    if recipe.TRAINER == "psi0" and (native := arg_value(extra, "--train.resume_from_checkpoint")):
        _check_resume_profile(Path(native).expanduser())
    if recipe.TRAINER == "lerobot" and _has_flag(extra, "--resume") and (native := arg_value(extra, "--config_path")):
        path = Path(native).expanduser()
        if path.is_file():
            _check_resume_profile(path.parent)
            if path.suffix == ".json":
                _lerobot_resume_settings(path)
    resumed = None
    if _has_flag(extra, resume_flag):
        checkpoint = arg_value(extra, resume_flag)
        if not checkpoint:
            raise ValueError(f"{resume_flag} needs a checkpoint directory")
        resumed = str(Path(checkpoint).expanduser().absolute())
        _check_resume_profile(Path(resumed))
        extra = [*_without_flag(extra, resume_flag), resume_flag, resumed]
        if recipe.TRAINER == "dreamzero":
            from behavior_humanoid_policy.policy.dreamzero.checkpoint import resumable

            if not resumable(Path(resumed)):
                raise ValueError(f"Incomplete DreamZero resume checkpoint: {resumed}")
        if recipe.TRAINER == "xr1" and (Path(resumed) / "run_config.json").is_file():
            from behavior_humanoid_policy.policy.xr1.trainer import read_resume_config

            read_resume_config(Path(resumed))
        if recipe.TRAINER == "lerobot":
            saved = Path(resumed) / "pretrained_model" / "train_config.json"
            if saved.is_file():
                batch = _lerobot_resume_settings(saved).get("batch_size")
                if batch is not None and not _has_flag(extra, recipe.flag_for("batch_size")):
                    config = replace(config, batch_size=int(batch))

    sizing = config.with_arg_overrides(extra, only={"batch_size", "steps", "gradient_accumulation_steps"})
    config = replace(sizing, num_gpus=count)
    config.validate()
    if getattr(config, "gradient_accumulation_steps", 1) < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    return TrainingLaunch(config, extra, resumed)


def resolve_epochs(
    config: SharedTrainingConfig,
    extra_args: list[str],
    dataset_root: Path,
    *,
    num_gpus: int | None = None,
) -> list[str]:
    """*extra_args* with ``--epochs`` replaced by the recipe's own steps flag.

    ``steps = ceil(epochs x frames / effective batch)``. ``frames`` is the size of the
    dataset the trainer reads; the effective batch comes from the recipe as overridden by
    *extra_args*, so a changed batch size or GPU count still covers the requested epochs.
    Step-linked recipe fields (pi0.5's decay length) follow unless set explicitly. An
    explicit ``--epochs`` wins over the recipe's ``epochs``. An explicit step count wins
    over the recipe's ``epochs`` but not over an explicit ``--epochs``. With no epochs,
    *extra_args* pass through unchanged.
    """
    raw = arg_value(extra_args, EPOCHS_FLAG)
    if raw is None and _has_flag(extra_args, EPOCHS_FLAG):
        raise ValueError("--epochs needs a value")
    args = _without_flag(extra_args, EPOCHS_FLAG)
    config_type = type(config)
    steps_flag = config_type.flag_for("steps")
    explicit_steps = any(_has_flag(args, flag) for flag in {steps_flag, "--steps"} if flag)
    if raw is not None and explicit_steps:
        raise ValueError("pass --epochs or a step count, not both")
    epochs = float(raw) if raw is not None else (None if explicit_steps else config.epochs)
    if epochs is None:
        return args
    sized = config.with_arg_overrides(args)
    sized = replace(sized, epochs=epochs, num_gpus=sized.launch_gpus(num_gpus))
    frames = config_type.training_frames(Path(dataset_root))
    steps = sized.steps_for_epochs(frames)
    linked = [name for name in config_type.STEP_LINKED_FIELDS
              if not _has_flag(args, config_type.flag_for(name))]
    # The recipe's own rules on the result, e.g. pi0.5's warmup must fit inside the decay.
    replace(sized, steps=steps, **{name: steps for name in linked}).validate()
    print(
        f"[train_lerobot] epochs={epochs:g} x {frames} frames / effective batch "
        f"{sized.effective_batch()} -> {steps} steps",
        file=sys.stderr,
        flush=True,
    )
    args.extend([steps_flag, str(steps)])
    for name in linked:
        args.extend([config_type.flag_for(name), str(steps)])
    return args


def dataset_cli_args(dataset_root: Path) -> list[str]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    return [
        "--dataset.repo_id",
        f"local/{dataset_root.name}",
        "--dataset.root",
        str(dataset_root),
    ]


def resolve_checkpoint_interval(config: SharedTrainingConfig, extra_args: list[str],
                                fixed: int | None = None) -> list[str]:
    """*extra_args* plus a save interval that spreads ``CHECKPOINTS_PER_RUN`` saves over the run.

    The interval is ``ceil(steps / CHECKPOINTS_PER_RUN)`` for the step count the trainer
    will run, rounded up to whole thousands, so with the save every trainer makes at its final
    step a run keeps about that many checkpoints, each at a whole k step. An explicit save
    interval in *extra_args* is kept as given, and so is *fixed* (a multi-task recipe's
    ``save_freq``): a run then saves every *fixed* steps plus its final step,
    ``floor(steps / fixed)`` (+1 when the final step is not a multiple).
    """
    config_type = type(config)
    save_flag = config_type.flag_for("save_freq")
    if not save_flag or _has_flag(extra_args, save_flag):
        return list(extra_args)
    if fixed is not None:
        return [*extra_args, save_flag, str(int(fixed))]
    steps = int(config.with_arg_overrides(list(extra_args)).steps)
    interval = round_up_to_thousands(max(1, math.ceil(steps / config_type.CHECKPOINTS_PER_RUN)))
    return [*extra_args, save_flag, str(interval)]


def resume_command(
    checkpoint: str,
    explicit_args: list[str],
    *,
    executable: list[str],
    recipe_args: list[str],
    output_dir: Path,
    job_name: str,
    device: str,
) -> list[str]:
    """``lerobot-train`` continuing *checkpoint* into a new *output_dir*.

    LeRobot rebuilds the whole run from the checkpoint's train_config.json and restores the
    weights, optimizer, scheduler and step from its training_state/. The new launch sets
    the output directory, job name, device, worker count, step target, save interval and
    W&B settings. If enabled, W&B reuses the saved run ID or one derived from the new
    output directory. Passing --policy.type would reset the saved policy config.
    """
    path = Path(checkpoint)
    train_config = path / "pretrained_model" / "train_config.json"
    step_file = path / "training_state" / "training_step.json"
    if not train_config.is_file() or not step_file.is_file():
        raise FileNotFoundError(f"{checkpoint} is not a LeRobot checkpoint with training state "
                                "(needs pretrained_model/train_config.json and training_state/)")
    done = int(json.loads(step_file.read_text())["step"])
    args = _without_flag(explicit_args, RESUME_FLAG)
    target = arg_value(args, "--steps")
    if target is None or int(target) <= done:
        raise ValueError(f"resume target --steps {target} must be past the checkpoint's step {done}")
    runtime_args = []
    for flag, value in zip(recipe_args[::2], recipe_args[1::2]):  # strict (flag, value) pairs
        if flag == "--num_workers" or flag.startswith("--wandb."):
            runtime_args.extend([flag, value])
    try:
        saved_id = ((json.loads(train_config.read_text()) or {}).get("wandb") or {}).get("run_id")
    except (OSError, ValueError, AttributeError):
        saved_id = None
    run_id = saved_id if isinstance(saved_id, str) and saved_id else hashlib.sha256(
        str(output_dir).encode()).hexdigest()[:16]
    return [
        *executable,
        # One token: TrainPipelineConfig.validate() looks the path up again with
        # parser.parse_arg, which only matches "--config_path=<path>"; given as two
        # tokens the config still loads, but validate() then refuses to resume.
        f"--config_path={train_config}",
        "--resume=true",
        "--output_dir", str(output_dir),
        "--job_name", job_name,
        "--policy.device", device,
        "--policy.push_to_hub", "false",
        *merge_config_args(runtime_args + ["--wandb.run_id", run_id], args),
    ]


def build_train_command(
    dataset_root: Path,
    policy: str = "diffusion",
    device: str = "auto",
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    extra_args: list[str] | None = None,
    *,
    job_name: str | None = None,
    launch: TrainingLaunch | None = None,
    sizing_root: Path | None = None,
) -> list[str]:
    """The ``lerobot-train`` argv.

    ``job_name`` sets the W&B run name. It defaults to ``output_dir.name``.
    Pass a unique name when multiple runs share the basename ``train``.

    Emitted as two tokens inside the fixed block, before ``merge_config_args``,
    so the strict ``(flag, value)`` pair invariant holds and an explicit
    ``--job_name`` in *extra_args* still wins by arriving later.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    resolved_job_name = str(job_name).strip() if job_name and str(job_name).strip() else output_dir.name

    config_type = training_config_type(policy)
    root = Path(dataset_root)
    _check_training_manifest(root)
    if config_type.TRAINER == "lerobot" and (root / "meta/info.json").is_file():
        from behavior_humanoid_policy.data.schema import read_info, require_wrist_views

        require_wrist_views(read_info(root).get("features", {}))
    if policy == "gr00t" and (output_dir / resolved_job_name).is_dir():
        # GR00T automatically resumes from an existing experiment on retry.
        _check_resume_profile(output_dir)
    if launch is None:
        launch = resolve_launch(config_type.for_dataset(root), extra_args or [])
    config, explicit_args = launch.sizing_config.with_launcher_args(launch.extra_args)
    explicit_args = resolve_epochs(config, explicit_args, sizing_root or root, num_gpus=config.num_gpus)
    explicit_args = resolve_checkpoint_interval(config, explicit_args, config_type.fixed_save_freq(sizing_root or root))
    if config_type.TRAINER != "lerobot":
        resume_args: list[str] = []
        if launch.resumed_run and config_type.supports_resume():
            # The recipe's own resume flag; main() stages the checkpoint before launch.
            explicit_args = _without_flag(explicit_args, RESUME_FLAG)
            resume_args = config_type.resume_args(launch.resumed_run)
        return config_type.build_command(
            dataset_root=root,
            output_dir=output_dir,
            job_name=resolved_job_name,
            recipe_args=drop_overridden(
                with_derived_wandb_project(policy_cli_args(config), policy, resolved_job_name),
                [*explicit_args, EPOCHS_FLAG, *config_type.launcher_flags()],
            ),
            extra_args=[*explicit_args, *resume_args],
            **({"num_gpus": config.num_gpus} if config_type.NPROC_ENV else {}),
        )

    num_gpus = config.num_gpus
    command = lerobot_executable(num_gpus) if num_gpus > 1 else lerobot_executable()
    if launch.resumed_run:
        resumed = resume_command(
            launch.resumed_run, explicit_args, executable=command,
            recipe_args=with_derived_wandb_project(policy_cli_args(config), policy, resolved_job_name),
            output_dir=output_dir, job_name=resolved_job_name, device=resolve_device(device))
        return with_mixed_precision(resumed, config_type.mixed_precision(resumed))
    command.extend(dataset_cli_args(root))
    command.extend(
        [
            "--policy.type",
            policy,
            "--policy.device",
            resolve_device(device),
            "--policy.push_to_hub",
            "false",
            "--output_dir",
            str(output_dir),
            "--job_name",
            resolved_job_name,
        ]
    )
    recipe_args = drop_overridden(
        with_derived_wandb_project(policy_cli_args(config), policy, resolved_job_name),
        [EPOCHS_FLAG, *config_type.launcher_flags()],
    )
    command.extend(merge_config_args(recipe_args, explicit_args))
    return with_mixed_precision(command, config_type.mixed_precision(command))


#: The flag a recipe emits for its wandb project. gr00t's trainer spells it with a dash,
#: every lerobot recipe with a dot; both are rewritten by wandb_project_for.
WANDB_PROJECT_FLAGS = ("--wandb.project", "--wandb-project", "--wandb_project")

#: Trailing timestamp of a run_id ("{task}__{policy}__20260913-051220"), which is what
#: makes a project name traceable back to its run directory and SLURM job.
_RUN_STAMP_RE = re.compile(r"(\d{8})[-_](\d{6})")


#: wandb rejects a project name longer than this.
WANDB_PROJECT_MAX_CHARS = 128


def wandb_project_for(policy: str, job_name: str | None = None) -> str:
    """``behavior-humanoid-policy-<task>-<policy>-<training time>``.

    Task and timestamp come from the run_id (``{task}__{policy}__{stamp}``), so a wandb
    project, a run directory and a SLURM job all carry the same strings. A hand-run has
    no run_id: it contributes no task, and its stamp falls back to the output directory
    name and then to the current time.
    """
    task = stamp = None
    if job_name:
        segments = str(job_name).split("__")
        if len(segments) >= 3 and segments[0]:
            task = segments[0]
        found = _RUN_STAMP_RE.findall(str(job_name))
        stamp = "-".join(found[-1]) if found else None
    if stamp is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    parts = ["behavior-humanoid-policy"]
    if task:
        parts.append(task)
    parts.extend([policy, stamp])
    project = "-".join(parts)
    if len(project) > WANDB_PROJECT_MAX_CHARS:
        # Trim the task, never the policy or the stamp: those are what make the name
        # unique, and a truncated stamp would collide across runs.
        budget = WANDB_PROJECT_MAX_CHARS - (len(project) - len(task or ""))
        task = (task or "")[:max(0, budget)].rstrip("-_.")
        parts = ["behavior-humanoid-policy"] + ([task] if task else []) + [policy, stamp]
        project = "-".join(parts)
    return project


def with_derived_wandb_project(args: list[str], policy: str, job_name: str | None) -> list[str]:
    """Replace the recipe's static project name with the derived one.

    Applied to the RECIPE's argv only, never to the user's ``extra_args``, so an explicit
    ``--wandb.project`` on the command line still wins through ``merge_config_args``.
    """
    project = wandb_project_for(policy, job_name)
    out = list(args)
    for index, token in enumerate(out):
        if token in WANDB_PROJECT_FLAGS and index + 1 < len(out):
            out[index + 1] = project
    return out


def default_output_dir(dataset: Path, policy: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_ROOT / f"{dataset.name}-{policy}_{stamp}"


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise argparse.ArgumentError(self, "specify this option only once")
        setattr(namespace, self.dest, values)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_epochs(value: str) -> float:
    epochs = float(value)
    if not math.isfinite(epochs) or epochs <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return epochs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Train a policy locally or submit one Slurm job.",
        epilog="Pass native trainer arguments after --.",
    )
    common = parser.add_argument_group("Common options")
    common.add_argument(
        "--policy", dest="policy_type", default="diffusion", choices=sorted(TRAINING_CONFIGS),
        metavar="NAME", help="Training recipe: %(choices)s. Default: %(default)s.",
    )
    common.add_argument(
        "--dataset", dest="dataset_dir", type=Path, metavar="PATH",
        help="Local LeRobot task, scene, download root (scene/task) or prepared dataset. "
             "Defaults to lerobot_dataset in the repo.",
    )
    common.add_argument("--output-dir", type=Path, metavar="PATH", help="Training output directory.")
    common.add_argument("--num-gpus", metavar="N", type=_positive_int, action=_Once, help="GPUs on one node.")
    common.add_argument("--batch-size", metavar="N", type=_positive_int, action=_Once, help="Samples per GPU per forward pass.")
    budget = common.add_mutually_exclusive_group()
    budget.add_argument("--steps", metavar="N", type=_positive_int, action=_Once, help="Total optimizer updates.")
    budget.add_argument("--epochs", metavar="N", type=_positive_epochs, action=_Once, help="Dataset passes, converted to steps.")
    common.add_argument("--resume-from", metavar="PATH", action=_Once, help="Restore full training state.")
    common.add_argument("--wandb", action="store_true", help="Enable W&B logging. Set WANDB_MODE=offline for local runs.")

    advanced = parser.add_argument_group("Advanced options")
    advanced.add_argument("--device", default="auto", help="ACT, Diffusion and pi05: auto, cuda, mps or cpu.")
    advanced.add_argument("--slurm", action="store_true", help="Submit one Slurm job. Use --dry-run to preview.")
    advanced.add_argument("--save-every", metavar="N", type=_positive_int, action=_Once, help="Optimizer updates per checkpoint.")
    advanced.add_argument("--seed", metavar="N", type=int, action=_Once, help="Nonnegative training seed. Unsupported by GR00T.")
    advanced.add_argument("--job-name", metavar="NAME", help="Training run name. Defaults to the output directory name.")
    advanced.add_argument("--dry-run", action="store_true", help="Print the command without running it.")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    return parser


def final_checkpoint(policy: str, output: Path) -> tuple[str, str]:
    """Report the last numbered directory for the batch log, without rollout validation."""
    from behavior_humanoid_policy.checkpoint.selection import candidate_dirs
    from behavior_humanoid_policy.policy.xr1 import train_adapter as xr1

    layout = training_config_type(policy).CHECKPOINTS
    if policy == "xr1":
        path = xr1.checkpoint_dir(output)
    else:
        if policy == "dreamzero":
            # DreamZero has no rollout selector. The log also accepts nested HF runs.
            paths = (p for pattern in ("", "*/") for p in output.glob(f"{pattern}{layout.prefix}*")
                     if p.is_dir() and not p.is_symlink())
        else:
            paths = candidate_dirs(policy, output)
        steps = ((int(step), p) for p in paths if (step := layout.step_text(p)) and step.isascii())
        _, path = max(steps, default=(0, None))
        if path is None:
            return "", ""
    # Psi0 status has always recorded the checkpoint path with a null final_step.
    return ("" if policy == "psi0" else layout.step_text(path) or ""), str(path)


def _native_int(args: list[str], flag: str, default: int) -> int:
    """GR00T and XR1 use --flag N or --flag=N. Bare Hydra keys do not set nproc."""
    result = default
    for index, token in enumerate(args):
        if token == flag:
            if index + 1 == len(args):
                raise ValueError(f"{flag} needs a value")
            result = int(args[index + 1])
        elif token.startswith(flag + "="):
            result = int(token.split("=", 1)[1])
    return result


def submit_slurm(args: argparse.Namespace, dataset_root: Path, launch: TrainingLaunch) -> None:
    _check_training_manifest(dataset_root)
    script = REPO_ROOT / "slurm" / "sbatch_train_lerobot.sh"
    if not script.is_file():
        raise ValueError(f"--slurm needs a shared checkout with {script}")
    config, extra = launch.sizing_config, launch.extra_args
    recipe = type(config)
    device = arg_value(extra, "--policy.device") if recipe.TRAINER == "lerobot" else None
    if (device or args.device).lower().partition(":")[0] not in ("auto", "cuda"):
        raise ValueError("--slurm requests GPUs. Use --device auto or cuda.")
    output = args.output_dir.expanduser().absolute() if args.output_dir else None
    if not args.dry_run:
        if not os.environ.get("DATA_ROOT"):
            raise ValueError("--slurm requires DATA_ROOT for the job's shared caches")
        dataset_total_frames(dataset_root)
        if output and Path(f"{output}.log").is_symlink():
            raise ValueError(f"Refusing to write through log symlink: {output}.log")
        if output and (output.is_symlink() or
                       (output.exists() and (recipe.TRAINER == "lerobot" or not output.is_dir()))):
            raise ValueError(f"Choose a fresh --output-dir instead of {output}")
    job = {
        "BHP_REPO_ROOT": str(REPO_ROOT),
        "POLICY_TYPE": args.policy_type,
        "DATASET_DIR": str(dataset_root),
        "OUTPUT_DIR": str(output) if output else "",
        "BHP_RUN_NAME": args.job_name or "",
    }

    count = config.num_gpus
    if recipe.NPROC_ENV:
        job[recipe.NPROC_ENV] = str(count)

    command = [
        "sbatch", "--export=ALL", "--nodes=1", f"--gres=gpu:{count}",
        f"--job-name=bhp-{args.policy_type}", f"--chdir={Path.cwd()}",
        "--output=%x-%j.out", "--error=%x-%j.err",
        str(script), "--bhp-train", f"--device={args.device}",
    ]
    if args.num_gpus is not None:
        command.append(f"--num-gpus={count}")
    command.extend(["--", *extra])
    unset = ("DATASET_REPO_ID", "DATASET_REVISION",
             "TASK", "EXTRA_ARGS", "BHP_EXTRA_ARGV", "BHP_DRY_RUN", "BHP_STATUS_DIR",
             "BHP_JOB", "SLURM_JOB_ID", "SLURM_JOBID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")
    if args.dry_run:
        if task_roots(dataset_root):
            sized = resolve_epochs(config, extra, dataset_root, num_gpus=count)
            launch.report(config.with_arg_overrides(sized).steps)
        else:
            needs_frames = _has_flag(extra, EPOCHS_FLAG) or (
                config.epochs is not None and not _has_flag(extra, recipe.flag_for("steps")))
            launch.report(None if needs_frames else config.steps)
        changes = [f"-u{name}" for name in unset] + [f"{key}={value}" for key, value in job.items()]
        print(shlex.join(["env", *changes, *command]))
        return
    env = {k: v for k, v in os.environ.items() if k not in unset}
    env.update(job)
    raise SystemExit(subprocess.run(command, env=env, check=False).returncode)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    dataset_root = (args.dataset_dir or DEFAULT_DATASET_PATH).expanduser().resolve()
    if args.output_dir and args.output_dir.expanduser().resolve().is_relative_to(dataset_root):
        parser.error("Choose an --output-dir outside the input dataset")
    config_root = dataset_root
    recipe = training_config_type(args.policy_type)
    try:
        if not args.slurm:
            from behavior_humanoid_policy.data.prepare import prepare

            dataset_root = prepare(dataset_root, args.policy_type, dry_run=args.dry_run)
            if not args.dry_run:
                config_root = dataset_root
        launch = resolve_launch(recipe.for_dataset(config_root), args.extra_args, args)
        resumed_run = launch.resumed_run
    except (ValueError, OSError) as error:
        parser.error(str(error))

    if args.slurm:
        try:
            return submit_slurm(args, dataset_root, launch)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    output_dir = args.output_dir or default_output_dir(dataset_root, args.policy_type)
    try:
        command = build_train_command(
            dataset_root,
            policy=args.policy_type,
            device=args.device,
            output_dir=output_dir,
            launch=launch,
            sizing_root=config_root if args.dry_run else None,
            job_name=args.job_name,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(" ".join(command))
    if args.dry_run:
        launch.report(launch.sizing_config.with_arg_overrides(command).steps)
        return
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    config = launch.sizing_config.for_command(launch.extra_args, command)
    config.preflight(dataset_root)
    if args.policy_type in ("gr00t", "psi0"):
        from behavior_humanoid_policy.training.rate import record_fps

        resume = resumed_run or arg_value(launch.extra_args, "--train.resume_from_checkpoint")
        record_fps(dataset_root, output_dir, args.policy_type, resume=resume)
    command = config.prepare_command(command, output_dir)
    if resumed_run and recipe.TRAINER != "lerobot" and recipe.supports_resume():
        recipe.prepare_resume(Path(resumed_run), output_dir, args.job_name or output_dir.name, command)
    wanted = config.num_gpus
    if wanted > 1 and "--num_processes" in command:
        import torch

        if torch.cuda.device_count() < wanted:
            raise SystemExit(
                f"{args.policy_type} on this dataset trains on {wanted} GPUs but this job sees "
                f"{torch.cuda.device_count()}; request {wanted} GPUs (--gres=gpu:<type>:{wanted})"
            )
    run_env = config.prepare_run(dataset_root, output_dir, command, resuming=bool(resumed_run))
    raise SystemExit(
        subprocess.run(
            command,
            cwd=str(recipe.run_cwd(output_dir)),
            env=run_env,
            check=False,
        ).returncode
    )


if __name__ == "__main__":
    main()
