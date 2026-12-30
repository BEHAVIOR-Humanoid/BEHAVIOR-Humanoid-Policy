"""List complete checkpoints, select rollout steps and identify the files needed for inference.

Each trainer lays its checkpoints out differently under the run's ``train/`` directory
(``OUTPUT_DIR`` of slurm/sbatch_train_lerobot.sh):

========================  ==========================================================
ACT, Diffusion, pi0.5     ``train/checkpoints/<step>/{pretrained_model,training_state}``
GR00T                     ``train/<run name>/checkpoint-<step>/`` (HF Trainer + DeepSpeed)
Psi0                      ``train/finetune/<run>/checkpoints/ckpt_<step>/`` (accelerate)
XR1                       ``train/checkpoint-<step>/`` (+ ``trainer.ckpt/`` for resume)
========================  ==========================================================

A checkpoint counts only when it is *complete*: everything a resume reads and everything
a rollout reads is on disk. A job killed at its time limit can leave a half-written one.

For a direct launch, give the run directory, policy and dataset to report effective epochs.

    python -m behavior_humanoid_policy.checkpoint.selection <run dir> --policy act --dataset <dataset dir>

The Slurm wrapper records the policy and dataset in ``train/status.json``. Older runs may
have ``pipeline_request.json``. Use ``--also`` for source runs missing from the recorded
chain or launch logs and ``--effective-batch`` when the launch settings are unavailable.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..policy import TRAINING_CONFIGS, rollout_backend
from ..policy.gr00t import train_adapter as gr00t
from ..policy.checkpoints import CheckpointLayout
from ..training.rate import fps_file
from ..policy.xr1.train_adapter import ROLLOUT_FILES as XR1_REQUIRED

_SELECTABLE = tuple(name for name, recipe in TRAINING_CONFIGS.items() if recipe.CHECKPOINTS.search_roots)
LEROBOT_POLICIES = tuple(sorted(name for name in _SELECTABLE if rollout_backend(name) == "lerobot"))
LEROBOT_REQUIRED = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")


@dataclass(frozen=True, order=True)
class Checkpoint:
    step: int
    path: str
    #: The pipeline run directory (``<run>``, the parent of ``train/``) that holds it.
    run_dir: str = ""


def _layout(policy: str) -> CheckpointLayout:
    if policy not in _SELECTABLE:
        raise ValueError(f"unknown policy {policy!r}")
    return TRAINING_CONFIGS[policy].CHECKPOINTS


def checkpoint_step(policy: str, path: Path) -> int | None:
    """The step a checkpoint directory's name encodes, or None when it is not one."""
    digits = _layout(policy).step_text(Path(path))
    return int(digits) if digits is not None else None


def is_complete(policy: str, path: Path) -> bool:
    """Whether *path* holds everything a resume and a rollout read."""
    path = Path(path)
    step = checkpoint_step(policy, path)
    if step is None or not path.is_dir():
        return False
    if policy in LEROBOT_POLICIES:
        # LeRobot writes training_step.json first and the optimizer state (~25 GB for pi0.5,
        # ~40 s) after it, each optimizer's param groups last: a save cut off in between has
        # an optimizer_state.safetensors without its optimizer_param_groups.json.
        state = path / "training_state"
        return (all((path / "pretrained_model" / name).is_file() for name in LEROBOT_REQUIRED)
                and (state / "training_step.json").is_file()
                and all((weights.parent / "optimizer_param_groups.json").is_file()
                        for weights in state.rglob("optimizer_state.safetensors")))
    if policy == "gr00t":
        processor = gr00t.processor_dir(path)
        return ((path / "config.json").is_file()
                and any(path.glob("model*.safetensors"))
                and gr00t.resume_gpu_count(path, str(step)) > 0
                and all((processor / name).is_file() for name in gr00t.PROCESSOR_FILES))
    if policy == "psi0":
        run = path.parent.parent
        return ((path / "model.safetensors").is_file()
                and (path / "optimizer.bin").is_file()
                and any(path.glob("random_states_*.pkl"))
                and (run / "argv.txt").is_file() and (run / "run_config.json").is_file())
    if policy == "xr1":
        return all((path / name).is_file() for name in XR1_REQUIRED) and (path / "trainer.ckpt").exists()
    raise ValueError(f"unknown policy {policy!r}")


def candidate_dirs(policy: str, train_dir: Path) -> list[Path]:
    """Every directory under *train_dir* named like one of *policy*'s checkpoints."""
    train_dir = Path(train_dir)
    layout = _layout(policy)
    return [
        path
        for root in layout.search_roots
        for path in train_dir.glob(f"{root}{layout.prefix}*")
        if path.is_dir() and not path.is_symlink() and layout.step_text(path) is not None
    ]


def list_checkpoints(policy: str, run_dir: Path) -> list[Checkpoint]:
    """The complete checkpoints of one pipeline run (``<run>/train``), by step."""
    run_dir = Path(run_dir)
    found = {}
    for path in candidate_dirs(policy, run_dir / "train"):
        if is_complete(policy, path):
            step = checkpoint_step(policy, path)
            found[step] = Checkpoint(step, str(path), str(run_dir))
    return [found[step] for step in sorted(found)]


def chain_checkpoints(policy: str, run_dirs: Iterable[Path]) -> list[Checkpoint]:
    """Complete checkpoints across a resumed chain, oldest run first.

    A step present in several runs (GR00T hard-links the checkpoint it resumes from into
    the new run) is kept once, from the newest run that has it.
    """
    by_step: dict[int, Checkpoint] = {}
    for run_dir in run_dirs:
        for checkpoint in list_checkpoints(policy, Path(run_dir)):
            by_step[checkpoint.step] = checkpoint
    return [by_step[step] for step in sorted(by_step)]


def effective_epochs(step: int, effective_batch: int, frames: int) -> float:
    """``step * examples per step / dataset frames``."""
    return float(step) * float(effective_batch) / float(frames)


def select_rollout_checkpoints(checkpoints: Sequence[Checkpoint]) -> list[Checkpoint]:
    """``[last]`` or ``[last, second]``: the checkpoints a finished run rolls out.

    The second is the middle one, for every
    policy: the earlier checkpoint whose effective epochs are closest to half the last's;
    among equally close ones, the earlier. A chain's epochs are counted with one effective
    batch and one dataset (:func:`effective_epochs`), so they are proportional to steps, and
    this is the checkpoint whose step is closest to half the last step: picking it needs
    neither the batch nor the dataset.

    The second is dropped when the last is the only checkpoint.
    """
    unique = {c.step: c for c in checkpoints}
    ordered = [unique[step] for step in sorted(unique)]
    if not ordered:
        return []
    last, earlier = ordered[-1], ordered[:-1]
    if not earlier:
        return [last]
    # |step - last/2|, doubled to stay in integers; min() keeps the first of equal keys and
    # the list is ascending, so a tie goes to the earlier checkpoint.
    return [last, min(earlier, key=lambda c: abs(2 * c.step - last.step))]


# inference files: what a pushed checkpoint must contain for slurm/sbatch_rollout.sh
def _files_under(root: Path, prefix: str = "") -> list[tuple[Path, str]]:
    return sorted((path, f"{prefix}{path.relative_to(root).as_posix()}")
                  for path in root.rglob("*") if path.is_file())


class MissingInferenceFile(ValueError):
    pass


def inference_files(policy: str, checkpoint: Path, *, run_dir: Path | None = None) -> list[tuple[Path, str]]:
    """``(source file, path inside the pushed checkpoint)`` for what a rollout loads.

    The pushed directory passes slurm/sbatch_rollout.sh's checks as ``CHECKPOINT``.
    Optimizer, scheduler, RNG and trainer state are left out. Raises
    :class:`MissingInferenceFile` when the checkpoint lacks something the rollout reads.
    """
    checkpoint = Path(checkpoint)
    out: list[tuple[Path, str]] = []
    if policy in LEROBOT_POLICIES:
        model = checkpoint / "pretrained_model"
        lacking = [n for n in LEROBOT_REQUIRED if not (model / n).is_file()]
        if lacking:
            raise MissingInferenceFile(f"{model} lacks {', '.join(lacking)}")
        out = _files_under(model, "pretrained_model/")
    elif policy == "gr00t":
        keep_top = ("config.json", "model.safetensors.index.json", *gr00t.PROCESSOR_FILES)
        for path in sorted(checkpoint.iterdir()):
            if path.is_file() and (path.name in keep_top or fnmatch.fnmatch(path.name, "model*.safetensors")):
                out.append((path, path.name))
        for sub in ("processor", "experiment_cfg"):
            if (checkpoint / sub).is_dir():
                out.extend(_files_under(checkpoint / sub, f"{sub}/"))
        names = {rel for _, rel in out}
        processor = gr00t.processor_dir(checkpoint).relative_to(checkpoint)
        required = ["config.json"] + [(processor / name).as_posix() for name in gr00t.PROCESSOR_FILES]
        lacking = [n for n in required if n not in names]
        if not any(fnmatch.fnmatch(n, "model*.safetensors") for n in names):
            lacking.append("model*.safetensors")
        if lacking:
            raise MissingInferenceFile(f"{checkpoint} lacks {', '.join(lacking)}")
    elif policy == "psi0":
        # The loader wants the RUN directory: argv.txt and run_config.json beside
        # checkpoints/ckpt_<step>. Ship that shape with this one step in it.
        run = checkpoint.parent.parent
        for path in sorted(run.iterdir()):
            if path.name != "dataset_fps.json" and path.is_file() and path.suffix in (".json", ".txt"):
                out.append((path, path.name))
        for path in sorted(checkpoint.iterdir()):
            if path.is_file() and path.suffix in (".safetensors", ".json"):
                out.append((path, f"checkpoints/{checkpoint.name}/{path.name}"))
        names = {rel for _, rel in out}
        lacking = [n for n in ("argv.txt", "run_config.json", f"checkpoints/{checkpoint.name}/model.safetensors")
                   if n not in names]
        if lacking:
            raise MissingInferenceFile(f"{run} lacks {', '.join(lacking)}")
    elif policy == "xr1":
        lacking = [n for n in XR1_REQUIRED if not (checkpoint / n).is_file()]
        if lacking:
            raise MissingInferenceFile(f"{checkpoint} lacks {', '.join(lacking)}")
        for path in sorted(checkpoint.iterdir()):
            if path.is_file():
                out.append((path, path.name))
        out.extend(_files_under(checkpoint / "processor", "processor/"))
    else:
        raise ValueError(f"unknown policy {policy!r}")
    if rate := fps_file(checkpoint, policy):
        if run_dir is None or rate.resolve().is_relative_to(run_dir.resolve()):
            out.append((rate, rate.name))
    return [(path, rel) for path, rel in out if path.name != "training_stage_language.json"]


_RESUME_RE = re.compile(r"--resume(?:_from)?[= ]+['\"]?(/[^\s'\"]+)")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def trained_init(chain: Iterable[Path | str]) -> dict | None:
    """Return the first recorded initialization in a run chain, including older train/ snapshots."""
    from ..policy.gr00t.stats_merge import INIT_SNAPSHOT as gr00t_init
    from ..policy.pi05.train_adapter import INIT_SNAPSHOT as pi05_init, init_path

    for run in chain:
        root = Path(run)
        for path in (init_path(root / "train"), root / pi05_init, root / gr00t_init,
                     root / "train" / pi05_init, root / "train" / gr00t_init):
            if snapshot := _read_json(path):
                return snapshot
    return None


def resume_source(run_dir: Path) -> Path | None:
    """The run directory *run_dir* resumed from, read off its launch logs, or None."""
    run_dir = Path(run_dir)
    for head in _log_heads(run_dir):
        match = _RESUME_RE.search(head)
        if not match:
            continue
        path = Path(match.group(1))
        for candidate in (path, *path.parents):
            if candidate.name == "train":
                source = candidate.parent
                return source if source.resolve() != run_dir.resolve() else None
    return None


_PROCESSES_RE = re.compile(r"--num_processes[= ]+(\d+)")
_DATASET_RE = re.compile(r"(?:DATASET_DIR=|--dataset_dir[= ]+|--dataset[= ]+)(/[^\s'\"]+)")
_POLICY_RE = re.compile(r"__(" + "|".join(map(re.escape, _SELECTABLE)) + r")__")


def _log_heads(run_dir: Path) -> list[str]:
    heads = []
    for log in [*sorted(Path(run_dir).glob("slurm/*.out")), *sorted(Path(run_dir).glob("slurm-*.out")),
                Path(run_dir) / "train.log"]:
        try:
            with open(log, encoding="utf-8", errors="ignore") as handle:
                heads.append("".join(line for _, line in zip(range(200), handle)))
        except OSError:
            continue
    return heads


def recorded_effective_batch(policy: str, checkpoints: Sequence[Checkpoint]) -> tuple[int, str] | None:
    """A LeRobot run's actual examples per step: its saved batch_size x its launch's processes."""
    if policy not in LEROBOT_POLICIES or not checkpoints:
        return None
    newest = checkpoints[-1]
    config = _read_json(Path(newest.path) / "pretrained_model" / "train_config.json")
    if not isinstance(config.get("batch_size"), int):
        return None
    processes = 1
    for head in _log_heads(Path(newest.run_dir)):
        match = _PROCESSES_RE.search(head)
        if match:
            processes = int(match.group(1))
            break
    return config["batch_size"] * processes, f"train_config.json batch_size {config['batch_size']} x {processes} process(es)"


def run_chain(run_dir: Path, also: Sequence[Path] = ()) -> list[Path]:
    """*run_dir* and every run it continued, oldest first."""
    run_dir = Path(run_dir)
    request = _read_json(run_dir / "pipeline_request.json")
    if request.get("chain"):
        earlier = [Path(p) for p in request["chain"]]
    else:
        earlier, current = [], run_dir
        for _ in range(32):
            source = resume_source(current)
            if source is None or source in earlier:
                break
            earlier.insert(0, source)
            current = source
    runs = [*[Path(p) for p in also if Path(p) not in earlier], *earlier, run_dir]
    return list(dict.fromkeys(runs))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m behavior_humanoid_policy.checkpoint.selection",
        description="Print the checkpoints a run rolls out (the last, and the second: the one closest "
                    "to half the last's epochs) with their effective epochs.")
    parser.add_argument("run_dir", type=Path, help="the run directory (the parent of train/)")
    parser.add_argument("--also", action="append", type=Path, default=[],
                        help="another run of the same chain, e.g. the run a resume started from")
    parser.add_argument("--policy", help="default: policy_type from train/status.json")
    parser.add_argument("--dataset", type=Path, help="default: dataset_dir from train/status.json")
    parser.add_argument("--effective-batch", type=int,
                        help="examples per step; default: the recipe's for this dataset (pass it when the "
                             "run overrode batch size or GPUs)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)

    status = _read_json(args.run_dir / "train" / "status.json")
    request = _read_json(args.run_dir / "pipeline_request.json")
    named = _POLICY_RE.search(args.run_dir.resolve().name)
    policy = args.policy or status.get("policy_type") or request.get("policy") or (named.group(1) if named else None)
    dataset = args.dataset or (Path(status["dataset_dir"]) if status.get("dataset_dir") else None) \
        or (Path(request["dataset_dir"]) if request.get("dataset_dir") else None)
    if dataset is None:   # a job still running has no status.json yet: read its launch line
        for head in _log_heads(args.run_dir):
            match = _DATASET_RE.search(head)
            if match:
                dataset = Path(match.group(1))
                break
    if policy not in _SELECTABLE:
        parser.error(f"unknown policy {policy!r}; pass --policy")
    config_type = TRAINING_CONFIGS[policy]
    runs = run_chain(args.run_dir, args.also)
    checkpoints = chain_checkpoints(policy, runs)
    batch, batch_source = args.effective_batch, "--effective-batch"
    if batch is None:
        recorded = recorded_effective_batch(policy, checkpoints)
        if recorded:
            batch, batch_source = recorded
    frames = None
    if dataset is not None:
        if batch is None:
            batch, batch_source = int(config_type.for_dataset(dataset).effective_batch()), "recipe default"
        try:
            frames = int(config_type.training_frames(dataset))
        except (OSError, ValueError):
            frames = None
    chosen = select_rollout_checkpoints(checkpoints)

    def epochs(c: Checkpoint) -> float | None:
        return round(effective_epochs(c.step, batch, frames), 2) if batch and frames else None

    roles = {c.step: role for c, role in zip(chosen, ("last", "second"))}
    rows = [{"step": c.step, "epochs": epochs(c), "role": roles.get(c.step, ""), "path": c.path}
            for c in checkpoints]
    if args.json:
        print(json.dumps({"policy": policy, "dataset": str(dataset) if dataset else None,
                          "effective_batch": batch, "effective_batch_source": batch_source, "frames": frames, "runs": [str(r) for r in runs],
                          "rollout": [r for r in rows if r["role"]], "checkpoints": rows}, indent=2))
        return 0
    print(f"policy {policy}; dataset {dataset}; effective batch {batch} ({batch_source}); frames {frames}")
    print("runs: " + " -> ".join(str(r) for r in runs))
    for row in rows:
        shown = "-" if row["epochs"] is None else f"{row['epochs']:.2f}"
        print(f"{row['role']:>6}  step {row['step']:>8}  epochs {shown:>7}  {row['path']}")
    if not chosen:
        print("no complete checkpoint", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
