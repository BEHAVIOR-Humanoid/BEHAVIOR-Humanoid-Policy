"""The action rate is the converted dataset's fps, after frame skipping."""
from __future__ import annotations

import json
from functools import wraps
from pathlib import Path


def checked_fps(value: object, source: str | Path) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{source} must declare a positive integer fps")
    return value


def read_record(path: Path) -> dict:
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read training fps from {path}: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path} for training fps")
    return record


def dataset_fps(*roots: Path) -> int:
    """A rollout can only reproduce one rate across all training splits."""
    rates = set()
    for root in roots:
        path = root / "meta/info.json"
        rates.add(checked_fps(read_record(path).get("fps"), path))
    if len(rates) != 1:
        raise ValueError(f"Expected one training fps across {roots}, found {sorted(rates)}")
    return rates.pop()


def fps_file(model_dir: Path, policy: str) -> Path | None:
    if policy not in ("gr00t", "psi0"):
        return None
    if policy == "psi0" and model_dir.parent.name == "checkpoints":
        model_dir = model_dir.parent.parent
    root = model_dir
    if policy == "gr00t" and root.name.startswith("checkpoint-"):
        root = root.parent
    if policy == "psi0" and root.parent.name == "finetune":
        root = root.parent
    for directory in (model_dir, root, root.parent):
        path = directory / "dataset_fps.json"
        if path.is_file():
            return path
    return None


def record_fps(dataset: Path, output: Path, policy: str, *, resume=None) -> None:
    roots = [dataset]
    if policy == "psi0":
        from ..policy.psi0 import TrainingConfig

        roots = TrainingConfig.train_roots(dataset)
    fps = dataset_fps(*roots)
    if resume:
        saved = run_fps(Path(resume).expanduser(), policy)
        if saved is not None and saved != fps:
            raise ValueError(f"Cannot resume a {saved} Hz checkpoint at {fps} Hz")
    path = output / "dataset_fps.json"
    if path.exists():
        if checked_fps(read_record(path).get("fps"), path) != fps:
            raise ValueError(f"{path}: cannot change the training fps")
        return
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fps": fps}) + "\n")


def run_fps(model_dir: Path, policy: str) -> int | None:
    if path := fps_file(model_dir, policy):
        return checked_fps(read_record(path).get("fps"), path)
    for directory in (model_dir, *model_dir.parents):
        if directory.name == "runs":
            break
        for name, field in (("status.json", "policy_type"), ("pipeline_request.json", "policy")):
            path = directory / name
            if path.is_file():
                record = read_record(path)
                if record.get(field) == policy and record.get("dataset_dir"):
                    return dataset_fps(Path(record["dataset_dir"]))
    return None


def install_lerobot_dataset(trainer) -> None:
    """Check saved camera selections and pin the loaded dataset's fps to the checkpoint."""
    from behavior_humanoid_policy.data.schema import WRIST_IMAGE_KEYS

    make_dataset = trainer.make_dataset
    save_checkpoint = trainer.save_checkpoint
    fps = None

    @wraps(make_dataset)
    def load(cfg):
        nonlocal fps
        if cfg.policy.input_features and tuple(cfg.policy.image_features) != WRIST_IMAGE_KEYS:
            raise ValueError(f"Training requires checkpoint cameras in this order: {WRIST_IMAGE_KEYS}")
        dataset = make_dataset(cfg)
        fps = checked_fps(dataset.meta.fps, "LeRobot dataset")
        return dataset

    @wraps(save_checkpoint)
    def save(checkpoint_dir, *args, **kwargs):
        if fps is None:
            raise RuntimeError("Cannot save a checkpoint before loading the training dataset")
        result = save_checkpoint(checkpoint_dir, *args, **kwargs)
        path = Path(checkpoint_dir) / "pretrained_model/dataset_fps.json"
        path.write_text(json.dumps({"fps": fps}) + "\n")
        return result

    trainer.make_dataset = load
    trainer.save_checkpoint = save
