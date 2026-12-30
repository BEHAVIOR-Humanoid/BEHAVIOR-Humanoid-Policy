from __future__ import annotations

import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

from .schema import (
    LANGUAGE_POLICIES, WRIST_IMAGE_KEYS, cache_root,
    read_info, require_wrist_views, task_roots,
)
from ..policy import dataset_format
from ..policy.xr1 import train_adapter as xr1

_NATIVE = {
    "gr00t": ("v2.1", {"strict": True}),
    "psi0": ("v2.0", {"strict": True, "val_fraction": 0.0}),
    "xr1": (xr1.FORMAT, {}),
}


def convert(source: Path, output: Path, fmt: str) -> None:
    _, options = _NATIVE[fmt]
    module = import_module(f"..policy.{fmt}.convert", __package__)
    module.convert_session(source, output, **options)


def _metadata(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing {path}. Point --dataset at a finished BHP LeRobot v3.0 dataset.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def check_source(source: Path, policy: str) -> None:
    info = _metadata(source / "meta/info.json")
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"{source}/meta/info.json must declare codebase_version 'v3.0'")
    fps = info.get("fps")
    if type(fps) is not int or fps < 1:
        raise ValueError(f"{source}/meta/info.json must declare a positive integer fps")
    features = info.get("features")
    if not isinstance(features, dict) or not all(isinstance(spec, dict) for spec in features.values()):
        raise ValueError(f"Invalid features in {source}/meta/info.json")
    videos = {key: spec.get("shape") for key, spec in features.items() if spec.get("dtype") == "video"}
    invalid_directory_name = any("/" in key or key in ("", ".", "..") for key in videos)
    if not videos or invalid_directory_name:
        raise ValueError(f"Missing or invalid video feature names in {source}/meta/info.json")

    require_wrist_views(features)
    if policy == "xr1":
        if fps != xr1.FPS or any(videos[k] != [224, 224, 3] for k in WRIST_IMAGE_KEYS):
            raise ValueError(f"XR1 needs {xr1.FPS} Hz and 224x224 images for the left eye and both wrists.")
    from .lerobot_v3 import LeRobotV3Source

    dataset = LeRobotV3Source(source)
    if policy in LANGUAGE_POLICIES:
        _ = dataset.entries
    else:
        dataset.check_task_indices()
    if not dataset.manifest:
        return
    if dataset.manifest.get("source_format"):
        raise ValueError(f"{source}/conversion_manifest.json must list the original v3.0 episodes")
    if info["total_frames"] != dataset.manifest.get("total_frames"):
        raise ValueError(f"{source}/meta/info.json and conversion_manifest.json disagree on total_frames")


def _cached(target: Path, version: str, build, dry_run: bool) -> Path:
    """All builders stage beside their target and publish by atomic rename."""
    print(f"[bhp-train] prepare {version} -> {target}", file=sys.stderr)
    if dry_run:
        return target
    import fcntl

    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            build(target)
        info = read_info(target)
        if info.get("codebase_version") != version or not info.get("total_frames"):
            raise ValueError(f"Incomplete cached dataset at {target}")
        from ..language.stage_language import dataset_language

        dataset_language(target)
        if version != "v3.0":
            record = json.loads((target / "conversion_manifest.json").read_text())
            if len(record.get("episodes", [])) != info["total_episodes"] or record.get("skipped"):
                raise ValueError(f"Incomplete cached conversion at {target}")
    return target


def prepare(root: Path, policy: str, *, dry_run: bool = False) -> Path:
    """Plan or build one immutable cache entry per ordered input set and conversion."""
    root = root.expanduser().resolve()
    fmt = dataset_format(policy)
    tasks = task_roots(root)
    if not tasks:
        raise FileNotFoundError(f"No LeRobot meta/info.json found under {root}")
    if tasks == [root]:
        version = read_info(root).get("codebase_version")
        if version != "v3.0":
            if version and (fmt not in _NATIVE or version != _NATIVE[fmt][0]):
                raise ValueError(f"{root}: incompatible {version} dataset for {policy}")
            if policy in LANGUAGE_POLICIES and (version or not dry_run):
                from ..language.stage_language import dataset_language

                dataset_language(root)
            return root
    elif any(read_info(task).get("codebase_version") != "v3.0" for task in tasks):
        raise ValueError(f"{root}: dataset directories must contain only v3.0 task roots")

    from .lerobot_v3 import fingerprint

    for task in tasks:
        check_source(task, policy)
    if len(tasks) == 1 and fmt == "lerobot":
        return tasks[0]
    cache = cache_root()
    if any(cache.is_relative_to(p.resolve()) for p in [root, *tasks]):
        raise ValueError("Set BHP_DATASET_CACHE outside the input dataset")
    sources = [fingerprint(p) for p in tasks]

    def destination(kind: str, **options) -> Path:
        # Bump this version when conversion semantics change.
        payload = json.dumps([2, sources, kind, options], sort_keys=True)
        return cache / kind / hashlib.sha256(payload.encode()).hexdigest() / root.name

    source = tasks[0]
    if len(tasks) > 1:
        from .merge import merge

        source = _cached(destination("merged", link_videos=True), "v3.0",
                         lambda out: merge(tasks, out), dry_run)
    if fmt == "lerobot":
        return source

    version, options = _NATIVE[fmt]
    target = destination(fmt, version=version, **options)
    return _cached(target, version, lambda out: convert(source, out, fmt), dry_run)
