"""Dataset metadata checks shared by conversion and training."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

STATE_NAMES = (
    [f"body.{i}" for i in range(29)]
    + [f"hand_left.{i}" for i in range(7)]
    + [f"hand_right.{i}" for i in range(7)]
    + [f"neck.{i}" for i in range(2)]
    + ["projected_gravity.x", "projected_gravity.y", "projected_gravity.z"]
)

ACTION_NAMES = (
    [f"sonic_token.{i}" for i in range(64)]
    + [f"hand_left.{i}" for i in range(7)]
    + [f"hand_right.{i}" for i in range(7)]
    + [f"neck.{i}" for i in range(2)]
)

DEFAULT_EMBODIMENT = "behavior_humanoid"
CAMERA_LAYOUTS = ("rgb", "replay", "videos")
WRIST_VIEWS = ("left", "wrist_left", "wrist_right")
WRIST_IMAGE_KEYS = tuple(f"observation.images.{view}" for view in WRIST_VIEWS)


def require_wrist_views(features: Mapping) -> None:
    missing = [key for key in WRIST_IMAGE_KEYS if features.get(key, {}).get("dtype") != "video"]
    if missing:
        raise ValueError(f"Wrist training requires video features in meta/info.json: missing {', '.join(missing)}")


def manifest_camera_layout(manifest: Mapping) -> str:
    """Infer the source camera layout for v3.0 manifests that predate this field."""
    recorded = manifest.get("camera_layout")
    if recorded:
        return str(recorded)
    return "replay" if manifest.get("wrist") or manifest.get("ego_from_replay") else "rgb"


LANGUAGE_VERSION = 4
#: The policies that read a prompt; ACT and Diffusion take none.
LANGUAGE_POLICIES = ('pi05', 'gr00t', 'xr1', 'psi0', 'dreamzero')


def language_version_problem(manifest: dict[str, Any]) -> str | None:
    """Why a dataset with ``manifest`` does not hold this code's language, or None."""
    version = manifest.get('language_version')
    if version == LANGUAGE_VERSION:
        return None
    return f"Unsupported language version {version!r}. Convert the dataset again with full-task instructions."


def cache_root() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "bhp"
    return Path(os.environ.get("BHP_DATASET_CACHE", base / "datasets")).expanduser().resolve()


def read_info(root: Path) -> dict:
    return json.loads((Path(root) / "meta/info.json").read_text())


def task_roots(root: Path) -> list[Path]:
    if (root / "meta/info.json").is_file():
        return [root]
    tasks, nested = [], []
    for child in root.glob("[!.]*"):
        if (child / "meta/info.json").is_file():
            tasks.append(child)
        elif child.is_dir():
            nested.extend(info.parents[1] for info in child.glob("[!.]*/meta/info.json") if info.is_file())
    if tasks and nested:
        raise ValueError(f"{root} mixes task and scene directories. Point --dataset at one layout.")
    return sorted(tasks or nested)


def feature_width(features: Mapping, key: str) -> int:
    shape = features.get(key, {}).get("shape", [])
    if len(shape) != 1 or type(shape[0]) is not int or shape[0] < 1:
        raise ValueError(f"{key} must declare a positive one-dimensional shape, got {shape}")
    return shape[0]


def dimensions(info: Mapping) -> tuple[int, int]:
    """State and action widths. Psi0 stores its action in separate columns."""
    features = info.get("features", {})
    state = feature_width(features, "observation.state")
    keys = ("action.body_token", "action", "action.neck") if "action.body_token" in features else ("action",)
    action = sum(feature_width(features, key) for key in keys if key in features)
    if "action" not in features:
        raise ValueError("dataset has no action feature")
    return state, action


def sonic_action_ranges(width: int) -> dict[str, tuple[int, int]]:
    """SONIC adapters need semantic groups, in addition to the dense tensor width."""
    if width not in (78, 80):
        raise ValueError(f"SONIC action must have 78 or 80 values, got {width}")
    groups = {"sonic_latent": (0, 64), "left_hand": (64, 71), "right_hand": (71, 78)}
    if width == 80:
        groups["neck"] = (78, 80)
    return groups


def psi0_widths(info: Mapping) -> dict[str, int]:
    features = info.get("features", {})
    widths = {key: feature_width(features, key)
              for key in ("observation.state", "action.body_token", "action")}
    if "action.neck" in features:
        widths["action.neck"] = feature_width(features, "action.neck")
    if widths["action.body_token"] != 64 or widths["action"] != 14:
        raise ValueError("Psi0 SONIC columns must contain 64 body tokens and 14 hand joints")
    if "action.neck" in widths and widths["action.neck"] != 2:
        raise ValueError("Psi0 neck column must contain 2 joints")
    return widths
