"""Resolve the optional validation split written by the Ψ₀ converter."""
from __future__ import annotations

import json
from pathlib import Path


def _manifest(root: Path) -> dict:
    path = root / "conversion_manifest.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return manifest


def validation_root(dataset_root: Path) -> Path | None:
    """Locate a declared sibling locally, even after the pair has moved."""
    root = Path(dataset_root).expanduser().resolve()
    train = _manifest(root)
    if train.get("split") == "val":
        return None
    declared = train.get("val_output")
    fraction = train.get("val_fraction")
    if declared is None:
        if fraction or train.get("split_id"):
            raise ValueError(f"Ψ₀ split at {root} has no val_output. Reconvert the dataset.")
        return None

    # The recorded output paths identify the pair. Never open a path from the manifest.
    sibling = root.with_name(f"{root.name}_val")
    val = _manifest(sibling)
    if not val:
        raise ValueError(f"Missing Ψ₀ validation manifest in {sibling}. Restore or reconvert both splits.")
    if (train.get("split") != "train" or val.get("split") != "val"
            or not train.get("input") or train["input"] != val.get("input")
            or not train.get("output") or declared != f"{train['output']}_val"
            or declared != val.get("val_output") or declared != val.get("output")):
        raise ValueError(f"Ψ₀ validation split {sibling} does not match {root}. Reconvert both splits.")

    # Older pairs have no split ID. Their source episodes must still be disjoint.
    split_id = train.get("split_id")
    if split_id != val.get("split_id") or fraction != val.get("val_fraction"):
        raise ValueError(f"Ψ₀ splits {root} and {sibling} came from different conversions. Reconvert both splits.")
    if split_id is None and fraction is None:
        train_ids = {e.get("source_episode_index") for e in train.get("episodes", ())}
        if any(e.get("source_episode_index") in train_ids for e in val.get("episodes", ())):
            raise ValueError(f"Overlapping Ψ₀ splits at {root} and {sibling}. Reconvert both splits.")
    elif not split_id or not isinstance(fraction, (float, int)) or not 0 < fraction < 1:
        raise ValueError(f"Invalid Ψ₀ split ID or val_fraction at {root}. Reconvert both splits.")
    return sibling
