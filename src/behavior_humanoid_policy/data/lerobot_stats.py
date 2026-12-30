"""Exact ``meta/stats.json`` for a LeRobot v3.0 dataset.

LeRobot computes each episode's stats when it saves the episode, and ``aggregate_stats``
combines them. min, max, mean and std combine exactly, but q01..q99 come out as
frame-weighted averages of per-episode quantiles, which is not the dataset's quantile:
measured on our datasets, 6-15% of frames per dimension fall outside the averaged
[q01, q99] instead of 2%, and some hand dimensions collapse to near-zero width. pi0.5
normalizes state and action with those quantiles.

``write_exact_stats`` recomputes numeric features over all rows. Private conversions
can also pin the checksum. Image stats are left
as LeRobot computed them. Rewrite already-converted datasets with::

    python -m behavior_humanoid_policy.data.lerobot_stats <dataset> [<dataset> ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROVENANCE = "stats_provenance.json"
#: The features pi0.5 normalizes with quantiles; their stats must be exact.
REQUIRED_EXACT = ("observation.state", "action")


def _column(table, key: str) -> np.ndarray:
    values = table.column(key).to_numpy(zero_copy_only=False)
    if values.dtype == object:
        values = np.stack(values)
    return values.reshape(len(values), -1).astype(np.float64)


def exact_stats(root: Path, stats: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
    """``stats`` with every numeric feature's entry computed over all rows of ``root``."""
    import pyarrow.parquet as pq

    files = sorted((Path(root) / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise ValueError(f"{root}: no data parquet files")
    for key, spec in features.items():
        if spec.get("dtype") in ("video", "image", "string") or key not in stats:
            continue
        values = np.concatenate([_column(pq.read_table(f, columns=[key]), key) for f in files])
        entry = {
            "min": values.min(axis=0), "max": values.max(axis=0),
            "mean": values.mean(axis=0), "std": values.std(axis=0),
            "count": np.array([len(values)]),
        }
        # Recompute exactly the quantile keys LeRobot wrote (q01, q10, q50, q90, q99).
        quantiles = {name: int(name[1:]) / 100.0 for name in stats[key]
                     if name.startswith("q") and name[1:].isdigit()}
        if key in REQUIRED_EXACT:
            quantiles.update(q01=0.01, q99=0.99)
        if quantiles:
            # One partition pass per feature, including on multi-million-frame scenes.
            results = np.quantile(values, list(quantiles.values()), axis=0, overwrite_input=True)
            entry.update(zip(quantiles, results))
        widen_collapsed_quantiles(entry)
        shape = np.asarray(stats[key]["min"]).shape
        stats[key] = {name: (value.reshape(shape) if name != "count" else value).tolist()
                      for name, value in entry.items()}
    return stats


#: Quantile pairs LeRobot normalizes with (QUANTILES, QUANTILE10).
QUANTILE_PAIRS = (("q01", "q99"), ("q10", "q90"))
#: A pair narrower than this is collapsed.
MIN_WIDTH = 1e-6


def collapsed_dims(entry: dict[str, Any], low: str = "q01", high: str = "q99") -> list[int]:
    """Dims whose [low, high] quantiles have collapsed to a point although the values vary.

    A dim that is nonzero in fewer than 1% of rows (a hand closed in one episode out of 200)
    has q01 == q99. LeRobot then divides by its eps (1e-8), so those rare values normalize to
    ~1e7 and the loss is ~1e11 (pi0.5 scoop_ice_into_shaker, 2026-11-28)."""
    if low not in entry or high not in entry:
        return []
    lo, hi = np.ravel(entry[low]), np.ravel(entry[high])
    mn, mx = np.ravel(entry["min"]), np.ravel(entry["max"])
    return [int(i) for i in np.flatnonzero((hi - lo < MIN_WIDTH) & (mx - mn >= MIN_WIDTH))]


def widen_collapsed_quantiles(entry: dict[str, Any]) -> None:
    """Use min/max for a collapsed quantile pair (in place): every value then normalizes into
    [-1, 1]. A constant dim (min == max) keeps its quantiles; LeRobot's eps maps it to -1."""
    for low, high in QUANTILE_PAIRS:
        dims = collapsed_dims(entry, low, high)
        if dims:
            entry[low] = np.array(entry[low], dtype=np.float64)
            entry[high] = np.array(entry[high], dtype=np.float64)
            entry[low].reshape(-1)[dims] = np.ravel(entry["min"])[dims]
            entry[high].reshape(-1)[dims] = np.ravel(entry["max"])[dims]


def write_exact_stats(root: Path, *, record: bool = False) -> dict[str, Any]:
    """Compute numeric stats over all rows. Only private conversions record a digest."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    stats_path = root / "meta" / "stats.json"
    stats = exact_stats(root, json.loads(stats_path.read_text(encoding="utf-8")), info["features"])
    exact = sorted(key for key, spec in info["features"].items()
                   if spec.get("dtype") not in ("video", "image", "string") and key in stats)
    missing = [key for key in REQUIRED_EXACT if key not in exact]
    if missing:
        raise ValueError(f"{root}: no stats for {missing}")
    provenance = {
        "version": 1,
        "method": "exact over every row (numpy min/max/mean/std/quantile)",
        "exact_features": exact,
        "rows": int(stats[REQUIRED_EXACT[0]]["count"][0]),
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats_sha256": None,
    }
    text = json.dumps(stats, indent=4)
    provenance["stats_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    outputs = {stats_path: text}
    legacy = root / "meta" / PROVENANCE
    if record or legacy.is_file():
        outputs[legacy] = json.dumps(provenance, indent=2) + "\n"
    for path, body in outputs.items():
        temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        temp.write_text(body, encoding="utf-8")
        if path.exists():
            temp.chmod(path.stat().st_mode & 0o7777)
        temp.replace(path)
    return provenance


def stats_problem(root: Path) -> str | None:
    """Validate published numeric stats. Only private datasets can prove their digest."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    path = root / "meta" / PROVENANCE
    raw = (root / "meta/stats.json").read_bytes()
    if path.is_file():
        provenance = json.loads(path.read_text())
        if hashlib.sha256(raw).hexdigest() != provenance.get("stats_sha256"):
            return f"{root}/meta/stats.json changed after its exact stats were computed"
    stats = json.loads(raw)
    for key in REQUIRED_EXACT:
        entry = stats.get(key, {})
        if (not isinstance(entry, dict) or type(info.get("total_frames")) is not int
                or info["total_frames"] < 1 or entry.get("count") != [info["total_frames"]]):
            return f"{key}: count disagrees with total_frames"
        shape = tuple(info["features"][key]["shape"])
        for name in ("min", "q01", "q99", "max", "mean", "std"):
            values = np.asarray(entry.get(name))
            if values.shape != shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                return f"{key}.{name}: expected finite values of shape {shape}"
        lo, q01, q99, hi = (np.asarray(entry[name]) for name in ("min", "q01", "q99", "max"))
        if not ((lo <= q01) & (q01 <= q99) & (q99 <= hi)).all():
            return f"{key}: expected min <= q01 <= q99 <= max"
        dims = collapsed_dims(stats[key])
        if dims:
            return (f"{root}/meta/stats.json: {key} dims {dims} have q01 == q99 although their values "
                    f"vary (written before collapsed quantiles were widened to min/max)")
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", type=Path, help="LeRobot v3.0 dataset roots")
    args = parser.parse_args(argv)
    for root in args.datasets:
        provenance = write_exact_stats(root)
        print(f"[lerobot_stats] {root}: exact stats over {provenance['rows']} rows "
              f"({', '.join(provenance['exact_features'])})", flush=True)


if __name__ == "__main__":
    main()
