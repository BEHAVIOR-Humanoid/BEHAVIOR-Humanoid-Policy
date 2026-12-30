"""Combine checkpoint and dataset statistics for a GR00T fine-tune (``GR00T_STATS_MERGE_WITH_BASE=1``).

GR00T normally replaces the checkpoint's normalization statistics with the dataset's.
The launcher can instead merge the checkpoint's ``statistics.json`` and the dataset's
``meta/stats.json`` with GR00T's ``merge_statistics``. The run reads the result through
``stats_merged_dataset/``, an overlay in its output directory. The source dataset stays intact.

At launch the merge writes ``gr00t_stats_merge.json`` in the output directory and
``gr00t_init.json`` in its parent. A local base checkpoint is recorded in the latter
even when merging is off.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ENV = "GR00T_STATS_MERGE_WITH_BASE"
OVERLAY = "stats_merged_dataset"
RECORD = "gr00t_stats_merge.json"
INIT_SNAPSHOT = "gr00t_init.json"
EMBODIMENT = "new_embodiment"
#: GR00T's modality -> the LeRobot feature its groups slice (lerobot_episode_loader.py).
FEATURES = {"state": "observation.state", "action": "action"}
STATS = ("mean", "std", "min", "max", "q01", "q99")
UPSTREAM_FILE = Path("gr00t") / "data" / "dataset" / "sharded_mixture_dataset.py"

_ON = {"1", "on", "true", "yes"}
_OFF = {"", "0", "off", "false", "no"}

Merger = Callable[[list, list], dict]


class StatsMergeError(ValueError):
    pass


def requested(environ: Mapping[str, str]) -> bool:
    raw = str(environ.get(ENV) or "").strip().lower()
    if raw in _ON:
        return True
    if raw in _OFF:
        return False
    raise StatsMergeError(f"{ENV}={raw!r}: use 1 (merge the base checkpoint's statistics) or 0")


def _arg_value(args: Sequence[str], flag: str) -> str | None:
    found = None
    for index, token in enumerate(args):
        if token == flag and index + 1 < len(args):
            found = args[index + 1]
        elif token.startswith(f"{flag}="):
            found = token.split("=", 1)[1]
    return found


def _replace_arg(args: Sequence[str], flag: str, value: str) -> list[str]:
    out, hits = [], 0
    skip = False
    for index, token in enumerate(args):
        if skip:
            skip = False
            continue
        if token == flag and index + 1 < len(args):
            out += [flag, value]
            skip, hits = True, hits + 1
        elif token.startswith(f"{flag}="):
            out.append(f"{flag}={value}")
            hits += 1
        else:
            out.append(token)
    if not hits:
        raise StatsMergeError(f"the command has no {flag}")
    return out


def base_checkpoint(command: Sequence[str]) -> Path:
    raw = _arg_value(command, "--base-model-path")
    path = Path(raw).expanduser() if raw else None
    if path is None or not (path / "statistics.json").is_file():
        raise StatsMergeError(f"{ENV}=1 merges a fine-tune's statistics with its base checkpoint's: pass a "
                              f"local --base-model-path checkpoint with statistics.json (got {raw!r})")
    return path.resolve()


def _read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gr00t_merge() -> tuple[Merger, dict[str, str]]:
    """GR00T's own ``merge_statistics``, taken from the checkout's source and run here (the
    function needs only numpy; importing the ``gr00t`` package would load torch)."""
    import numpy as np

    from .train_adapter import gr00t_root

    path = gr00t_root() / UPSTREAM_FILE
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "merge_statistics"]
    if len(nodes) != 1:
        raise StatsMergeError(f"{path} has no top-level merge_statistics")
    namespace: dict[str, Any] = {"np": np}
    exec(compile(ast.Module(body=[nodes[0]], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["merge_statistics"], {"source": str(path), "sha256": hashlib.sha256(source.encode()).hexdigest()}


def base_feature_stats(statistics: Mapping[str, Any], modality_meta: Mapping[str, Any]) -> dict[str, dict]:
    """The base checkpoint's ``new_embodiment`` groups as feature-level statistics, laid out
    by the fine-tune dataset's ``meta/modality.json`` (the same slices GR00T reads back)."""
    try:
        embodiment = statistics[EMBODIMENT]
    except KeyError:
        raise StatsMergeError(f"the base checkpoint's statistics.json has no {EMBODIMENT}") from None
    features: dict[str, dict] = {}
    for modality, feature in FEATURES.items():
        groups = modality_meta.get(modality) or {}
        base_groups = embodiment.get(modality) or {}
        if set(groups) != set(base_groups):
            raise StatsMergeError(f"{modality} groups differ: dataset {sorted(groups)}, base checkpoint "
                                  f"{sorted(base_groups)}")
        width = max(int(entry["end"]) for entry in groups.values())
        values = {stat: [None] * width for stat in STATS}
        for name, entry in groups.items():
            if entry.get("original_key"):
                raise StatsMergeError(f"{modality}.{name} reads {entry['original_key']}; only "
                                      f"{feature} slices are supported")
            start, end = int(entry["start"]), int(entry["end"])
            for stat in STATS:
                column = list(base_groups[name][stat])
                if len(column) != end - start:
                    raise StatsMergeError(f"{modality}.{name}: base checkpoint has {len(column)} values, "
                                          f"the dataset {end - start}")
                values[stat][start:end] = column
        if any(v is None for stat in STATS for v in values[stat]):
            raise StatsMergeError(f"{modality}: the dataset's groups leave {feature} dimensions uncovered")
        features[feature] = values
    return features


def base_frames(checkpoint: Path) -> int | None:
    """The base run's dataset size, from the run.json of the run the checkpoint belongs to."""
    for directory in (checkpoint, *list(checkpoint.parents)[:4]):
        run = directory / "run.json"
        if run.is_file():
            data = _read(run)
            frames = (data.get("dataset") or {}).get("total_frames") or (data.get("training") or {}).get("dataset_frames")
            if frames:
                return int(frames)
    return None


def merge(checkpoint: Path, dataset: Path, merger: Merger | None = None) -> tuple[dict, dict]:
    """``(stats, record)``: the dataset's ``meta/stats.json`` with ``observation.state`` and
    ``action`` merged with the base checkpoint's, and what was merged."""
    checkpoint, dataset = Path(checkpoint), Path(dataset)
    upstream: dict[str, str] = {}
    if merger is None:
        merger, upstream = gr00t_merge()
    dataset_stats = _read(dataset / "meta" / "stats.json")
    base = base_feature_stats(_read(checkpoint / "statistics.json"), _read(dataset / "meta" / "modality.json"))
    frames = int(_read(dataset / "meta" / "info.json")["total_frames"])
    base_count = base_frames(checkpoint)
    weights = [float(base_count or 1), float(frames if base_count else 1)]
    stats = json.loads(json.dumps(dataset_stats))
    for feature, values in base.items():
        if len(dataset_stats[feature]["q01"]) != len(values["q01"]):
            raise StatsMergeError(f"{feature}: dataset has {len(dataset_stats[feature]['q01'])} dims, base {len(values['q01'])}")
        merged = merger([{feature: values}, {feature: {s: dataset_stats[feature][s] for s in STATS}}], weights)[feature]
        stats[feature] = {**{s: [float(v) for v in merged[s]] for s in STATS},
                          "count": [int((base_count or 0) + frames)]}
    record = {
        "schema": 1, "env": ENV,
        "base_model_path": str(checkpoint),
        "base_statistics_sha256": _sha256(checkpoint / "statistics.json"),
        "base_embodiment": EMBODIMENT,
        "base_frames": base_count,
        "dataset": str(dataset),
        "dataset_stats_sha256": _sha256(dataset / "meta" / "stats.json"),
        "dataset_frames": frames,
        "weights": weights if base_count else "1:1 (no base run.json frame count)",
        "merge": {"function": "gr00t merge_statistics", **upstream,
                  "rule": "min of q01/min, max of q99/max, weighted mean/std"},
        "features": sorted(base),
    }
    return stats, record


def write_overlay(dataset: Path, stats: Mapping[str, Any], target: Path) -> Path:
    """*target* as a copy of *dataset* made of symbolic links, with a real ``meta/`` whose
    ``stats.json`` is *stats*. A requeued job rebuilds it."""
    dataset, target = Path(dataset).resolve(), Path(target)
    if target.exists():
        import shutil

        shutil.rmtree(target)
    (target / "meta").mkdir(parents=True)
    for entry in dataset.iterdir():
        if entry.name != "meta":
            (target / entry.name).symlink_to(entry)
    for entry in (dataset / "meta").iterdir():
        if entry.name != "stats.json":
            (target / "meta" / entry.name).symlink_to(entry)
    (target / "meta" / "stats.json").write_text(json.dumps(stats, indent=4) + "\n", encoding="utf-8")
    return target


def prepare(command: Sequence[str], output_dir: Path, merger: Merger | None = None) -> list[str]:
    """Merge, write the overlay and the records, and return *command* reading the overlay."""
    output_dir = Path(output_dir)
    checkpoint = base_checkpoint(command)
    raw = _arg_value(command, "--dataset-path")
    if not raw:
        raise StatsMergeError("the command has no --dataset-path")
    dataset = Path(raw).resolve()
    stats, record = merge(checkpoint, dataset, merger)
    overlay = write_overlay(dataset, stats, output_dir / OVERLAY)
    record["overlay"] = str(overlay)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    init = {"schema": 1, "policy": "gr00t", "base_model_path": str(checkpoint),
            "stats_merged_with_base": True, "stats_merge": record}
    (output_dir.parent / INIT_SNAPSHOT).write_text(json.dumps(init, indent=2) + "\n", encoding="utf-8")
    return _replace_arg(command, "--dataset-path", str(overlay))


def write_init(command: Sequence[str], output_dir: Path) -> None:
    """Without the merge: the init checkpoint alone, when the run starts from a local one."""
    raw = _arg_value(command, "--base-model-path")
    if raw and Path(raw).expanduser().is_dir():
        init = {"schema": 1, "policy": "gr00t", "base_model_path": str(Path(raw).expanduser().resolve()),
                "stats_merged_with_base": False}
        Path(output_dir).parent.mkdir(parents=True, exist_ok=True)
        (Path(output_dir).parent / INIT_SNAPSHOT).write_text(json.dumps(init, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    """Show what a run would train with, CPU only: ``--base`` checkpoint, ``--dataset``, and
    the dimensions to print (``feature:index``); ``--write`` also writes the overlay there."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dims", nargs="*", default=[])
    parser.add_argument("--write", type=Path)
    args = parser.parse_args(argv)
    checkpoint = Path(args.base).resolve()
    stats, record = merge(checkpoint, args.dataset)
    dataset_stats = _read(Path(args.dataset) / "meta" / "stats.json")
    base = base_feature_stats(_read(checkpoint / "statistics.json"), _read(Path(args.dataset) / "meta" / "modality.json"))
    info = _read(Path(args.dataset) / "meta" / "info.json")
    print(json.dumps({k: v for k, v in record.items() if k != "features"}, indent=2))
    print(f"{'dimension':<34}{'stat':<6}{'base':>12}{'dataset':>12}{'merged':>12}")
    for spec in args.dims:
        feature, index = spec.rsplit(":", 1)
        index = int(index)
        names = (info["features"][feature].get("names") or [])
        label = f"{feature}[{index}] {names[index] if index < len(names) else ''}"
        for stat in ("q01", "q99", "min", "max"):
            print(f"{label:<34}{stat:<6}{base[feature][stat][index]:>12.4f}{dataset_stats[feature][stat][index]:>12.4f}"
                  f"{stats[feature][stat][index]:>12.4f}")
    if args.write:
        write_overlay(args.dataset, stats, args.write)
        print(f"overlay: {args.write}")


if __name__ == "__main__":
    main()
