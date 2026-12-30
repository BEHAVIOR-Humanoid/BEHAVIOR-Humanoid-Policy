"""Merge LeRobot v3.0 tasks in input order, remapping full instructions.

The output contains only standard LeRobot files. Compute numeric quantiles across all
rows. Hardlink each input video when possible or pass --copy for independent files.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from .lerobot_stats import write_exact_stats
from .lerobot_v3 import MANIFEST, LeRobotV3Source, fingerprint, manifest_value
from .schema import cache_root
#: Manifest settings every input must share; a merged row means one thing.
SHARED_FIELDS = ("fps", "frame_skip", "img_size", "include_right", "wrist", "ego_from_replay",
                 "action_shift", "crf", "camera_layout", "no_neck", "embodiment")


class MergeError(ValueError):
    pass


def _shared(manifest: dict[str, Any], name: str) -> Any:
    # Treat exports from before CRF was recorded as LeRobot's default for merging.
    if name == "crf" and manifest.get(name) is None:
        return 30
    return manifest_value(manifest, name)


def check_inputs(sources: list[LeRobotV3Source]) -> None:
    if len(sources) < 2:
        raise MergeError("merging needs at least two input datasets")
    roots = [source.root for source in sources]
    if len(set(roots)) != len(roots):
        raise MergeError("an input dataset is listed twice")
    first = sources[0]
    for source in sources:
        if source.features != first.features or source.fps != first.fps:
            raise MergeError(f"{source.root}: features or fps differ from {first.root}")
        try:
            _ = source.entries
        except ValueError as error:
            raise MergeError(str(error)) from error
    if not all(s.manifest for s in sources):
        return
    # Private datasets can additionally check settings and raw recording identities.
    shared = {name: _shared(first.manifest, name) for name in SHARED_FIELDS}
    seen_episodes: dict[str, Path] = {}
    for source in sources:
        for name in SHARED_FIELDS:
            value = _shared(source.manifest, name)
            if value != shared[name]:
                raise MergeError(f"{source.root}: {name}={value!r}, but {first.root} has {shared[name]!r}")
        for entry in source.manifest.get("episodes") or []:
            episode_id = entry.get("episode_id") or entry.get("path")
            if not isinstance(episode_id, str) or not episode_id:
                raise MergeError(f"{source.root}: need episode_id or path to detect duplicate episodes")
            if episode_id in seen_episodes:
                raise MergeError(f"episode {episode_id} is in both {seen_episodes[episode_id]} and {source.root}")
            seen_episodes[episode_id] = source.root


def _receipt(output: Path) -> Path:
    key = hashlib.sha256(str(output.resolve()).encode()).hexdigest()
    return cache_root() / "merges" / f"{key}.json"


def merge_mismatch(inputs: list[Path], output: Path) -> str | None:
    """Validate --if-stale receipts outside the dataset or a private legacy merge."""
    if not (output / MANIFEST).is_file():
        record = json.loads(_receipt(output).read_text())
        if record["output"] != fingerprint(output):
            raise MergeError(f"{output} changed since merging. Choose a new destination.")
        if record["roots"] != [str(p.resolve()) for p in inputs]:
            return "merged from different inputs"
        if record["inputs"] != [fingerprint(p) for p in inputs]:
            return "an input changed or was converted again"
        return None
    manifest = json.loads((Path(output) / MANIFEST).read_text(encoding="utf-8"))
    recorded = manifest.get("merged_from") or []
    roots = [Path(path).expanduser().resolve() for path in inputs]
    if [Path(str(item.get("root"))).resolve() for item in recorded] != roots:
        return (f"it was merged from {[str(item.get('root')) for item in recorded]}, "
                f"not {[str(root) for root in roots]}")
    for item, root in zip(recorded, roots):
        digest = hashlib.sha256((root / MANIFEST).read_bytes()).hexdigest()
        if digest != item.get("manifest_sha256"):
            return f"{root} was converted again after the merge"
    return None


def check_merged(sources: list[LeRobotV3Source], merged: LeRobotV3Source) -> None:
    """Merged episode i must be input episode i, in input order: same length, same tasks."""
    expected = [(int(r["length"]), [str(t) for t in r["tasks"]])
                for source in sources for _i, r in source.episodes.iterrows()]
    found = [(int(r["length"]), [str(t) for t in r["tasks"]]) for _i, r in merged.episodes.iterrows()]
    if found != expected:
        first = next(i for i, (a, b) in enumerate(zip(found, expected)) if a != b) \
            if len(found) == len(expected) else min(len(found), len(expected))
        raise MergeError(f"merged episode {first} does not match its input episode "
                         f"({len(found)} merged, {len(expected)} expected)")


#: aggregate_datasets appends a source mp4 to the current output file while both fit under
#: this size and otherwise starts a new one; below any real file's size, every source file
#: starts its own output file, which is what lets it be a hardlink.
_ONE_FILE_PER_SOURCE_MB = 1e-6


class _VideoLinker:
    """Stands in for ``shutil`` inside ``lerobot.datasets.aggregate``, whose only use of it
    is ``shutil.copy`` of a whole source mp4: hardlink instead, copying only when the
    filesystem refuses. Counts both, for the manifest."""

    def __init__(self) -> None:
        self.linked = 0
        self.copied = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(shutil, name)

    def copy(self, src: str, dst: str) -> str:
        try:
            os.link(src, dst)
            self.linked += 1
        except OSError:
            shutil.copy(src, dst)
            self.copied += 1
        return dst


@contextlib.contextmanager
def _linking_videos(enabled: bool):
    from lerobot.datasets import aggregate

    linker = _VideoLinker()
    if not enabled:
        yield linker
        return
    original = aggregate.shutil
    aggregate.shutil = linker
    try:
        yield linker
    finally:
        aggregate.shutil = original


def share_with_group(root: Path) -> None:
    """g+rX and nothing for others, under the parent directory's group.
    """
    gid = root.parent.stat().st_gid
    for directory, _dirs, names in os.walk(root):
        for path in [Path(directory)] + [Path(directory) / name for name in names]:
            if path.is_file() and path.stat().st_nlink > 1:
                continue  # chmod/chown would also change an input video
            mode = path.stat().st_mode
            wanted = (mode | (0o050 if path.is_dir() else 0o040)) & ~0o007
            if wanted != mode:
                path.chmod(wanted)
            if path.stat().st_gid != gid:
                try:
                    os.chown(path, -1, gid)
                except PermissionError:
                    print(f"[merge_lerobot] warning: cannot set group of {path}", flush=True)


def merge(inputs: list[Path], output: Path, *, overwrite: bool = False,
          link_videos: bool = True) -> dict[str, Any]:
    from lerobot.datasets.aggregate import aggregate_datasets

    output = Path(output).expanduser().resolve()
    sources = [LeRobotV3Source(Path(path)) for path in inputs]
    check_inputs(sources)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite to replace it")
    if any(output.is_relative_to(s.root) or s.root.is_relative_to(output) for s in sources):
        raise MergeError(f"{output} overlaps an input dataset")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.staging-{uuid.uuid4().hex[:8]}")
    backup = output.with_name(f".{output.name}.backup-{uuid.uuid4().hex[:8]}")
    try:
        with _linking_videos(link_videos) as linker:
            aggregate_datasets(
                repo_ids=[f"local/{source.root.name}" for source in sources],
                aggr_repo_id=f"local/{output.name}",
                roots=[source.root for source in sources],
                aggr_root=staging,
                **({"video_files_size_in_mb": _ONE_FILE_PER_SOURCE_MB} if link_videos else {}),
            )
        write_exact_stats(staging)
        video_files = ({"mode": "hardlink", "linked": linker.linked, "copied": linker.copied}
                       if link_videos else {"mode": "copy"})
        if linker.copied:
            print(f"[merge_lerobot] warning: {linker.copied} video file(s) could not be hardlinked "
                  "(another filesystem?) and were copied", flush=True)
        merged = LeRobotV3Source(staging)
        check_merged(sources, merged)
        _ = merged.language
        if output.exists():
            output.rename(backup)
        staging.rename(output)
        shutil.rmtree(backup, ignore_errors=True)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if backup.exists() and not output.exists():
            backup.rename(output)
    share_with_group(output)
    return dict(total_episodes=len(merged), total_frames=merged.info["total_frames"], video_files=video_files)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", dest="inputs", action="append", required=True, type=Path,
                        help="A finished LeRobot v3.0 dataset; repeat once per dataset, in order")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true", help="Replace the output if it exists.")
    parser.add_argument("--copy", action="store_true",
                        help="Copy the input videos (concatenated up to LeRobot's file size) "
                             "instead of hardlinking each input file.")
    parser.add_argument("--if-stale", action="store_true",
                        help="Leave a finished merge of exactly these inputs, unchanged since; "
                             "merge again (replacing it) if an input was converted again.")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    inputs = [p.expanduser().resolve() for p in args.inputs]
    receipt = _receipt(output)
    replace = args.overwrite
    if args.if_stale and any(receipt.is_relative_to(p) for p in [output, *inputs]):
        raise MergeError("Set BHP_DATASET_CACHE outside merge inputs and output")
    if args.if_stale and output.exists() and receipt.is_file():
        if merge_mismatch(inputs, output) is None and json.loads(receipt.read_text())["copy"] == args.copy:
            print(f"[merge_lerobot] {output} is already merged from these inputs; nothing to do")
            return
        replace = True
    summary = merge(inputs, output, overwrite=replace, link_videos=not args.copy)
    if args.if_stale:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        record = dict(roots=list(map(str, inputs)), inputs=[fingerprint(p) for p in inputs],
                      output=fingerprint(output), copy=args.copy)
        temp = receipt.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temp.write_text(json.dumps(record))
        temp.replace(receipt)
    print(f"[merge_lerobot] {summary['total_episodes']} episodes, {summary['total_frames']} frames -> {output}")


if __name__ == "__main__":
    main()
