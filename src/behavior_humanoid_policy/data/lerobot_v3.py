"""Read a finished BHP LeRobot v3.0 dataset and cut it per episode.

GR00T reads LeRobot v2.1 and Psi-0 reads v2.0: one parquet and one mp4 per episode. Both
are derived from the v3.0 dataset rather than from the raw recordings, so every policy
trains on the same rows, the same action shift and the same encoded pixels, and the video
is encoded once. v3.0 stores many episodes per mp4; each episode was encoded on its own
before being concatenated, so it starts on a keyframe and its packets can be copied out
without re-encoding (NVIDIA's own ``convert_v3_to_v2.py`` also stream-copies). Every cut
is checked to decode to exactly the episode's frame count.
"""
from __future__ import annotations

import hashlib
import json
from functools import cached_property
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .schema import (
    DEFAULT_EMBODIMENT, WRIST_IMAGE_KEYS, language_version_problem, manifest_camera_layout, read_info, require_wrist_views,
)
from ..language.stage_language import read_tasks, standard_language

MANIFEST = "conversion_manifest.json"

#: Manifest fields a derived dataset inherits from its v3.0 source: how the rows were
#: chosen and what they hold.
INHERITED_FIELDS = ("frame_skip", "img_size", "include_right", "wrist", "ego_from_replay",
                    "action_shift", "task_filter", "crf", "camera_layout", "no_neck", "embodiment",
                    "source_cameras")


@dataclass(frozen=True)
class SkippedEpisode:
    path: str
    reason: str


@dataclass(frozen=True)
class SourceEpisode:
    episode_index: int
    length: int
    tasks: list[str]
    source: dict[str, Any]  # episode identity and prompt indices
    data: Any               # pandas.DataFrame of this episode's rows, in frame order
    videos: dict[str, tuple[Path, float, float]]  # key -> (file, from_ts, to_ts)


class LeRobotV3Source:
    def __init__(self, root: Path) -> None:
        import pandas as pd

        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / MANIFEST
        self.manifest = {}
        if manifest_path.is_file():
            try:
                self.manifest = json.loads(manifest_path.read_text())
            except ValueError as error:
                raise ValueError(f"{manifest_path}: invalid JSON") from error
            if not isinstance(self.manifest, dict):
                raise ValueError(f"{manifest_path}: expected a JSON object")
            entries = self.manifest.get("episodes")
            if not isinstance(entries, list) or not all(
                isinstance(entry, dict) and type(entry.get("frames_written")) is int for entry in entries
            ):
                raise ValueError(f"{manifest_path}: expected a list of episodes with integer frames_written")
        self.info = json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))
        if self.info.get("codebase_version") != "v3.0":
            raise ValueError(
                f"{self.root}: codebase_version is {self.info.get('codebase_version')!r}, "
                "expected 'v3.0'"
            )
        self.fps = self.info.get("fps")
        if type(self.fps) is not int or self.fps <= 0:
            raise ValueError(f"{self.root}/meta/info.json: expected positive fps")
        self.features = dict(self.info["features"])
        if "substage_index" in self.features:
            raise ValueError(f"{self.root}: expected a full-task dataset without substage_index")
        require_wrist_views(self.features)
        self.video_keys = [k for k, spec in self.features.items() if spec.get("dtype") == "video"]
        if any("/" in k or k in ("", ".", "..") for k in self.video_keys):
            raise ValueError(f"{self.root}: invalid video key in meta/info.json")
        files = sorted((self.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if not files:
            raise FileNotFoundError(f"{self.root}: no meta/episodes/*/*.parquet")
        self.episodes = (
            pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            .sort_values("episode_index").reset_index(drop=True)
        )
        self.tasks = read_tasks(self.root)
        lengths = self.episodes["length"].to_numpy()
        ends = lengths.cumsum()
        if (self.info["total_episodes"] != len(lengths) or not len(lengths) or min(lengths) < 1
                or self.info["total_frames"] != ends[-1]
                or not np.array_equal(self.episodes["episode_index"], np.arange(len(lengths)))
                or not np.array_equal(self.episodes["dataset_from_index"], ends - lengths)
                or not np.array_equal(self.episodes["dataset_to_index"], ends)):
            raise ValueError(f"{self.root}: episode lengths or offsets disagree with meta/info.json")
        if self.manifest:
            entries = self.manifest["episodes"]
            if len(entries) != len(lengths) or any(e["frames_written"] != n for e, n in zip(entries, lengths)):
                raise ValueError(f"{manifest_path}: episode count or lengths disagree with meta/episodes")

        self.files = {self.root / "meta" / name for name in ("info.json", "stats.json", "tasks.parquet")}
        self.files.update(files)
        for key in ["data", *[f"videos/{k}" for k in self.video_keys]]:
            chunk, file = (f"{key}/{s}_index" for s in ("chunk", "file"))
            for c, f in self.episodes[[chunk, file]].drop_duplicates().itertuples(index=False, name=None):
                suffix = "parquet" if key == "data" else "mp4"
                relative = f"{key}/chunk-{c:03d}/file-{f:03d}.{suffix}"
                template = self.info["data_path" if key == "data" else "video_path"]
                if template.format(video_key=key[7:], chunk_index=c, file_index=f) != relative:
                    raise ValueError(f"{self.root}: unexpected shard path for {key}")
                self.files.add(self.root / relative)
        for path in self.files:
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing v3.0 dataset file: {path}")
        self._data_file: Path | None = None
        self._data = None

    def check_task_indices(self) -> None:
        import pyarrow.parquet as pq

        index = {text: i for i, text in enumerate(self.tasks)}
        if any(len(t) != 1 or t[0] not in index for t in self.episodes["tasks"]):
            raise ValueError(f"{self.root}: expected one task-table instruction per episode")
        full = np.array([index[t[0]] for t in self.episodes["tasks"]])
        if len(index) != len(self.tasks) or len(index) != self.info["total_tasks"]:
            raise ValueError(f"{self.root}: task table is not unique or disagrees with total_tasks")
        counts = np.zeros(len(self), dtype=np.int64)
        for path in sorted(self.files):
            if path.parent.parent != self.root / "data":
                continue
            parquet = pq.ParquetFile(path)
            if "substage_index" in parquet.schema_arrow.names:
                raise ValueError(f"{path}: unexpected substage_index in frame data")
            table = parquet.read(columns=["episode_index", "task_index"])
            episodes, tasks = (col.to_numpy() for col in table.columns)
            if (any(col.dtype.kind not in "iu" for col in (episodes, tasks))
                    or np.any((episodes < 0) | (episodes >= len(self)))
                    or not np.array_equal(tasks, full[episodes])):
                raise ValueError(f"{path}: invalid episode or task indices")
            counts += np.bincount(episodes, minlength=len(self))
        if not np.array_equal(counts, self.episodes["length"]):
            raise ValueError(f"{self.root}: data row counts disagree with meta/episodes")

    @cached_property
    def language(self) -> dict:
        self.check_task_indices()
        return standard_language(self)

    @cached_property
    def entries(self) -> list[dict]:
        by_text = {self.tasks[i]: (name, i) for name, entry in self.language["map"].items()
                   for i in entry["task_indices"]}
        entries = []
        for i, row in self.episodes.iterrows():
            activity, task = by_text[row["tasks"][0]]
            if self.manifest:
                entry = self.manifest["episodes"][i]
                index = entry.get("task_index")
                if type(index) is not int or index != task or entry.get("activity") != activity:
                    raise ValueError(f"{self.root}: episode {i} disagrees with the task table")
            else:
                entry = dict(episode_id=f"{activity}/{i:06d}", activity=activity,
                             task_index=task, frames_written=int(row["length"]))
            entries.append(entry)
        return entries

    def __len__(self) -> int:
        return len(self.episodes)

    def _rows(self, record) -> Any:
        path = self.root / self.info["data_path"].format(
            chunk_index=int(record["data/chunk_index"]), file_index=int(record["data/file_index"])
        )
        if path != self._data_file:
            import pandas as pd

            self._data, self._data_file = pd.read_parquet(path), path
        data = self._data
        rows = data[data["episode_index"] == int(record["episode_index"])].sort_values("frame_index")
        start, stop = int(record["dataset_from_index"]), int(record["dataset_to_index"])
        if len(rows) != stop - start or (len(rows) and int(rows["index"].iloc[0]) != start):
            raise ValueError(f"episode {int(record['episode_index'])}: data rows do not match meta")
        return rows.reset_index(drop=True)

    def __iter__(self) -> Iterator[SourceEpisode]:
        for position, record in self.episodes.iterrows():
            videos = {}
            for key in self.video_keys:
                path = self.root / self.info["video_path"].format(
                    video_key=key,
                    chunk_index=int(record[f"videos/{key}/chunk_index"]),
                    file_index=int(record[f"videos/{key}/file_index"]),
                )
                videos[key] = (path, float(record[f"videos/{key}/from_timestamp"]),
                               float(record[f"videos/{key}/to_timestamp"]))
            yield SourceEpisode(
                episode_index=int(record["episode_index"]),
                length=int(record["length"]),
                tasks=[str(t) for t in record["tasks"]],
                source=dict(self.entries[position]),
                data=self._rows(record),
                videos=videos,
            )

    def column(self, data, key: str) -> np.ndarray:
        return np.stack(data[key].to_numpy()).astype(np.float32)


def cut_episode_video(src: Path, dst: Path, start: float, end: float, *, frames: int) -> None:
    """Stream-copy the packets presented in [start, end) of ``src`` into ``dst``.

    Selected by presentation time, not with ``ffmpeg -ss/-t``: LeRobot's h264 carries
    B-frames, so decode timestamps trail presentation by a frame and a copy-mode ``-t``
    (which cuts on decode time) pulls in the next episode's first frame. The result must
    start on a keyframe and decode to exactly ``frames`` frames, or nothing is written.
    """
    import av

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with av.open(str(src)) as source:
            stream = source.streams.video[0]
            time_base = float(stream.time_base)
            half = (end - start) / frames / 2  # tolerance for float-rounded timestamps
            lo, hi = (start - half) / time_base, (end - half) / time_base
            offset = round(start / time_base)
            source.seek(max(int(lo), 0), stream=stream, backward=True)
            kept = 0
            with av.open(str(dst), "w", format="mp4") as sink:
                out = sink.add_stream_from_template(stream)
                for packet in source.demux(stream):
                    if packet.pts is None:
                        continue  # demuxer flush packet
                    if packet.pts >= hi:
                        if packet.dts is not None and packet.dts >= hi:
                            break  # decode order has passed the episode
                        continue
                    if packet.pts < lo:
                        continue
                    if kept == 0 and not packet.is_keyframe:
                        raise ValueError(f"{src}: episode at {start}s does not start on a keyframe")
                    packet.pts -= offset
                    if packet.dts is not None:
                        packet.dts -= offset
                    packet.stream = out
                    sink.mux(packet)
                    kept += 1
        with av.open(str(dst)) as check:
            decoded = sum(1 for _ in check.decode(video=0))
        if kept != frames or decoded != frames:
            raise ValueError(
                f"cutting {src} [{start}, {end}) kept {kept} packets / decoded {decoded} "
                f"frames, expected {frames}"
            )
    except Exception:
        dst.unlink(missing_ok=True)
        raise


def fingerprint(root: Path) -> str:
    """Local cache identity. Include the ordered file inventory without hashing video bytes."""
    digest = hashlib.sha256(str(root.resolve()).encode())
    patterns = ("meta/*.json", "meta/tasks.parquet", "meta/episodes/chunk-*/*.parquet",
                "data/chunk-*/*.parquet", "videos/*/chunk-*/*.mp4", MANIFEST)
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            stat = path.stat()
            digest.update(repr((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns, stat.st_ino)).encode())
            if path.suffix == ".json":
                digest.update(path.read_bytes())
    return digest.hexdigest()


def derived_manifest(source: LeRobotV3Source, output: Path) -> dict[str, Any]:
    """Only local trainer-specific formats need a conversion record."""
    manifest = dict(input=str(source.root), output=str(output), source_format="lerobot_v3.0",
                    source_fingerprint=fingerprint(source.root), fps=source.fps)
    if source.manifest:
        manifest.update(inherited_fields(source.manifest), source_manifest=str(source.root / MANIFEST),
                        source_input=source.manifest.get("input"), source_skipped=source.manifest.get("skipped") or [])
    else:
        manifest.update(img_size=source.features[WRIST_IMAGE_KEYS[0]]["shape"][0],
                        wrist=True, include_right="observation.images.right" in source.video_keys)
    return manifest


_LEGACY_DEFAULTS = {
    "wrist": False, "ego_from_replay": False, "no_neck": False,
    "action_shift": 0, "embodiment": DEFAULT_EMBODIMENT,
}


def manifest_value(manifest: dict[str, Any], name: str) -> Any:
    """Read a conversion setting, including the defaults used by older exports."""
    if name == "camera_layout":
        return manifest_camera_layout(manifest)
    value = manifest.get(name)
    return _LEGACY_DEFAULTS.get(name) if value is None else value


def inherited_fields(manifest: dict[str, Any]) -> dict[str, Any]:
    """A v3.0 manifest's ``INHERITED_FIELDS``, with the defaults of manifests that predate them."""
    return {name: manifest_value(manifest, name) for name in INHERITED_FIELDS}


def derived_mismatch(
    source_root: Path, derived_root: Path, *, only_recorded: bool = False,
    val_fraction: float | None = None,
) -> str | None:
    """Why a finished derived dataset no longer reflects its v3.0 source, or None.

    The converter scripts may reuse a finished output. Without this check, re-running the
    v3.0 conversion with ``wrist=1`` (or a new shift) left the derived tree silently stale.
    ``only_recorded`` compares only the inherited fields the derived manifest records: XR-1
    manifests written before they were recorded are then checked by source and age alone.
    """
    source_path = Path(source_root) / MANIFEST
    derived_path = Path(derived_root) / MANIFEST
    derived = json.loads(derived_path.read_text(encoding="utf-8"))
    if Path(str(derived.get("input"))).resolve() != Path(source_root).resolve():
        # Includes trees the older converters built straight from the raw recordings.
        return f"it was derived from {derived.get('input')}, not {source_root}"
    if val_fraction is not None:
        from ..policy.psi0.split import validation_root

        if derived.get("split") != "train":
            return "expected a Psi0 training dataset"
        # Unsplit conversions predate val_fraction. A previous split without
        # the exact fraction cannot be reused for an explicit split request.
        recorded = derived.get("val_fraction", None if derived.get("val_output") else 0.0)
        if recorded != val_fraction:
            return f"recorded val_fraction={recorded!r}, requested {val_fraction}"
        try:
            validation_root(derived_root)
        except (ValueError, OSError) as exc:
            return str(exc)
    if derived.get("source_format") == "lerobot_v3.0":
        info = read_info(derived_root)
        videos = [k for k, spec in info["features"].items() if spec["dtype"] == "video"]
        if "observation.images.egocentric" in videos:
            videos[videos.index("observation.images.egocentric")] = WRIST_IMAGE_KEYS[0]
        if set(videos) != set(WRIST_IMAGE_KEYS):
            return "the converted videos must contain just the left eye and both wrists"
        if "cameras" in info and info["cameras"] != ["ego", "wrist_left", "wrist_right"]:
            return "the packed cameras are not in wrist training order"
    if problem := language_version_problem(derived):
        return problem
    if not source_path.is_file():
        if derived.get("source_fingerprint") != fingerprint(Path(source_root)):
            return "v3.0 source changed or was re-converted"
        return None
    source = json.loads(source_path.read_text(encoding="utf-8"))
    for name in INHERITED_FIELDS:
        if only_recorded and name not in derived:
            continue
        expected = manifest_value(source, name)
        actual = manifest_value(derived, name)
        if expected != actual:
            return f"{name}={actual!r} but the v3.0 source now has {name}={expected!r}"
    if source.get("language_version") != derived.get("language_version"):
        return (f"its language_version is {derived.get('language_version')!r}, the v3.0 source's "
                f"{source.get('language_version')!r}")
    if source_path.stat().st_mtime > derived_path.stat().st_mtime:
        return "the v3.0 source was re-converted after this dataset was derived"
    return None


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Check a derived dataset against its v3.0 source.")
    parser.add_argument("command", choices=["check-derived"])
    parser.add_argument("source")
    parser.add_argument("derived")
    parser.add_argument("--only-recorded", action="store_true",
                        help="Compare only the inherited fields the derived manifest records.")
    parser.add_argument("--val-fraction", type=float, help="Check the requested Psi0 validation split.")
    args = parser.parse_args(argv)
    if args.val_fraction is not None and not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    reason = derived_mismatch(Path(args.source), Path(args.derived),
                              only_recorded=args.only_recorded, val_fraction=args.val_fraction)
    if reason:
        print(reason)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
