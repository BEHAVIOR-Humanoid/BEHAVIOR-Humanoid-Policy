"""Convert a LeRobot v3.0 dataset into the LeRobot layout Psi-0 (Ψ₀) reads.

Ψ₀ (USC PSI Lab) is not a LeRobot *policy*, so it cannot be driven by ``lerobot-train``.
But it does consume a ``LeRobotDataset`` -- through a pinned fork, and in the **v2.0**
layout (one parquet per episode, one global ``meta/stats.json``), not the v3.0 chunk-file
layout.

What differs from the v3.0 source, and why:

1. **Split action columns.** ``SonicRepackTransform`` concatenates
   ``["action.body_token", "action[:14]", "action.neck"]`` -> 80 and reads state from
   ``observation.state`` -> 48. That is exactly this repo's action layout
   (``sonic_token(64) + hand_left(7) + hand_right(7) + neck(2)``), so the 80-D ``action``
   is written pre-split. ``action[:14]`` slices the ``action`` column, which here *is* the
   14 hand dims.

2. **``codebase_version`` is "v2.0", deliberately.** The fork's ``load_metadata`` only
   validates the stats dict on the v2.1 branch (``_assert_type_and_shape``, which wants
   ndarrays and a ``count`` of shape ``(1,)``); on the v2.0 branch it calls
   ``backward_compatible_episodes_stats``, which is ``dict.fromkeys(episodes, stats)`` and
   never looks inside. Ψ₀'s own ``lerobot_ext.py`` says the same: "Our datasets are
   deliberately v2.0 (global stats)".

3. **Bare pyarrow, no ``datasets``.** Writing through ``datasets.Dataset.to_parquet``
   stamps a ``huggingface`` schema-metadata blob, and a newer ``datasets`` serializes
   variable-length lists as ``{"_type": "List"}`` -- which ``datasets==3.6.0`` (Ψ₀'s pin)
   rejects with ``Feature type 'List' not found``. Writing bare pyarrow with no such
   metadata means the bug class never arises.

4. **Three views.** Ψ₀ calls the left eye ``observation.images.egocentric``.
   Both wrist views keep their v3.0 names. The right eye stays in the source dataset.

The v3.0 dataset determines the image size.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from ...data.derived_output import destination, staged_outputs
from ...data.schema import WRIST_IMAGE_KEYS, dimensions, sonic_action_ranges
from ...data.lerobot_v3 import (
    LeRobotV3Source,
    SkippedEpisode,
    cut_episode_video,
    derived_manifest,
)
from ...paths import REPO_ROOT
from ...language.stage_language import publish_language
from .train_adapter import IMAGE_KEYS

IMAGE_KEY = IMAGE_KEYS[0]
STATE_KEY = "observation.state"
TOKEN_KEY = "action.body_token"
HAND_KEY = "action"
NECK_KEY = "action.neck"

SOURCE_ACTION_KEY = "action"

TOKEN_DIM = 64
HAND_DIM = 14
NECK_DIM = 2
STATE_DIM = 48
ACTION_DIM = TOKEN_DIM + HAND_DIM + NECK_DIM  # 80

CODEBASE_VERSION = "v2.0"
ROBOT_TYPE = "behavior_humanoid"
DEFAULT_CHUNKS_SIZE = 1000

DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

DEFAULT_OUTPUT_PATH = REPO_ROOT / "psi0_dataset"


@dataclass(frozen=True)
class EpisodeSummary:
    path: str
    episode_index: int
    source_episode_index: int
    split: str
    frames_written: int


@dataclass
class ConversionSummary:
    input: str
    output: str
    val_output: str | None
    fps: int
    image_shape: list[int]
    video_keys: list[str] = field(default_factory=list)
    episodes: list[EpisodeSummary] = field(default_factory=list)
    skipped: list[SkippedEpisode] = field(default_factory=list)

    @property
    def total_frames(self) -> int:
        return sum(ep.frames_written for ep in self.episodes)


def split_action(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """80-D ``action`` -> Ψ₀'s token(64), hands(14), neck(2), in its concatenation order."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] not in (78, 80):
        raise ValueError(f"Expected (rows, 78 or 80) actions, got {actions.shape}")
    return (actions[:, :TOKEN_DIM], actions[:, TOKEN_DIM:TOKEN_DIM + HAND_DIM],
            actions[:, TOKEN_DIM + HAND_DIM:])


class StatsAccumulator:
    """Per-column statistics over the whole split.

    Ψ₀ reads ``min``/``max`` (``action_norm_type=bounds``) or ``q01``/``q99``
    (``bounds_q99``) out of ``meta/stats_psi0.json``; LeRobot's own v2.0 metadata wants
    ``meta/stats.json``. Both files get the same content. Only state and action are held,
    which is ~290 MB for a 500k-frame task -- images are never accumulated.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, list[np.ndarray]] = {}

    def add(self, key: str, values: np.ndarray) -> None:
        self._chunks.setdefault(key, []).append(np.asarray(values, dtype=np.float32))

    def finish(self) -> dict[str, dict[str, list[float]]]:
        stats: dict[str, dict[str, list[float]]] = {}
        for key, chunks in self._chunks.items():
            stacked = np.concatenate(chunks, axis=0)
            stats[key] = {
                "mean": stacked.mean(axis=0).tolist(),
                "std": stacked.std(axis=0).tolist(),
                "min": stacked.min(axis=0).tolist(),
                "max": stacked.max(axis=0).tolist(),
                "q01": np.quantile(stacked, 0.01, axis=0).tolist(),
                "q99": np.quantile(stacked, 0.99, axis=0).tolist(),
                "count": [int(stacked.shape[0])],
            }
        return stats


class V2Writer:
    """What this writer and GR00T's share: per-episode parquet rows, the task table, the stats.

    ``write_rows`` takes the float32 vector columns in order, then appends the bookkeeping
    columns both layouts carry, and ``next.done`` when asked.
    """

    def __init__(self, root: Path, *, fps: int, chunks_size: int) -> None:
        self.root = Path(root)
        self.fps = int(fps)
        self.chunks_size = int(chunks_size)
        self.episodes: list[dict[str, Any]] = []
        self.tasks: dict[str, int] = {}
        self.stats = StatsAccumulator()
        self.cursor = 0  # global row index, LeRobot's `index` column

    @property
    def next_episode_index(self) -> int:
        return len(self.episodes)

    def task_index(self, task: str) -> int:
        if task not in self.tasks:
            self.tasks[task] = len(self.tasks)
        return self.tasks[task]

    def parquet_path(self, episode_index: int) -> Path:
        chunk = episode_index // self.chunks_size
        return self.root / DATA_PATH.format(episode_chunk=chunk, episode_index=episode_index)

    def video_path(self, episode_index: int, video_key: str) -> Path:
        chunk = episode_index // self.chunks_size
        return self.root / VIDEO_PATH.format(
            episode_chunk=chunk, video_key=video_key, episode_index=episode_index
        )

    def write_rows(
        self,
        vectors: dict[str, np.ndarray],
        *,
        episode_index: int,
        task: str,
        parquet_path: Path,
        done: bool = False,
    ) -> np.ndarray:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = int(next(iter(vectors.values())).shape[0])
        task_indices = np.full(rows, self.task_index(task), dtype=np.int64)
        episode_tasks = [task]
        frame_index = np.arange(rows, dtype=np.int64)
        extra = {}
        if done:
            flags = np.zeros(rows, dtype=bool)
            flags[-1] = True
            extra["next.done"] = (pa.bool_(), flags)
        timestamp = (frame_index / self.fps).astype(np.float32)
        columns = {
            **{key: (pa.list_(pa.float32()), list(values)) for key, values in vectors.items()},
            "timestamp": (pa.float32(), timestamp),
            "frame_index": (pa.int64(), frame_index),
            "episode_index": (pa.int64(), np.full(rows, episode_index, dtype=np.int64)),
            "index": (pa.int64(), np.arange(self.cursor, self.cursor + rows, dtype=np.int64)),
            "task_index": (pa.int64(), task_indices),
            **extra,
        }
        table = pa.Table.from_pydict(
            {name: values for name, (_, values) in columns.items()},
            schema=pa.schema([(name, kind) for name, (kind, _) in columns.items()]),
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, parquet_path, compression="zstd")

        for key, values in vectors.items():
            self.stats.add(key, values)
        self.cursor += rows
        # `tasks` holds the task STRING: that is the v2.0 convention LeRobot's own
        # writers follow. Psi0's raw_sonic converter stores the integer index instead,
        # which is inert only because the fork reads `length` and nothing else here.
        self.episodes.append({"episode_index": episode_index, "tasks": episode_tasks, "length": rows})
        return timestamp

    def write_meta(self, codebase_version: str) -> Path:
        """meta/info.json, tasks.jsonl and episodes.jsonl; returns meta/ for the caller's own files."""
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        total_frames = sum(int(ep["length"]) for ep in self.episodes)
        info = {
            "codebase_version": codebase_version,
            "robot_type": ROBOT_TYPE,
            "total_episodes": len(self.episodes),
            "total_frames": total_frames,
            "total_tasks": len(self.tasks),
            "total_videos": len(self.episodes) * len(self.video_keys),
            "total_chunks": math.ceil(len(self.episodes) / self.chunks_size) if self.episodes else 0,
            "chunks_size": self.chunks_size,
            "fps": self.fps,
            "splits": {"train": f"0:{len(self.episodes)}"},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": self.features(),
        }
        (meta / "info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")

        with (meta / "tasks.jsonl").open("w", encoding="utf-8") as handle:
            for task, task_index in sorted(self.tasks.items(), key=lambda item: item[1]):
                handle.write(json.dumps({"task_index": task_index, "task": task}) + "\n")

        with (meta / "episodes.jsonl").open("w", encoding="utf-8") as handle:
            for episode in sorted(self.episodes, key=lambda ep: ep["episode_index"]):
                handle.write(json.dumps(episode) + "\n")
        return meta


class SplitWriter(V2Writer):
    """One output dataset: parquet + videos per episode, and the meta/ tree at the end."""

    def __init__(
        self,
        root: Path,
        *,
        fps: int,
        chunks_size: int = DEFAULT_CHUNKS_SIZE,
        video_shapes: dict[str, list[int]],
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__(root, fps=fps, chunks_size=chunks_size)
        self.state_dim, self.action_dim = state_dim, action_dim
        self.video_shapes = video_shapes

    @property
    def video_keys(self) -> list[str]:
        return list(self.video_shapes)

    def write_episode(
        self,
        *,
        episode_index: int,
        task: str,
        state: np.ndarray,
        token: np.ndarray,
        hands: np.ndarray,
        neck: np.ndarray,
        parquet_path: Path,
    ) -> int:
        """One episode (``V2Writer.write_rows``), its action pre-split; no neck column at 78-D."""
        vectors = {STATE_KEY: state, TOKEN_KEY: token, HAND_KEY: hands,
                   **({NECK_KEY: neck} if self.action_dim > 78 else {})}
        return len(self.write_rows(vectors, episode_index=episode_index, task=task, parquet_path=parquet_path,
                                   done=True))

    def features(self) -> dict[str, Any]:
        videos = {
            key: {
                "dtype": "video",
                "shape": list(shape),
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": float(self.fps),
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
            for key, shape in self.video_shapes.items()
        }
        return {
            **videos,
            STATE_KEY: {"dtype": "float32", "shape": [self.state_dim]},
            TOKEN_KEY: {"dtype": "float32", "shape": [TOKEN_DIM]},
            HAND_KEY: {"dtype": "float32", "shape": [HAND_DIM]},
            **({NECK_KEY: {"dtype": "float32", "shape": [NECK_DIM]}} if self.action_dim > 78 else {}),
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "next.done": {"dtype": "bool", "shape": [1]},
        }

    def finalize(self) -> None:
        meta = self.write_meta(CODEBASE_VERSION)
        payload = json.dumps(self.stats.finish(), indent=2)
        # stats.json is LeRobot's v2.0 metadata; stats_psi0.json is what psi actually
        # reads (LerobotDataConfig resolves the relative --stat-path under the dataset
        # root). Identical content, written twice so neither consumer needs the other.
        (meta / "stats.json").write_text(payload, encoding="utf-8")
        (meta / "stats_psi0.json").write_text(payload, encoding="utf-8")


def convert_session(
    input_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
    strict: bool = False,
    chunks_size: int = DEFAULT_CHUNKS_SIZE,
    val_fraction: float = 0.0,
) -> ConversionSummary:
    """Derive the Ψ₀ v2.0 tree (and an optional ``<name>_val`` sibling) from ``input_path``."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    source = LeRobotV3Source(input_path)
    _ = source.entries
    output_path = destination(output_path)
    val_path = output_path.with_name(f"{output_path.name}_val") if val_fraction > 0 else None

    state_dim, action_dim = dimensions(source.info)
    sonic_action_ranges(action_dim)

    # The split is by episode, taken off the END of the source order, so a re-run with
    # the same inputs reproduces it. val_repo_ids defaulting to the train set is silent in
    # psi (LerobotDataConfig.check_repo_ids), so every eval/* metric would otherwise be
    # measured on training data.
    n_val = int(len(source) * val_fraction) if val_path is not None else 0
    val_start = len(source) - n_val
    if val_path is not None and n_val == 0:
        raise ValueError(
            f"--val_fraction {val_fraction} rounds to zero episodes out of {len(source)}"
        )
    outputs = {"train": output_path}
    if val_path is not None:
        outputs["val"] = val_path

    cameras = dict(zip(WRIST_IMAGE_KEYS, IMAGE_KEYS))
    shapes = {target: list(source.features[key]["shape"]) for key, target in cameras.items()}
    with staged_outputs(source.root, outputs, version=CODEBASE_VERSION, overwrite=overwrite) as staged:
        writers = {
            split: SplitWriter(root, fps=source.fps, chunks_size=chunks_size,
                               video_shapes=shapes, state_dim=state_dim, action_dim=action_dim)
            for split, root in staged.items()
        }
        # Source order first, in every split: task_index values then match the v3.0 dataset's,
        # and train and val share one vocabulary.
        for writer in writers.values():
            for text in source.tasks:
                writer.task_index(text)
        summary = ConversionSummary(
            input=str(source.root), output=str(output_path),
            val_output=str(val_path) if val_path else None, fps=source.fps,
            image_shape=shapes[IMAGE_KEY], video_keys=list(shapes),
        )
        entries: dict[str, list[dict[str, Any]]] = {split: [] for split in writers}
        print(f"[convert_psi0] {source.root}: {len(source)} episodes at {source.fps} Hz, "
              f"cameras {list(shapes)}")

        for position, episode in enumerate(source, start=1):
            split = "val" if (val_path is not None and position - 1 >= val_start) else "train"
            writer = writers[split]
            episode_index = writer.next_episode_index
            written: list[Path] = []
            try:
                for key, view in cameras.items():
                    path, start, end = episode.videos[key]
                    target = writer.video_path(episode_index, view)
                    written.append(target)
                    cut_episode_video(path, target, start, end, frames=episode.length)
                token, hands, neck = split_action(source.column(episode.data, SOURCE_ACTION_KEY))
                parquet = writer.parquet_path(episode_index)
                written.append(parquet)
                rows = writer.write_episode(
                    episode_index=episode_index,
                    task=episode.tasks[0],
                    state=source.column(episode.data, STATE_KEY),
                    token=token, hands=hands, neck=neck, parquet_path=parquet,
                )
                summary.episodes.append(EpisodeSummary(
                    path=str(episode.source.get("path", "")), episode_index=episode_index,
                    source_episode_index=episode.episode_index, split=split, frames_written=rows,
                ))
                entries[split].append({**episode.source, "episode_index": episode_index,
                                       "source_episode_index": episode.episode_index,
                                       "split": split, "frames_written": rows})
            except Exception as error:
                if strict:
                    raise
                for path in written:
                    path.unlink(missing_ok=True)
                reason = f"{type(error).__name__}: {error}"
                summary.skipped.append(SkippedEpisode(
                    path=str(episode.source.get("path", episode.episode_index)), reason=reason))
                print(f"[convert_psi0] SKIP episode {position}/{len(source)} "
                      f"(source episode {episode.episode_index}): {reason}")

        if not summary.episodes:
            raise ValueError(f"No usable episodes; all {len(summary.skipped)} were skipped")
        for writer in writers.values():
            writer.finalize()

        summary_dict = asdict(summary)
        split_id = str(uuid4()) if val_path is not None else None
        for split, writer in writers.items():
            manifest = derived_manifest(source, outputs[split])
            manifest.update(
                val_output=summary.val_output, val_fraction=val_fraction, split_id=split_id,
                split=split, video_keys=summary.video_keys,
                image_shape=summary.image_shape, episodes=entries[split],
                skipped=summary_dict["skipped"],
                total_frames=sum(e["frames_written"] for e in entries[split]),
            )
            publish_language(source, manifest)
            (writer.root / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def converter_parser(description: str, default_output: Path) -> argparse.ArgumentParser:
    """The flags this converter and GR00T's share; each then adds its own, and --overwrite last."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--lerobot_dir", "--input", dest="lerobot_dir", required=True, type=Path,
        help="A local LeRobot v3.0 dataset",
    )
    parser.add_argument(
        "--save_dir", "--output", dest="save_dir", default=default_output, type=Path,
        help=f"Directory to save the dataset (default: {default_output})",
    )
    parser.add_argument(
        "--chunks_size", type=int, default=DEFAULT_CHUNKS_SIZE,
        help=f"Episodes per chunk directory (default: {DEFAULT_CHUNKS_SIZE})",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = converter_parser(
        "Convert a LeRobot v3.0 dataset to the LeRobot v2.0 layout Psi-0 reads", DEFAULT_OUTPUT_PATH
    )
    parser.add_argument(
        "--val_fraction", type=float, default=0.0,
        help=(
            "Split this fraction of episodes off the end into a sibling <save_dir>_val "
            "dataset. Without one, psi evaluates on the training set if eval is enabled "
            "(the recipe leaves it off by default) (default: 0.0, no split)."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing derived dataset after successful conversion.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = convert_session(
        args.lerobot_dir, args.save_dir, overwrite=args.overwrite,
        chunks_size=args.chunks_size, val_fraction=args.val_fraction,
    )
    by_split: dict[str, int] = {}
    for episode in summary.episodes:
        by_split[episode.split] = by_split.get(episode.split, 0) + 1
    print(f"Wrote {summary.total_frames} frames across {len(summary.episodes)} episodes {by_split}")
    if summary.skipped:
        print(f"Skipped {len(summary.skipped)} unusable episodes:")
        for entry in summary.skipped:
            print(f"  {entry.path}: {entry.reason}")
    print(f"Dataset: {summary.output}")
    if summary.val_output:
        print(f"Val dataset: {summary.val_output}")


if __name__ == "__main__":
    main()
