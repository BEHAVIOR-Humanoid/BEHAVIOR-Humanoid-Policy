"""Convert a LeRobot v3.0 dataset into the LeRobot v2.1 layout GR00T N1.7 reads.

GR00T is not a LeRobot *policy* and does not even depend on the ``lerobot`` package: its
``LeRobotEpisodeLoader`` is a hand-written reader (json + pandas + numpy) that treats the
LeRobot directory layout as a file-format spec. When LeRobot moved to v3.0 nothing
propagated, so N1.7 still reads **v2.1** -- one parquet and one mp4 per episode, plus
``meta/episodes.jsonl``, ``meta/tasks.jsonl`` and ``meta/modality.json``. NVIDIA ships
``scripts/lerobot_conversion/convert_v3_to_v2.py`` in the N1.7 release commit itself, so
downconverting is their expected workflow rather than something worked around here.

  If a later GR00T release teaches that loader v3.0, this converter becomes unnecessary and
  the v3.0 dataset can be used directly. Check ``lerobot_episode_loader.py``
  for a ``tasks.parquet`` or ``codebase_version`` branch before assuming it still applies.

Why a v3.0 post-process rather than a converter from the recordings:

* **No second encode.** Each episode's video is stream-copied out of the v3.0 chunk files
  (``lerobot_v3.cut_episode_video``), so GR00T trains on byte-identical pixels to ACT and
  diffusion, and conversion costs a copy rather than a decode/resize/encode.

What differs from the v3.0 source, and why:

1. **Per-episode files.** v2.1 paths are per episode; GR00T formats one path per episode
   and cannot read v3.0's shared chunk files.

2. **``codebase_version`` is "v2.1".** GR00T checks the directory structure and
   ``meta/modality.json`` directly.

3. **Three views.** The converter copies the left eye and both wrists. The right eye
   stays in the v3.0 dataset.

4. **No val split.** ``FinetuneConfig`` has no validation loop, so Psi-0's ``<task>_val``
   sibling has no analogue and would only waste episodes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ...data.derived_output import destination, staged_outputs
from ...data.schema import (
    ACTION_NAMES, STATE_NAMES, WRIST_IMAGE_KEYS, WRIST_VIEWS, dimensions, feature_width,
    sonic_action_ranges,
)
from ...data.lerobot_v3 import (
    LeRobotV3Source,
    SkippedEpisode,
    cut_episode_video,
    derived_manifest,
)
from ...paths import REPO_ROOT
from ...language.stage_language import publish_language
from ..psi0.convert import DEFAULT_CHUNKS_SIZE, V2Writer, converter_parser
from .train_adapter import (
    ACTION_DIM,
    ACTION_KEY,
    STATE_DIM,
    STATE_KEY,
    VIDEO_KEY,
)

CODEBASE_VERSION = "v2.1"

DEFAULT_OUTPUT_PATH = REPO_ROOT / "gr00t_dataset"


def modality_json(*, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM) -> dict[str, Any]:
    """``meta/modality.json``: how GR00T slices the two flat columns into named groups.

    GR00T resolves the task_index column through meta/tasks.jsonl.
    """
    return {
        "state": {"proprio": {"start": 0, "end": state_dim}},
        "action": {
            name: {"start": start, "end": end}
            for name, (start, end) in sonic_action_ranges(action_dim).items()
        },
        "video": {
            view: {"original_key": key} for view, key in zip(WRIST_VIEWS, WRIST_IMAGE_KEYS)
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


@dataclass(frozen=True)
class EpisodeSummary:
    path: str
    episode_index: int
    source_episode_index: int
    frames_written: int


@dataclass
class ConversionSummary:
    input: str
    output: str
    fps: int
    video_keys: list[str] = field(default_factory=list)
    image_shape: list[int] = field(default_factory=list)
    episodes: list[EpisodeSummary] = field(default_factory=list)
    skipped: list[SkippedEpisode] = field(default_factory=list)

    @property
    def total_frames(self) -> int:
        return sum(ep.frames_written for ep in self.episodes)


class Gr00tWriter(V2Writer):
    """One output dataset: parquet + mp4s per episode, and the meta/ tree at the end."""

    def __init__(
        self,
        root: Path,
        *,
        fps: int,
        chunks_size: int = DEFAULT_CHUNKS_SIZE,
        video_features: dict[str, dict[str, Any]],
        vector_features: dict | None = None,
    ) -> None:
        super().__init__(root, fps=fps, chunks_size=chunks_size)
        self.video_features = video_features
        self.vector_features = vector_features or {
            STATE_KEY: {"dtype": "float32", "shape": [STATE_DIM], "names": list(STATE_NAMES)},
            ACTION_KEY: {"dtype": "float32", "shape": [ACTION_DIM], "names": list(ACTION_NAMES)},
        }

    @property
    def video_keys(self) -> list[str]:
        return list(self.video_features)

    def write_episode(
        self,
        *,
        episode_index: int,
        task: str,
        state: np.ndarray,
        actions: np.ndarray,
        parquet_path: Path,
    ) -> int:
        """One episode (``V2Writer.write_rows``): bare pyarrow, as Psi-0's, since GR00T reads
        with pd.read_parquet and wants plain list columns."""
        timestamp = self.write_rows({STATE_KEY: state, ACTION_KEY: actions}, episode_index=episode_index,
                                    task=task, parquet_path=parquet_path)
        # `timestamp` too, and it is not optional: generate_stats() collects EVERY feature
        # whose declared dtype contains "float" and calls check_stats_validity on the whole
        # set. One missing entry fails the check, which silently regenerates meta/stats.json
        # by scanning every parquet in the dataset on rank 0 before the first step.
        self.stats.add("timestamp", timestamp.reshape(-1, 1))
        return len(timestamp)

    def features(self) -> dict[str, Any]:
        return {
            **self.video_features,
            **self.vector_features,
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        }

    def finalize(self) -> None:
        meta = self.write_meta(CODEBASE_VERSION)
        modality = modality_json(
            state_dim=feature_width(self.vector_features, STATE_KEY),
            action_dim=feature_width(self.vector_features, ACTION_KEY),
        )
        (meta / "modality.json").write_text(json.dumps(modality, indent=2), encoding="utf-8")

        # All six of mean/std/min/max/q01/q99 per float feature. GR00T's
        # check_stats_validity demands every one of them and silently REGENERATES the whole
        # file when any is missing, which costs a full-dataset scan on rank 0 before the
        # first training step.
        (meta / "stats.json").write_text(
            json.dumps(self.stats.finish(), indent=2), encoding="utf-8"
        )


def convert_session(
    input_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
    strict: bool = False,
    chunks_size: int = DEFAULT_CHUNKS_SIZE,
) -> ConversionSummary:
    """Derive the GR00T v2.1 tree from the finished v3.0 dataset at ``input_path``."""
    source = LeRobotV3Source(input_path)
    _ = source.entries
    output_path = destination(output_path)

    dimensions(source.info)
    sonic_action_ranges(feature_width(source.features, ACTION_KEY))
    video_keys = list(WRIST_IMAGE_KEYS)
    with staged_outputs(source.root, {"train": output_path}, version=CODEBASE_VERSION,
                        overwrite=overwrite) as staged:
        writer = Gr00tWriter(
            staged["train"], fps=source.fps, chunks_size=chunks_size,
            video_features={key: source.features[key] for key in video_keys},
            vector_features={key: source.features[key] for key in (STATE_KEY, ACTION_KEY)},
        )
        # Source order first: task_index values then match the v3.0 dataset's.
        for text in source.tasks:
            writer.task_index(text)
        summary = ConversionSummary(
            input=str(source.root), output=str(output_path), fps=source.fps, video_keys=video_keys,
            image_shape=list(source.features[VIDEO_KEY]["shape"]),
        )
        entries: list[dict[str, Any]] = []
        print(f"[convert_gr00t] {source.root}: {len(source)} episodes at {source.fps} Hz, "
              f"cameras {list(WRIST_VIEWS)}")

        for position, episode in enumerate(source, start=1):
            episode_index = writer.next_episode_index
            written: list[Path] = []
            try:
                for key in video_keys:
                    path, start, end = episode.videos[key]
                    target = writer.video_path(episode_index, key)
                    written.append(target)
                    cut_episode_video(path, target, start, end, frames=episode.length)
                written.append(writer.parquet_path(episode_index))
                rows = writer.write_episode(
                    episode_index=episode_index,
                    task=episode.tasks[0],
                    state=source.column(episode.data, STATE_KEY),
                    actions=source.column(episode.data, ACTION_KEY),
                    parquet_path=writer.parquet_path(episode_index),
                )
                summary.episodes.append(EpisodeSummary(
                    path=str(episode.source.get("path", "")), episode_index=episode_index,
                    source_episode_index=episode.episode_index, frames_written=rows,
                ))
                entries.append({**episode.source, "episode_index": episode_index,
                                "source_episode_index": episode.episode_index,
                                "frames_written": rows})
            except Exception as error:
                if strict:
                    raise
                for path in written:
                    path.unlink(missing_ok=True)
                reason = f"{type(error).__name__}: {error}"
                summary.skipped.append(SkippedEpisode(
                    path=str(episode.source.get("path", episode.episode_index)), reason=reason))
                print(f"[convert_gr00t] SKIP episode {position}/{len(source)} "
                      f"(source episode {episode.episode_index}): {reason}")

        if not summary.episodes:
            raise ValueError(f"No usable episodes; all {len(summary.skipped)} were skipped")
        writer.finalize()

        manifest = derived_manifest(source, output_path)
        summary_dict = asdict(summary)
        manifest.update(video_keys=video_keys, image_shape=summary_dict["image_shape"],
                        episodes=entries, skipped=summary_dict["skipped"],
                        total_frames=summary.total_frames)
        publish_language(source, manifest)
        (writer.root / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = converter_parser(
        "Convert a LeRobot v3.0 dataset to the LeRobot v2.1 layout GR00T N1.7 reads", DEFAULT_OUTPUT_PATH
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing derived dataset after successful conversion.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = convert_session(
        args.lerobot_dir, args.save_dir, overwrite=args.overwrite, chunks_size=args.chunks_size
    )
    print(f"Wrote {summary.total_frames} frames across {len(summary.episodes)} episodes")
    if summary.skipped:
        print(f"Skipped {len(summary.skipped)} unusable episodes:")
        for entry in summary.skipped:
            print(f"  {entry.path}: {entry.reason}")
    print(f"Dataset: {summary.output}")


if __name__ == "__main__":
    main()
