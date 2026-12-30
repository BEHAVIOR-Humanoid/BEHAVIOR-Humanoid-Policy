"""Pack XR-1 training data from a finished BHP LeRobot v3.0 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np

from ...data.lerobot_v3 import LeRobotV3Source, cut_episode_video, derived_manifest
from ...language.stage_language import publish_language
from .train_adapter import FORMAT, FPS, HORIZON, check_dataset
from .data import compute_stats
from .model import TRAIN_CAMERAS, VIEWS


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def convert_session(input_path, output_path, *, overwrite=False):
    source = LeRobotV3Source(input_path)
    _ = source.entries
    output = Path(output_path).expanduser().resolve()
    if output == source.root or output in source.root.parents or source.root in output.parents:
        raise ValueError("input and output must be disjoint directories")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}")
    if source.fps != FPS:
        raise ValueError(
            f"XR-1 G1 training and rollout currently require 50 Hz data; {source.root} is {source.fps} Hz"
        )
    for view in TRAIN_CAMERAS:
        key = VIEWS[view][1]
        if key not in source.video_keys or source.features[key].get("shape") != [224, 224, 3]:
            raise ValueError(f"XR-1 needs a 224x224 {key} in the v3.0 dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent)
    )
    backup = output.with_name(f".{output.name}.backup-{uuid.uuid4().hex}")
    records, language_records = [], []
    activities = []
    try:
        for index, episode in enumerate(source):
            entry = episode.source
            episode_id = entry.get("episode_id") or entry.get("path") or f"episode_{index:06d}"
            activity = entry["activity"]
            if activity not in activities:
                activities.append(activity)
            record = {"source": str(episode_id), "activity": activity, "task_index": entry["task_index"],
                      "frames_written": episode.length}
            if episode.length != entry["frames_written"] or len(episode.data) != episode.length:
                raise ValueError(f"{episode_id}: manifest and v3.0 episode lengths differ")
            indices = np.arange(episode.length, dtype=np.int64)
            if not np.array_equal(indices, episode.data["frame_index"].to_numpy()):
                raise ValueError(f"{episode_id}: invalid v3.0 frame_index sequence")
            states = source.column(episode.data, "observation.state")
            actions = source.column(episode.data, "action")
            if not (np.isfinite(states).all() and np.isfinite(actions).all()):
                raise ValueError(f"{episode_id}: non-finite state/action")
            stem = f"episode_{index:06d}"
            arrays_name = f"data/{stem}.npz"
            videos = {view: f"videos/{stem}.{view}.mp4" for view in TRAIN_CAMERAS}
            for view, name in videos.items():
                video, start, end = episode.videos[VIEWS[view][1]]
                cut_episode_video(video, staging / name, start, end, frames=episode.length)
            arrays = {
                "state": states,
                "action": actions,
                "task_index": episode.data["task_index"].to_numpy(dtype=np.int64),
                "frame_index": indices,
            }
            (staging / "data").mkdir(exist_ok=True)
            np.savez_compressed(staging / arrays_name, **arrays)
            annotation_name = f"episodes/{stem}.json"
            write_json(
                staging / annotation_name,
                dict(
                    arrays=arrays_name,
                    videos=videos,
                    activity=activity,
                    num_frames=episode.length,
                ),
            )
            records.append(
                dict(
                    episode_index=index,
                    annotation=annotation_name,
                    length=episode.length,
                )
            )
            language_records.append(record)
            print(
                f"[convert_xr1] {index + 1}/{len(source)}: {episode.length} frames",
                flush=True,
            )

        def arrays_iter():
            for record in records:
                with np.load(
                    staging / f"data/episode_{record['episode_index']:06d}.npz",
                    allow_pickle=False,
                ) as values:
                    yield {"state": values["state"], "action": values["action"]}

        info = dict(
            codebase_version=FORMAT,
            fps=FPS,
            action_horizon=HORIZON,
            robot_type="behavior_humanoid",
            # One activity keeps the single-task field; a multi-task pack lists them.
            activity=activities[0] if len(activities) == 1 else None,
            activities=activities,
            total_episodes=len(records),
            total_tasks=len(source.tasks),
            total_frames=sum(r["length"] for r in records),
            features={
                "observation.state": dict(source.features["observation.state"]),
                "action": dict(source.features["action"]),
                **{VIEWS[view][1]: dict(dtype="video", shape=[224, 224, 3]) for view in TRAIN_CAMERAS},
            },
            cameras=TRAIN_CAMERAS,
        )
        write_json(staging / "meta/info.json", info)
        write_json(staging / "meta/stats.json", compute_stats(arrays_iter()))
        (staging / "meta/episodes.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
        (staging / "meta/tasks.jsonl").write_text(
            "".join(
                json.dumps(dict(task_index=i, task=t)) + "\n"
                for i, t in enumerate(source.tasks)
            )
        )
        manifest = dict(
            format=FORMAT,
            status="completed",
            input=str(source.root),
            source_format="lerobot_v3.0",
            output=str(output),
            episodes=language_records,
            total_frames=info["total_frames"],
        )
        publish_language(source, manifest)
        # What the rows were built with, so lerobot_v3.derived_mismatch can tell when the
        # v3.0 source changed under this dataset (as it does for GR00T and Psi0).
        manifest = {**derived_manifest(source, output), **manifest}
        write_json(staging / "conversion_manifest.json", manifest)
        check_dataset(staging, check_files=True)
        if output.exists():
            output.rename(backup)
        try:
            staging.rename(output)
        except Exception:
            if backup.exists():
                backup.rename(output)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot_dir", "--input", required=True, type=Path,
                        help="BHP LeRobot v3.0 dataset (50 Hz, 224x224 left eye and both wrists, with full instructions)")
    parser.add_argument("--save_dir", "--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    convert_session(args.lerobot_dir, args.save_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
