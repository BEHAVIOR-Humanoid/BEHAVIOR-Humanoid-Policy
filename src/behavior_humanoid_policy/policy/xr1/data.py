"""Packed demonstration contract and shared XR-1 normalization (no torch import)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .train_adapter import HORIZON
from ...data.schema import dimensions

EPS = 1e-6


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"xr1 dataset path escapes its root: {relative}")
    return path


def episode_records(root):
    return [
        json.loads(line)
        for line in (Path(root) / "meta/episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]


def action_chunk(actions, frame):
    steps = min(HORIZON, len(actions) - frame)
    if steps < 1:
        raise ValueError("xr1: empty action chunk")
    values = actions[frame : frame + steps]
    padded = np.concatenate((values, np.repeat(values[-1:], HORIZON - steps, axis=0)))
    mask = np.zeros((HORIZON, actions.shape[1]), dtype=bool)
    mask[:steps] = True
    return padded, mask, steps


def normalize_state(state, stats):
    state = np.asarray(state, dtype=np.float32).reshape(1, -1)
    lo, hi = (
        np.asarray(stats["q01"], dtype=np.float32),
        np.asarray(stats["q99"], dtype=np.float32),
    )
    valid = hi > lo
    out = np.zeros_like(state)
    out[valid] = 2 * (state[valid] - lo[valid]) / (hi[valid] - lo[valid] + EPS) - 1
    return np.clip(out, -1, 1)


def normalize_action(action, stats):
    return (
        (np.asarray(action) - np.asarray(stats["mean"]))
        / (np.asarray(stats["std"]) + EPS)
    ).astype(np.float32)


def denormalize_action(action, stats):
    return (
        np.asarray(action) * (np.asarray(stats["std"]) + EPS)
        + np.asarray(stats["mean"])
    ).astype(np.float32)


def compute_stats(episodes):
    sums = squares = None
    counts = np.zeros(HORIZON, dtype=np.int64)
    states = []
    for values in episodes:
        if sums is None:
            sums = np.zeros((HORIZON, values["action"].shape[1]), dtype=np.float64)
            squares = sums.copy()
        states.append(values["state"])
        for offset in range(min(HORIZON, len(values["action"]))):
            action = values["action"][offset:].astype(np.float64)
            sums[offset] += action.sum(axis=0)
            squares[offset] += (action * action).sum(axis=0)
            counts[offset] += len(action)
    if not counts[0]:
        raise ValueError("xr1: cannot normalize an empty dataset")
    mean = sums / np.maximum(counts[:, None], 1)
    std = np.sqrt(np.maximum(squares / np.maximum(counts[:, None], 1) - mean * mean, 0))
    for offset in range(HORIZON):
        if not counts[offset]:
            mean[offset], std[offset] = mean[0], std[0]
    q01, q99 = np.quantile(np.concatenate(states), [0.01, 0.99], axis=0)
    return dict(
        mean=mean.tolist(),
        std=std.tolist(),
        q01=[q01.tolist()],
        q99=[q99.tolist()],
        counts=counts.tolist(),
    )


def validate_episodes(root, info, entries):
    from ...data.episode_video import video_frame_count

    state_dim, action_dim = dimensions(info)
    records = episode_records(root)
    if len(records) != info["total_episodes"] or len(entries) != len(records):
        raise ValueError("xr1: episode count mismatch")
    total = 0
    for record, entry in zip(records, entries, strict=True):
        annotation = json.loads(inside(root, record["annotation"]).read_text())
        with np.load(inside(root, annotation["arrays"]), allow_pickle=False) as values:
            n = record["length"]
            if set(values.files) != {"state", "action", "task_index", "frame_index"}:
                raise ValueError(f"xr1: unexpected arrays in {record['annotation']}")
            for key, shape in (
                ("state", (n, state_dim)),
                ("action", (n, action_dim)),
                ("task_index", (n,)),
                ("frame_index", (n,)),
            ):
                if values[key].shape != shape or not np.isfinite(values[key]).all():
                    raise ValueError(f"xr1: invalid {key} in {record['annotation']}")
            if not np.array_equal(values["frame_index"], np.arange(n)):
                raise ValueError("xr1: invalid frame_index")
            tasks = values["task_index"]
            if (n < 1 or n != entry["frames_written"] or annotation["activity"] != entry["activity"]
                    or not np.all(tasks == entry["task_index"])):
                raise ValueError("xr1: invalid task index or empty episode")
            if any(values[k].dtype.kind not in "iu" for k in ("task_index", "frame_index")):
                raise ValueError("xr1: indices must be integers")
        videos = annotation.get("videos")
        if not isinstance(videos, dict) or videos.keys() != set(info["cameras"]):
            raise ValueError(f"xr1: {record['annotation']} needs videos for {info['cameras']}")
        for name in videos.values():
            video = inside(root, name)
            if video_frame_count(video) != n:
                raise ValueError(f"xr1: video/frame mismatch: {video}")
            import av

            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height) != (224, 224) or float(
                    stream.average_rate
                ) != 50:
                    raise ValueError(f"xr1: expected 224x224 video at 50 Hz: {video}")
        total += n
    if total != info["total_frames"]:
        raise ValueError("xr1: total frame count mismatch")
