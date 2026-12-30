from __future__ import annotations

import json
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from behavior_humanoid_policy.data.schema import ACTION_NAMES, DEFAULT_EMBODIMENT, LANGUAGE_VERSION, STATE_NAMES
from behavior_humanoid_policy.data.lerobot_stats import write_exact_stats
from behavior_humanoid_policy.language.stage_language import (
    DEFAULT_CATALOG_ROOT, language_map, load_catalog,
)

_MISSING_V3 = [name for name in ("av", "lerobot", "pandas", "pyarrow", "torch") if find_spec(name) is None]
if _MISSING_V3:
    LeRobotDataset = None
else:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERA_LEVELS = {
    "observation.images.left": 40,
    "observation.images.wrist_left": 160,
    "observation.images.wrist_right": 220,
}
RELEASE_LEVELS = {"observation.images.right": 100, **CAMERA_LEVELS}


def _pyav_with_encoder(codec: str):
    if find_spec("av") is None:
        raise unittest.SkipTest("video fixture requires PyAV")
    import av

    try:
        av.Codec(codec, "w")
    except av.codec.codec.UnknownCodecError as error:
        raise unittest.SkipTest(f"PyAV has no {codec} encoder") from error
    return av


def write_mp4(path: Path, n: int, level: int, size=(48, 32)) -> None:
    av = _pyav_with_encoder("libx264")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", 50)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0"}
        for _ in range(n):
            frame = np.full((size[1], size[0], 3), level, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_v3(root: Path, task="make_coffee", episodes=None, *, img_size=8, cameras=None,
             action_shift=0, frame_skip=1, source_frames=None, offset=0, crf=18,
             assets=None, instruction=None, no_neck=False):
    if _MISSING_V3:
        raise unittest.SkipTest(f"v3 fixture requires {', '.join(_MISSING_V3)}")
    _pyav_with_encoder("h264")
    if episodes is None:
        episodes = [np.zeros(6, dtype=int)]
    from object_fixture import rendered_instruction

    template = load_catalog(DEFAULT_CATALOG_ROOT, task)["instruction"]
    entries, instructions = [], []
    for i, episode in enumerate(episodes):
        instructions.append(instruction if instruction is not None else
                            rendered_instruction(task, assets[i] if assets else None))
        frames = source_frames if source_frames is not None else np.arange(len(episode)) * frame_skip
        entries.append(dict(episode_id=f"{root.name}/{i:04d}", activity=task,
                            frames_total=int(frames[-1]) + action_shift + 1, frames_written=len(episode),
                            frames_fresh=len(episode)))

    table = list(dict.fromkeys(instructions))
    cameras = cameras or RELEASE_LEVELS
    height, width = (img_size, img_size) if img_size else (4, 8)
    views = {key: np.full((height, width, 3), level, np.uint8) for key, level in cameras.items()}
    features = {key: dict(dtype="video", shape=view.shape, names=["height", "width", "channels"])
                for key, view in views.items()}
    features.update({
        "observation.state": dict(dtype="float32", shape=(48,), names=STATE_NAMES),
        "action": dict(dtype="float32", shape=(80,), names=ACTION_NAMES),
    })
    dataset = LeRobotDataset.create(repo_id=f"local/{root.name}", root=root, fps=50, features=features,
                                    robot_type=DEFAULT_EMBODIMENT, vcodec="h264")
    dataset.meta.save_episode_tasks(table)
    for i, entry in enumerate(entries):
        entry["task_index"] = table.index(instructions[i])
        for j in range(entry["frames_written"]):
            frame = int(source_frames[j]) if source_frames is not None else j * frame_skip
            state = np.r_[np.arange(29) + frame * 29 + offset + i, [2] * 7, [3] * 7, 4, 4, 0, 0, -1]
            action = [frame + action_shift + offset] * 64 + [5] * 7 + [6] * 7 + [7] * 2
            if no_neck:
                state[43:45] = 0
                action[-2:] = [0, 0]
            dataset.add_frame({**views, "task": instructions[i], "observation.state": state.astype(np.float32),
                               "action": np.asarray(action, np.float32)})
        dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    write_exact_stats(root, record=True)
    manifest = dict(
        input=root.name, output=str(root), fps=50, frame_skip=frame_skip, img_size=img_size,
        include_right="observation.images.right" in views, wrist="observation.images.wrist_left" in views,
        crf=crf, no_neck=no_neck, action_shift=action_shift, source_cameras={key: [width, height] for key in views},
        episodes=entries, skipped=[], total_frames=sum(map(len, episodes)),
        language_version=LANGUAGE_VERSION,
        language=language_map({task: template}, {task: table}, table),
    )
    (root / "conversion_manifest.json").write_text(json.dumps(manifest))
    return root
