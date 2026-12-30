"""Torch dataset returning Xiaomi's native collator payload from packed G1 episodes."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ...language.stage_language import read_tasks
from .data import (
    episode_records,
    inside,
    action_chunk,
    normalize_action,
    normalize_state,
)
from .model import TRAIN_CAMERAS, prompt_messages


class Xr1Dataset(Dataset):
    def __init__(self, root, *, augment=True):
        self.root = Path(root)
        self.records = episode_records(self.root)
        self.ends = np.cumsum([r["length"] for r in self.records])
        self.stats = json.loads((self.root / "meta/stats.json").read_text())
        self.tasks = read_tasks(self.root)
        self.augment = augment

    def __len__(self):
        return int(self.ends[-1])

    @lru_cache(maxsize=4)
    def _episode(self, index):
        annotation = json.loads(
            inside(self.root, self.records[index]["annotation"]).read_text()
        )
        with np.load(
            inside(self.root, annotation["arrays"]), allow_pickle=False
        ) as values:
            arrays = {key: values[key] for key in values.files}
        return annotation, arrays

    @lru_cache(maxsize=4)
    def _video(self, name):
        from decord import VideoReader

        return VideoReader(str(inside(self.root, name)), num_threads=2)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.ends, index, side="right"))
        frame = int(index - (self.ends[episode - 1] if episode else 0))
        annotation, values = self._episode(episode)
        videos = annotation["videos"]
        images = {
            view: Image.fromarray(self._video(videos[view])[frame].asnumpy())
            for view in TRAIN_CAMERAS
        }
        if self.augment:
            from torchvision.transforms.functional import (
                adjust_brightness,
                adjust_contrast,
                adjust_saturation,
            )

            # Drawn once per sample and applied to every camera, as XPolicyLab's
            # Xiaomi-Robotics-1 loader does, so the views stay photometrically consistent.
            for operation, factor in (
                (adjust_brightness, random.uniform(1 - 32 / 255, 1 + 32 / 255)),
                (adjust_contrast, random.uniform(0.5, 1.5)),
                (adjust_saturation, random.uniform(0.5, 1.5)),
            ):
                if random.randint(0, 1):
                    images = {view: operation(image, factor) for view, image in images.items()}
        action, mask, steps = action_chunk(values["action"], frame)
        action = normalize_action(action, self.stats)
        messages = prompt_messages(images, self.tasks[int(values["task_index"][frame])])
        messages += [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Robot state: <state>"}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "".join(f"<a_{i}>" for i in range(steps)) + "<score>",
                    }
                ],
            },
        ]
        return dict(
            messages=messages,
            action=torch.from_numpy(action),
            action_mask=torch.from_numpy(mask),
            state=torch.from_numpy(normalize_state(values["state"][frame], self.stats)),
            vlm_action_target=torch.from_numpy(action[:steps]),
            vlm_action_mask=torch.from_numpy(mask[:steps]),
            vlm_action_actual_length=steps,
        )
