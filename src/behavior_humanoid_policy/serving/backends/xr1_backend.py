"""Xiaomi model process; shares preprocessing with training and never imports the sim."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image

from ...policy.xr1.train_adapter import checkpoint_dir
from ...policy.xr1.data import normalize_state, denormalize_action
from ...policy.xr1.model import VIEWS, ordered_views, prompt_messages


class Xr1Backend:
    backend_name = "xr1"
    image_shape = (224, 224, 3)
    state_shape = (48,)
    action_shape = (30, 80)

    def __init__(self, model_path, *, device="cuda:0"):
        import torch
        from mibot.models import MIMODEL
        from mibot.data.collate.custom_collate import CustomCollate

        self.torch, self.device = torch, device
        checkpoint = checkpoint_dir(Path(model_path))
        config = json.loads((checkpoint / "run_config.json").read_text())
        self.state_shape = (config["model"]["state_dim"],)
        self.action_shape = (config["model"]["action_length"], config["model"]["action_dim"])
        # The cameras the checkpoint was trained on (ego only before wrist support), as
        # the observation keys the evaluator renders.
        self.cameras = ordered_views(config.get("cameras", ["ego"]))
        self.image_keys = tuple(VIEWS[view][1] for view in self.cameras)
        self.stats = json.loads((checkpoint / "stats.json").read_text())
        model_config = dict(
            config["model"], backbone_path=str(checkpoint / "processor")
        )
        self.model = MIMODEL.build(model_config)
        weights = torch.load(
            checkpoint / "model_states.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )["module"]
        if any(not key.startswith("model.") for key in weights):
            raise ValueError("XR1 inference weights have unexpected non-model keys")
        self.model.load_state_dict(
            {k.removeprefix("model."): v for k, v in weights.items()}, strict=True
        )
        self.model.eval().to(device)
        self.processor = CustomCollate(
            processor_path=str(checkpoint / "processor")
        ).processor
        self.processor.tokenizer.padding_side = "right"

    def reset(self):
        # Synchronous inference builds a new VLM cache for every observation.
        pass

    def views(self, image):
        """``{view: PIL image}`` for every trained camera, from one ego image or a dict
        keyed by observation key."""
        if not isinstance(image, dict):
            image = {VIEWS["ego"][1]: image}
        if sorted(image) != sorted(self.image_keys):
            raise ValueError(f"XR1 checkpoint needs cameras {list(self.image_keys)}, got {sorted(image)}")
        views = {}
        for view in self.cameras:
            array = np.asarray(image[VIEWS[view][1]])
            if array.shape != self.image_shape or array.dtype != np.uint8:
                raise ValueError(f"XR1 expects a uint8 224x224 RGB image for {view}")
            views[view] = Image.fromarray(array)
        return views

    def act(self, image, state, prompt):
        views, state = self.views(image), np.asarray(state, dtype=np.float32)
        if state.shape != self.state_shape or not np.isfinite(state).all():
            raise ValueError(f"XR1 expects a finite state with shape {self.state_shape}")
        torch = self.torch
        batch = self.processor.apply_chat_template(
            [prompt_messages(views, prompt)],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            images_kwargs={"do_resize": False},
        )
        batch = {
            k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()
        }
        batch.update(
            state=torch.from_numpy(normalize_state(state, self.stats)[None]).to(
                self.device
            ),
            action=torch.zeros((1, *self.action_shape), device=self.device, dtype=torch.bfloat16),
            action_mask=torch.ones((1, *self.action_shape), device=self.device, dtype=torch.bool),
            prefix_length=0,
        )
        with torch.inference_mode():
            normalized = self.model.generate(batch).detach().float().cpu().numpy()
        if normalized.shape != (1, *self.action_shape) or not np.isfinite(normalized).all():
            raise ValueError(
                f"XR1 returned an invalid action chunk: {normalized.shape}"
            )
        action = denormalize_action(normalized[0], self.stats)
        if not np.isfinite(action).all():
            raise ValueError("XR1 action denormalization is non-finite")
        return action

    def close(self):
        self.model = None
