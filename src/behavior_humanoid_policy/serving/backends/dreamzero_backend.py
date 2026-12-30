"""DreamZero G1 adapter with the repository's exact observation/action contract."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from behavior_humanoid_policy.data.schema import WRIST_IMAGE_KEYS
from behavior_humanoid_policy.policy.dreamzero.train_adapter import EMBODIMENT_TAG, VIDEO_KEYS, rollout_tokenizer
from behavior_humanoid_policy.policy.gr00t.train_adapter import MODALITY_ACTION_RANGES

ACTION_KEYS = tuple(MODALITY_ACTION_RANGES)
ACTION_WIDTHS = {
    key: end - start for key, (start, end) in MODALITY_ACTION_RANGES.items()
}


class DreamZeroBackend:
    backend_name = "dreamzero"
    image_shape = (224, 224, 3)
    state_shape = (48,)
    action_shape = (32, 80)

    def __init__(self, model_path: Path | str, *, device: str = "cuda:0") -> None:
        from behavior_humanoid_policy.policy.dreamzero.checkpoint import dreamzero_checkpoint_dir, rollout_base

        model_path, _ = dreamzero_checkpoint_dir(Path(model_path))
        base_path = rollout_base(model_path)
        tokenizer_path = rollout_tokenizer()
        os.environ.setdefault("DISABLE_KV_CACHE", "true")
        os.environ.setdefault("ENABLE_DIT_CACHE", "false")
        os.environ.setdefault("ATTENTION_BACKEND", "torch")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from dreamzero.groot.vla.data.schema import EmbodimentTag
        from dreamzero.groot.vla.model.n1_5.sim_policy import GrootSimPolicy

        self.torch = torch
        self.dist = dist
        self._owns_process_group = False
        if not dist.is_initialized():
            rendezvous = os.environ.get("DREAMZERO_DIST_FILE")
            if not rendezvous:
                rendezvous = f"/tmp/bhp-dreamzero-dist-{os.getpid()}"
            dist.init_process_group(
                backend="nccl" if str(device).startswith("cuda") else "gloo",
                init_method=f"file://{Path(rendezvous).resolve()}",
                rank=0,
                world_size=1,
            )
            self._owns_process_group = True
        if str(device).startswith("cuda"):
            index = int(str(device).split(":", 1)[1]) if ":" in str(device) else 0
            torch.cuda.set_device(index)
        mesh_device = "cuda" if str(device).startswith("cuda") else "cpu"
        device_mesh = init_device_mesh(mesh_device, mesh_shape=(1,), mesh_dim_names=("ip",))
        self.policy = GrootSimPolicy(
            embodiment_tag=EmbodimentTag(EMBODIMENT_TAG),
            model_path=str(Path(model_path).resolve()),
            device=device,
            device_mesh=device_mesh,
            pretrained_base_path=str(base_path) if base_path is not None else None,
            tokenizer_path_override=tokenizer_path,
        )
        text_device = os.environ.get("DREAMZERO_TEXT_ENCODER_DEVICE")
        if text_device and torch.device(text_device) != torch.device(device):
            self._place_text_encoder(text_device, device)
            torch.cuda.empty_cache()
            print(f"DreamZero text encoder on {text_device}; action model on {device}", flush=True)
        configs = getattr(self.policy, "modality_configs", {})
        if hasattr(self.policy, "get_modality_config"):
            configs = self.policy.get_modality_config()
        self.video_keys = self._keys(configs, "video", "video.left")
        if self.video_keys not in (VIDEO_KEYS[:1], VIDEO_KEYS):
            raise ValueError(f"Unsupported DreamZero checkpoint cameras: {self.video_keys}")
        self.image_keys = WRIST_IMAGE_KEYS[:len(self.video_keys)]
        self.state_key = self._keys(configs, "state", "state.proprio")[0]
        self.language_key = self._keys(configs, "language", "annotation.human.task_description")[0]

    def _place_text_encoder(self, encoder_device: str, output_device: str) -> None:
        """Place the frozen encoder separately without changing its weights/dtype."""
        head = self.policy.trained_model.action_head
        encoder = head.text_encoder
        # Upstream VLA.device and head.device inspect the first parameter. Keep
        # the main-model components first so observations still route to them.
        # Re-registering changes traversal order, not parameter names or values.
        del head.text_encoder
        head.add_module("text_encoder", encoder)
        encoder.to(device=encoder_device)

        def move_inputs(_module, args):
            return tuple(
                value.to(device=encoder_device) if self.torch.is_tensor(value) else value
                for value in args
            )

        def move_output(_module, _args, output):
            return output.to(device=output_device)

        self._text_encoder_hooks = (
            encoder.register_forward_pre_hook(move_inputs),
            encoder.register_forward_hook(move_output),
        )

    @staticmethod
    def _keys(configs: Any, kind: str, fallback: str) -> tuple[str, ...]:
        value = configs.get(kind) if hasattr(configs, "get") else None
        keys = getattr(value, "modality_keys", None)
        if keys is None and isinstance(value, dict):
            keys = value.get("modality_keys")
        return tuple(keys) if keys else (fallback,)

    def reset(self) -> None:
        candidates = [self.policy, getattr(self.policy, "trained_model", None)]
        model = getattr(self.policy, "trained_model", None)
        candidates.append(getattr(model, "action_head", None))
        for target in candidates:
            if target is None:
                continue
            if hasattr(target, "current_start_frame"):
                target.current_start_frame = 0
            if hasattr(target, "language"):
                target.language = None
            for name in (
                "kv_cache",
                "dit_cache",
                "cached_context",
                "past_key_values",
                "ys",
            ):
                if hasattr(target, name):
                    setattr(target, name, None)

    def act(self, image: np.ndarray | dict[str, np.ndarray], state: np.ndarray, prompt: str) -> np.ndarray:
        images = image if isinstance(image, dict) else {self.image_keys[0]: image}
        if set(images) != set(self.image_keys):
            raise ValueError(f"Expected DreamZero cameras {self.image_keys}, got {list(images)}")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != self.state_shape or not np.isfinite(state).all():
            raise ValueError(f"expected finite state {self.state_shape}, got {state.shape}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("DreamZero prompt must be non-empty")
        obs = {self.state_key: np.ascontiguousarray(state[None]), self.language_key: prompt.strip()}
        for key, video_key in zip(self.image_keys, self.video_keys):
            array = np.asarray(images[key])
            if array.shape != self.image_shape or array.dtype != np.uint8:
                raise ValueError(f"Expected uint8 {key} {self.image_shape}, got {array.dtype} {array.shape}")
            obs[video_key] = np.ascontiguousarray(array[None])
        from tianshou.data import Batch

        with self.torch.inference_mode():
            result, _video = self.policy.lazy_joint_forward_causal(Batch(obs=obs))
        action = getattr(result, "act", None)
        if action is None:
            raise ValueError("DreamZero returned no action components")
        available = set(action.keys() if hasattr(action, "keys") else vars(action))
        parts: list[np.ndarray] = []
        for key in ACTION_KEYS:
            # GrootSimPolicy.unapply restores modality names, including "action.".
            # Retain support for unprefixed components from older policy wrappers.
            result_key = f"action.{key}" if f"action.{key}" in available else key
            if result_key not in available:
                raise ValueError(f"DreamZero action missing {key!r}; returned {sorted(available)}")
            value = action[result_key] if hasattr(action, "__getitem__") else getattr(action, result_key)
            if self.torch.is_tensor(value):
                value = value.detach().float().cpu().numpy()
            array = np.asarray(value, dtype=np.float32)
            if array.ndim == 3 and array.shape[0] == 1:
                array = array[0]
            expected = (32, ACTION_WIDTHS[key])
            if array.shape != expected or not np.isfinite(array).all():
                raise ValueError(
                    f"DreamZero action {key!r} has invalid shape/content {array.shape}; "
                    f"expected finite {expected}"
                )
            parts.append(array)
        result_array = np.concatenate(parts, axis=-1)
        if result_array.shape != self.action_shape or not np.isfinite(result_array).all():
            raise ValueError(f"DreamZero produced invalid action {result_array.shape}")
        return result_array

    def close(self) -> None:
        if self._owns_process_group and self.dist.is_initialized():
            self.dist.destroy_process_group()
