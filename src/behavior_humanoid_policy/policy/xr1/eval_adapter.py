"""XR-1 runtime bound into the shared synchronous Behavior-Humanoid evaluator."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
import numpy as np

from ...rollout.embodiment import ACTION_WIDTH, STATE_WIDTH, require_default
from ...training.rate import read_record
from .._inference import rollout_steps
from .._eval_shim import ChunkQueueRuntime, RuntimePlan, run_isaac
from .train_adapter import FPS, checkpoint_dir


class Xr1Runtime(ChunkQueueRuntime):
    backend = "xr1"

    def __init__(self, model_dir, device):
        import torch

        from ...serving.client import RemotePolicyClient

        self.torch = torch
        self.model_dir = checkpoint_dir(Path(model_dir))
        super().__init__()
        self.exec_horizon = rollout_steps("xr1", 30)
        self.action_shape = (30, ACTION_WIDTH)
        self.client = RemotePolicyClient(
            os.environ["XR1_ENDPOINT"],
            timeout_s=float(os.environ.get("XR1_TIMEOUT_S", "120")),
            action_shape=self.action_shape,
        )
        hello = self.client.ping()
        if (
            hello.get("backend") != "xr1"
            or tuple(hello.get("state_shape") or ()) != (STATE_WIDTH,)
            or tuple(hello.get("action_shape") or ()) != self.action_shape
            or tuple(hello.get("image_shape") or ()) != (224, 224, 3)
        ):
            self.client.close()
            raise ValueError(f"incompatible XR1 server: {hello}")
        # The cameras the served checkpoint was trained on; the evaluator renders these.
        self.image_keys = tuple(hello.get("image_keys") or ("observation.images.left",))

    @property
    def description(self):
        return f"xr1 {self.model_dir.name} (Tp=30, Ta={self.exec_horizon})"

    def reset(self) -> None:
        super().reset()
        self.client.reset()

    def _predict_chunk(self, image, state) -> list[np.ndarray]:
        if isinstance(image, dict):
            image = {key: np.asarray(value) for key, value in image.items()}
        else:
            image = np.asarray(image)
        state_array = np.asarray(state, dtype=np.float32).reshape(-1)
        chunk = self.client.act(image, state_array, self.prompt)
        if chunk.shape != self.action_shape or not np.isfinite(chunk).all():
            raise ValueError("invalid XR1 action chunk")
        return list(chunk[: self.exec_horizon])

    def close(self):
        self.client.close()


def _infer_checkpoint_hz(checkpoint: Path) -> float:
    path = checkpoint / "run_config.json"
    fps = read_record(path).get("fps")
    if fps != FPS:
        raise ValueError(f"{path}: XR1 training requires fps={FPS}, got {fps!r}")
    return float(fps)


def runtime_factory(checkpoint: Path) -> RuntimePlan:
    require_default("xr1")
    model_dir = checkpoint_dir(checkpoint)
    return RuntimePlan(model_dir, _infer_checkpoint_hz(model_dir), partial(Xr1Runtime, model_dir))


def main(argv: list[str] | None = None) -> int:
    return run_isaac(__spec__.name, argv)


if __name__ == "__main__":
    raise SystemExit(main())
