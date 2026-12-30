"""Evaluate DreamZero through the standard simulator using an isolated model server."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import numpy as np

from ...data.schema import WRIST_IMAGE_KEYS
from ...training.rate import checked_fps, dataset_fps, read_record, run_fps
from .._inference import rollout_steps
from .._eval_shim import ChunkQueueRuntime, RuntimePlan, run_isaac
from .train_adapter import EMBODIMENT_TAG
from .checkpoint import dreamzero_checkpoint_dir


class DreamZeroRuntime(ChunkQueueRuntime):
    backend = "dreamzero"

    def __init__(self, model_dir: Path, device: str) -> None:
        import torch

        self.torch = torch
        self.model_dir, self.step = dreamzero_checkpoint_dir(Path(model_dir))
        super().__init__()
        self.exec_horizon = rollout_steps("dreamzero", 32)
        endpoint = os.environ.get("DREAMZERO_ENDPOINT", "").strip()
        if not endpoint:
            raise ValueError("DREAMZERO_ENDPOINT is required")
        timeout = float(os.environ.get("DREAMZERO_TIMEOUT_S", "120"))
        from ...serving.client import RemotePolicyClient

        self.client = RemotePolicyClient(endpoint, timeout_s=timeout)
        hello = self.client.ping()
        if hello.get("backend") != "dreamzero" or tuple(hello.get("action_shape") or ()) != (32, 80):
            raise ValueError(f"incompatible DreamZero server: {hello}")
        self.image_keys = tuple(hello.get("image_keys") or WRIST_IMAGE_KEYS[:1])

    @property
    def description(self) -> str:
        return f"dreamzero {self.model_dir.name} (Tp=32, Ta={self.exec_horizon})"

    def reset(self) -> None:
        super().reset()
        self.client.reset()

    def _predict_chunk(self, image, state) -> list[np.ndarray]:
        state_array = np.asarray(state, dtype=np.float32).reshape(-1)
        chunk = self.client.act(image, state_array, self.prompt)
        return list(chunk[: self.exec_horizon])

    def close(self) -> None:
        self.client.close()

    def __del__(self) -> None:  # pragma: no cover - best effort during interpreter exit
        try:
            self.close()
        except Exception:
            pass


def _infer_checkpoint_hz(model_dir: Path) -> float:
    # DreamZero serializes the training video's fps as a float in every checkpoint.
    path = model_dir / "experiment_cfg/metadata.json"
    if path.is_file():
        metadata = read_record(path)
        if EMBODIMENT_TAG in metadata:
            try:
                fps = metadata[EMBODIMENT_TAG]["modalities"]["video"]["left"]["fps"]
            except (KeyError, TypeError) as error:
                raise ValueError(f"{path} lacks the training video fps") from error
            if isinstance(fps, float) and fps.is_integer():
                fps = int(fps)
            return float(checked_fps(fps, path))
    fps = run_fps(model_dir, "dreamzero")
    if fps is not None:
        return float(fps)
    for directory in (model_dir, model_dir.parent):
        record = directory / "dreamzero_run_metadata.json"
        if record.is_file() and (dataset := read_record(record).get("dataset")):
            return float(dataset_fps(Path(dataset)))
    raise ValueError(f"Cannot determine training fps for DreamZero checkpoint {model_dir}")


def runtime_factory(checkpoint: Path) -> RuntimePlan:
    from ...rollout.embodiment import require_default

    require_default("dreamzero")
    model_dir = dreamzero_checkpoint_dir(checkpoint)[0]
    return RuntimePlan(model_dir, _infer_checkpoint_hz(model_dir), partial(DreamZeroRuntime, model_dir))


def main(argv: list[str] | None = None) -> int:
    return run_isaac(__spec__.name, argv)


if __name__ == "__main__":
    raise SystemExit(main())
