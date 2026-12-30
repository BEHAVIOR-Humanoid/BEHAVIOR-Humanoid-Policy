"""Evaluate a Ψ₀ (Psi-0) checkpoint through Behavior-Humanoid's own evaluator.

Configuration that upstream's ``parse_args`` cannot know about arrives by environment
variable rather than by flag, so this stays argv-compatible with the real evaluator:

    PSI0_INFERENCE_STEPS  flow denoising steps at inference (default 10, their default)
    PSI0_CKPT_STEP        which ckpt_<step> to load (default: the one named by
                          --checkpoint, else the latest in the run directory)

Everything else -- ``--checkpoint``, ``--n-tries``, ``--out`` -- is
upstream's, and is parsed by upstream.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

from ...training.rate import dataset_fps, read_record, run_fps
from .._eval_shim import ChunkQueueRuntime, RuntimePlan, run_isaac
from .._inference import rollout_steps
from .train_adapter import psi0_run_dir
from .image_geometry import ImageGeometry, checkpoint_geometry, from_model_transform

import numpy as np

#: The ego camera's name in the Psi-0 dataset (convert.IMAGE_KEY).
EGO_KEY = "observation.images.egocentric"

class Psi0Runtime(ChunkQueueRuntime):
    """Ψ₀ in-process, behind the interface the trial loop actually depends on.

    * **Image geometry.** New runs use 224x224. Saved resize/crop settings are
      resolved before renderer setup, so historical checkpoints keep their own
      training geometry. Scalar, aspect-preserving resize receives native pixels.

    """

    #: Ego only until a checkpoint is loaded; __init__ reads the trained cameras.
    image_keys = ("observation.images.left",)
    backend = "psi0"

    def __init__(self, model_dir: Path, device: str, *, step: str, geometry: ImageGeometry) -> None:
        import torch

        super().__init__()
        self.torch = torch
        self.num_inference_steps = rollout_steps("psi0", key="inference_steps")

        from psi.deploy.serve_psi0_simple import Server

        # Server owns what is genuinely hard to reproduce: rebuilding the LaunchConfig
        # from argv.txt + run_config.json, constructing Psi0Model at the right dims, and
        # holding the normalizer -- both the action denormalizer and the state
        # normalization in _prepare_states. Only its HTTP layer is skipped.
        self._server = Server(
            "psi0",
            model_dir,
            step,
            device,
            False,  # RTC hides inference latency; this evaluator scores in sim ticks.
            None,
            num_inference_steps=self.num_inference_steps,
        )
        self.model = self._server.model
        self.maxmin = self._server.maxmin
        self.model_transform = self._server.model_transform
        loaded_geometry = from_model_transform(self.model_transform)
        if loaded_geometry != geometry:
            raise ValueError("Psi0 loaded image transform differs from saved checkpoint geometry")
        self.image_size = geometry.render_size
        self.model_image_size = geometry.model_size
        # The cameras the checkpoint was trained on, in its repack order, and the
        # evaluator observation key each comes from (the ego view is renamed egocentric).
        self.view_keys = list(getattr(self._server, "image_keys", None) or [EGO_KEY])
        self.image_keys = tuple(
            "observation.images.left" if key == EGO_KEY else key for key in self.view_keys
        )
        self.action_dim = int(self._server.Da)
        horizon = int(self._server.Ta)
        self.exec_horizon = rollout_steps("psi0", horizon, optional=True) or horizon
        self.run_dir = model_dir
        self.step = step

    @property
    def description(self) -> str:
        return (
            f"psi0 ckpt_{self.step} (Da={self.action_dim}, Ta={self.exec_horizon}, "
            f"steps={self.num_inference_steps})"
        )

    def _predict_chunk(
        self, image: np.ndarray | dict[str, np.ndarray], state: np.ndarray
    ) -> list[np.ndarray]:
        from PIL import Image
        from torchvision.transforms import v2

        transform = v2.Compose(
            [self.model_transform.resize(), self.model_transform.center_crop()]
        )
        images = image if isinstance(image, dict) else {self.image_keys[0]: image}
        if sorted(images) != sorted(self.image_keys):
            raise ValueError(f"checkpoint cameras {list(self.image_keys)} != supplied {sorted(images)}")
        views = [
            transform(Image.fromarray(np.asarray(images[key], dtype=np.uint8), mode="RGB"))
            for key in self.image_keys
        ]
        # Training min-max scaled the state to [-1, 1] (normalize_state), and Psi0Model
        # feeds `states` straight into a Linear layer, so the raw sim state must go through
        # the same normalizer first. _prepare_states is what Ψ₀'s own server does: keep the
        # last To frames, pad to pad_state_dim, apply normalize_state_func -> (To, Ds).
        states = self._server._prepare_states({"states": np.asarray(state, dtype=np.float32)})

        with self.torch.inference_mode():
            raw = self.model.predict_action(
                observations=[views],  # B=1, cameras in the checkpoint's repack order
                states=states.unsqueeze(0),  # (B, To, Ds)
                instructions=[self.prompt],
                num_inference_steps=self.num_inference_steps,
                traj2ds=None,
            )
        raw = raw.reshape(-1, self.action_dim).float().detach().cpu().numpy()
        chunk = self.maxmin.denormalize(raw)[: self.exec_horizon]
        return [np.asarray(row, dtype=np.float32) for row in chunk]


def runtime_factory(checkpoint: Path) -> RuntimePlan:
    from ...rollout.embodiment import require_default

    require_default("psi0")
    run_dir, step = psi0_run_dir(checkpoint)
    for required in ("argv.txt", "run_config.json"):
        if not (run_dir / required).is_file():
            raise ValueError(
                f"{run_dir} is missing {required}; Ψ₀'s loader rebuilds its LaunchConfig "
                "from those two files, which training writes beside checkpoints/"
            )
    geometry = checkpoint_geometry(run_dir)
    step = os.environ.get("PSI0_CKPT_STEP") or step
    load = partial(Psi0Runtime, run_dir, step=step, geometry=geometry)
    return RuntimePlan(run_dir, _infer_checkpoint_hz(run_dir), load, geometry.render_size)


def _infer_checkpoint_hz(model_dir: Path) -> float:
    fps = run_fps(model_dir, "psi0")
    if fps is not None:
        return float(fps)
    path = model_dir / "run_config.json"
    if path.is_file():
        try:
            data = read_record(path)["data"]
            roots = [Path(data["root_dir"]) / name for name in data["train_repo_ids"]]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Cannot determine training fps from {path}") from error
        return float(dataset_fps(*roots))
    raise ValueError(f"Cannot determine training fps for Psi0 checkpoint {model_dir}")


def main(argv: list[str] | None = None) -> int:
    return run_isaac(__spec__.name, argv)


if __name__ == "__main__":
    raise SystemExit(main())
