"""Evaluate a GR00T N1.7 checkpoint through Behavior-Humanoid's own evaluator.

Configuration upstream's ``parse_args`` cannot know about arrives by environment variable,
so this stays argv-compatible with the real evaluator:

    GR00T_EXEC_HORIZON    actions executed per forward pass (default: 20, NVIDIA's SONIC deployment)
    GR00T_EMBODIMENT_TAG  embodiment to load (default: NEW_EMBODIMENT)

Everything else -- ``--checkpoint``, ``--n-tries``, ``--out`` -- is
upstream's, and is parsed by upstream.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ...rollout.embodiment import ACTION_WIDTH, require_default
from ...training.rate import dataset_fps, run_fps
from .._inference import rollout_steps
from .._eval_shim import ChunkQueueRuntime, RuntimePlan, run_isaac
from .train_adapter import MODALITY_ACTION_RANGES, TrainingConfig, processor_dir
from ._offline import _skip_offline_mistral_probe

#: The order the model's four action groups concatenate into our 80-D vector.
#: ``gr00t_modality.ACTION_KEYS`` must match, and a test asserts that it does
#: (it cannot import this, because launch_finetune.py imports it as a top-level module).
ACTION_KEYS = tuple(MODALITY_ACTION_RANGES)


def gr00t_checkpoint_dir(checkpoint: Path) -> tuple[Path, str]:
    """Split a GR00T checkpoint path into the directory to load and its step label.

    Training writes ``<output_dir>/<experiment_name>/`` holding the final weights plus
    ``processor/``, and ``checkpoint-<step>/`` subdirectories that are each self-contained.
    ``Gr00tPolicy`` accepts either, so both are accepted here:

    * a ``checkpoint-<step>`` directory -- used as given;
    * a run directory -- used as given when it holds final weights, since those ARE the
      end-of-training model, and otherwise falling back to its newest ``checkpoint-<step>``,
      which is what a run killed before its final save leaves behind.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_dir():
        raise ValueError(f"{checkpoint} is not a directory")
    layout = TrainingConfig.CHECKPOINTS
    if checkpoint.name.startswith(layout.prefix):
        return checkpoint, checkpoint.name.removeprefix(layout.prefix)
    if (checkpoint / "config.json").is_file() and any(checkpoint.glob("model*.safetensors")):
        return checkpoint, "final"
    newest = layout.latest_dir(checkpoint)
    if newest is None:
        raise ValueError(
            f"{checkpoint} is neither a checkpoint-<step> directory, nor a run directory "
            "with final weights, nor one containing checkpoint-* -- point --checkpoint at "
            "any of those"
        )
    return newest, newest.name.removeprefix(layout.prefix)


class Gr00tRuntime(ChunkQueueRuntime):
    """GR00T in-process, behind the interface the trial loop actually depends on.

    * **Image geometry matches.** GR00T trained on the same 224x224 left view the LeRobot
      recipes did, so upstream's render is used unchanged and nothing is resampled twice.

    * **The horizon comes from the checkpoint.** ``G1_SONIC_ACTION_HORIZON`` is a
      *training* knob: ``Gr00tPolicy`` reads its modality configs from the checkpoint's own
      processor, not from ``MODALITY_CONFIGS``, so the horizon baked in at training time is
      the one that runs. Reading it back here rather than trusting the env var is what
      makes a checkpoint self-describing.
    """

    backend = "gr00t"

    def __init__(self, model_dir: Path, device: str) -> None:
        import torch

        self.torch = torch
        model_dir, self.step = gr00t_checkpoint_dir(Path(model_dir))
        super().__init__()
        self.model_dir = model_dir

        # Not load-bearing today: Gr00tPolicy takes its modality configs from the
        # checkpoint's processor, so MODALITY_CONFIGS is not consulted at inference. It is
        # imported anyway because registration is idempotent and costs nothing, and its
        # ABSENCE would be an obscure failure if a future release did start consulting it.
        from .modality import gr00t_modality  # noqa: F401

        _skip_offline_mistral_probe()
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        tag = os.environ.get("GR00T_EMBODIMENT_TAG", "NEW_EMBODIMENT")
        self.policy = Gr00tPolicy(embodiment_tag=tag, model_path=str(model_dir), device=device)

        configs = (
            self.policy.get_modality_config()
            if hasattr(self.policy, "get_modality_config")
            else self.policy.modality_configs
        )
        self.action_horizon = len(configs["action"].delta_indices)
        self.language_key = configs["language"].modality_keys[0]
        self.video_key = configs["video"].modality_keys[0]
        # Every view the checkpoint was trained on, as the evaluator's observation keys:
        # modality.json names a view after observation.images.<view> (convert.py).
        self.video_keys = list(configs["video"].modality_keys)
        self.image_keys = tuple(f"observation.images.{view}" for view in self.video_keys)
        self.state_key = configs["state"].modality_keys[0]
        action_keys = tuple(configs["action"].modality_keys)
        if action_keys != ACTION_KEYS:
            raise ValueError(f"{model_dir} predicts action groups {list(action_keys)}, expected {list(ACTION_KEYS)}")

        self.exec_horizon = rollout_steps("gr00t", self.action_horizon)

    @property
    def description(self) -> str:
        return (
            f"gr00t {self.model_dir.name} (Tp={self.action_horizon}, "
            f"Ta={self.exec_horizon})"
        )

    def _predict_chunk(
        self, image: np.ndarray | dict[str, np.ndarray], state: np.ndarray
    ) -> list[np.ndarray]:
        """One forward pass returns a list of 80-D action rows.

        The nested observation and its exact shapes are what ``check_observation``
        asserts: video ``(B, T, H, W, C)`` uint8, state ``(B, T, D)`` float32, language a
        list of lists of str. ``T`` is ``len(delta_indices)``, which is 1 for both video
        and state in this embodiment, hence the two leading axes.
        """
        images = image if isinstance(image, dict) else {self.image_keys[0]: image}
        if sorted(images) != sorted(self.image_keys):
            raise ValueError(f"checkpoint views {list(self.image_keys)} != supplied {sorted(images)}")
        video = {}
        for view, key in zip(self.video_keys, self.image_keys):
            frame = np.ascontiguousarray(np.asarray(images[key], dtype=np.uint8))
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"expected an (H, W, 3) RGB frame for {key}, got {frame.shape}")
            video[view] = frame[None, None]
        observation = {
            "video": video,
            "state": {self.state_key: np.asarray(state, dtype=np.float32).reshape(1, 1, -1)},
            "language": {self.language_key: [[self.prompt]]},
        }
        action, _info = self.policy.get_action(observation)
        # The SONIC decoder expects the latent, left hand, right hand and neck in this order.
        chunk = np.concatenate(
            [np.asarray(action[key][0], dtype=np.float32) for key in ACTION_KEYS], axis=-1
        )
        if chunk.ndim != 2 or chunk.shape[1] != ACTION_WIDTH:
            raise ValueError(f"gr00t produced a chunk of shape {chunk.shape}, expected (T, {ACTION_WIDTH})")
        return [np.asarray(row, dtype=np.float32) for row in chunk[: self.exec_horizon]]


def _gr00t_resolve_checkpoint_dir(checkpoint: Any) -> Path:
    """Stand-in for the LeRobot four-file acceptance rule.

    Upstream's version requires config.json / model.safetensors /
    policy_{pre,post}processor.json. GR00T writes an HF-Trainer checkpoint instead, so what
    gets validated here is what ``Gr00tPolicy`` actually reads.
    """
    model_dir, _step = gr00t_checkpoint_dir(Path(checkpoint))
    if not (model_dir / "config.json").is_file():
        raise ValueError(f"{model_dir} has no config.json; AutoModel.from_pretrained reads it")
    if not (processor_dir(model_dir) / "processor_config.json").is_file():
        raise ValueError(
            f"{model_dir} has no processor_config.json, and no processor/ holding one. "
            "Gr00tPolicy loads the processor from one of those two, and the modality "
            "configs -- including the action horizon -- come from it."
        )
    return model_dir


def _infer_checkpoint_hz(model_dir: Path) -> float:
    fps = run_fps(model_dir, "gr00t")
    if fps is not None:
        return float(fps)
    # GR00T saves the resolved training config with its final and step checkpoints.
    import yaml

    for root in (model_dir, model_dir.parent):
        path = root / "experiment_cfg/conf.yaml"
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text())["data"]
                roots = [Path(p) for entry in data["datasets"] for p in entry["dataset_paths"]]
            except (KeyError, TypeError, yaml.YAMLError) as error:
                raise ValueError(f"Cannot determine training fps from {path}") from error
            return float(dataset_fps(*roots))
    raise ValueError(f"Cannot determine training fps for GR00T checkpoint {model_dir}")


def runtime_factory(checkpoint: Path) -> RuntimePlan:
    require_default("gr00t")
    model_dir = _gr00t_resolve_checkpoint_dir(checkpoint)
    return RuntimePlan(model_dir, _infer_checkpoint_hz(model_dir), partial(Gr00tRuntime, model_dir))


def main(argv: list[str] | None = None) -> int:
    return run_isaac(__spec__.name, argv)


if __name__ == "__main__":
    raise SystemExit(main())
