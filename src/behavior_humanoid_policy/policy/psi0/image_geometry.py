"""Resolve Psi0 preprocessing from saved training configuration without loading a model."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


def _size(value: Any, field: str) -> int | tuple[int, int]:
    if type(value) is int and value > 0:
        return value
    if isinstance(value, (list, tuple)) and len(value) in (1, 2):
        if not all(type(v) is int and v > 0 for v in value):
            raise ValueError(f"Invalid Psi0 {field} size: {value!r}")
        return value[0] if len(value) == 1 else tuple(value)
    raise ValueError(f"Missing or invalid Psi0 {field} size: {value!r}")


@dataclass(frozen=True)
class ImageGeometry:
    resize: int | tuple[int, int]
    crop: int | tuple[int, int]

    @property
    def render_size(self) -> tuple[int, int] | None:
        # A scalar Resize preserves aspect ratio. Do not pre-squash the camera
        # image in that case; let the checkpoint's actual transform handle it.
        return self.resize if isinstance(self.resize, tuple) else None

    @property
    def model_size(self) -> tuple[int, int]:
        return self.crop if isinstance(self.crop, tuple) else (self.crop, self.crop)


def from_model_transform(transform: Any) -> ImageGeometry:
    if isinstance(transform, dict):
        if transform.get('adaptive_resize', False):
            raise ValueError('Psi0 synchronous rollout does not support adaptive_resize')
        resize = (transform.get('resize') or {}).get('size')
        crop = (transform.get('center_crop') or {}).get('size')
    else:
        if getattr(transform, 'adaptive_resize', False):
            raise ValueError('Psi0 synchronous rollout does not support adaptive_resize')
        resize = getattr(getattr(transform, 'resize', None), 'size', None)
        crop = getattr(getattr(transform, 'center_crop', None), 'size', None)
    return ImageGeometry(_size(resize, 'resize'), _size(crop, 'center_crop'))


def checkpoint_geometry(run_dir: Path) -> ImageGeometry:
    path = Path(run_dir) / 'run_config.json'
    try:
        config = json.loads(path.read_text())
        transform = config['data']['transform']['model']
        return from_model_transform(transform)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f'{path}: cannot establish saved Psi0 resize/center-crop geometry; '
            'restore the checkpoint training configuration rather than guessing a size'
        ) from error
