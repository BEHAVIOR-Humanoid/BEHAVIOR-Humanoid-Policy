"""Small, versioned msgpack protocol for local policy inference."""

from __future__ import annotations

import io
from typing import Any

import msgpack
import numpy as np

PROTOCOL_VERSION = 1


def _default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        stream = io.BytesIO()
        np.save(stream, value, allow_pickle=False)
        return {"__ndarray__": stream.getvalue()}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot encode {type(value).__name__}")


def _object_hook(value: dict[str, Any]) -> Any:
    payload = value.get("__ndarray__")
    if payload is None or len(value) != 1:
        return value
    return np.load(io.BytesIO(payload), allow_pickle=False)


def encode(message: dict[str, Any]) -> bytes:
    return msgpack.packb(message, default=_default, use_bin_type=True)


def decode(payload: bytes) -> dict[str, Any]:
    value = msgpack.unpackb(payload, object_hook=_object_hook, raw=False)
    if not isinstance(value, dict):
        raise ValueError("policy message must be an object")
    return value
