"""Synchronous REQ client for the local policy inference process."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import zmq

from .protocol import PROTOCOL_VERSION, decode, encode


class RemotePolicyError(RuntimeError):
    pass


class RemotePolicyClient:
    def __init__(self, endpoint: str, *, timeout_s: float | None = None,
                 action_shape: tuple[int, int] = (32, 80)) -> None:
        self.action_shape = tuple(action_shape)
        self.endpoint = endpoint
        timeout = os.environ.get("BHP_REMOTE_TIMEOUT_S", "120") if timeout_s is None else timeout_s
        self.timeout_ms = max(1, round(float(timeout) * 1000))
        self._context = zmq.Context()
        self._socket: Any = None
        self._closed = False
        self._connect()

    def _connect(self) -> None:
        if self._closed:
            raise RemotePolicyError("policy client is closed")
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        self._socket = socket

    def _close_socket(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None

    def request(self, command: str, **payload: Any) -> dict[str, Any]:
        if self._closed:
            raise RemotePolicyError("policy client is closed")
        message = {"version": PROTOCOL_VERSION, "command": command, **payload}
        try:
            self._socket.send(encode(message))
            response = decode(self._socket.recv())
        except zmq.Again as error:
            # A REQ socket cannot issue another request after a timeout. Recreate it for
            # the caller, but never retry inference: duplicate actions are unsafe.
            self._close_socket()
            self._connect()
            raise TimeoutError(f"policy server timed out after {self.timeout_ms / 1000:g}s") from error
        if response.get("version") != PROTOCOL_VERSION:
            raise RemotePolicyError(f"policy protocol mismatch: {response.get('version')!r}")
        if not response.get("ok"):
            raise RemotePolicyError(str(response.get("error") or "policy server failed"))
        return response

    def ping(self) -> dict[str, Any]:
        return self.request("ping")

    def reset(self) -> None:
        self.request("reset")

    def settle_target(self, proprio: dict[str, np.ndarray]) -> np.ndarray:
        """Request one body target for this warmup tick, independent of action chunks."""
        response = self.request("settle_target", proprio=proprio)
        try:
            target = np.asarray(response.get("target"))
        except (TypeError, ValueError, OverflowError) as error:
            raise RemotePolicyError("invalid settle_target response") from error
        if target.shape != (29,) or target.dtype.kind not in "iuf":
            raise RemotePolicyError(f"expected real settle_target (29,), got {target.shape} {target.dtype}")
        with np.errstate(over="ignore"):
            target = target.astype(np.float32, copy=False)
        if not np.isfinite(target).all():
            raise RemotePolicyError("settle_target must contain only finite float32 values")
        return target

    def act(self, image: np.ndarray | dict[str, np.ndarray], state: np.ndarray, prompt: str,
            *, proprio: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """``image`` is one array, or ``{observation key: array}`` for multi-camera backends."""
        extra = {} if proprio is None else {"proprio": proprio}
        response = self.request("act", image=image, state=state, prompt=prompt, **extra)
        action = np.asarray(response.get("action"), dtype=np.float32)
        if action.shape != self.action_shape or not np.isfinite(action).all():
            raise RemotePolicyError(f"policy server returned invalid action shape/content: {action.shape}")
        return action

    def close(self, *, shutdown: bool = False) -> None:
        if self._closed:
            return
        if shutdown and self._socket is not None:
            try:
                self.request("shutdown")
            except (OSError, RuntimeError, TimeoutError):
                pass
        self._close_socket()
        self._closed = True
        self._context.term()

    def __enter__(self) -> "RemotePolicyClient":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
