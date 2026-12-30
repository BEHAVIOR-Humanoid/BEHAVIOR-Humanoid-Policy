"""Run a dependency-isolated policy backend over a local ZMQ REP socket."""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import traceback

import zmq

from .protocol import PROTOCOL_VERSION, decode, encode


def serve(backend: object, endpoint: str, *, ready_file: Path | None = None) -> None:
    try:
        inspect.signature(backend.act).bind(None, None, None, proprio=None)
    except (TypeError, ValueError):
        accepts_proprio = False
    else:
        accepts_proprio = True

    settle_target = getattr(backend, "settle_target", None)
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    if endpoint.startswith("ipc://"):
        Path(endpoint.removeprefix("ipc://")).unlink(missing_ok=True)
    socket.bind(endpoint)
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    running = True
    try:
        while running:
            try:
                request = decode(socket.recv())
                if request.get("version") != PROTOCOL_VERSION:
                    raise ValueError(f"unsupported protocol version {request.get('version')!r}")
                command = request.get("command")
                payload: dict[str, object] = {"version": PROTOCOL_VERSION, "ok": True}
                if command == "ping":
                    payload.update(
                        backend=getattr(backend, "backend_name"),
                        image_shape=getattr(backend, "image_shape"),
                        # Per-camera image_shape; None = the single ego image.
                        image_keys=getattr(backend, "image_keys", None),
                        state_shape=getattr(backend, "state_shape"),
                        action_shape=getattr(backend, "action_shape"),
                        action_space=getattr(backend, "action_space", "sonic"),
                    )
                    if callable(settle_target):
                        payload["supports_settle_target"] = True
                elif command == "reset":
                    backend.reset()
                elif command == "settle_target" and callable(settle_target):
                    proprio = request.get("proprio")
                    if not isinstance(proprio, dict):
                        raise ValueError("settle_target requires a proprio dict")
                    payload["target"] = settle_target(proprio)
                elif command == "act":
                    kwargs = {}
                    if accepts_proprio and request.get("proprio") is not None:
                        kwargs["proprio"] = request["proprio"]
                    payload["action"] = backend.act(
                        request.get("image"), request.get("state"), request.get("prompt", ""), **kwargs
                    )
                elif command == "shutdown":
                    running = False
                else:
                    raise ValueError(f"unknown policy command {command!r}")
                reply = encode(payload)
            except Exception as error:  # keep server alive and return a useful remote error
                traceback.print_exc()
                reply = encode({
                    "version": PROTOCOL_VERSION,
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                })
            socket.send(reply)
    finally:
        if ready_file is not None:
            ready_file.unlink(missing_ok=True)
        try:
            backend.close()
        finally:
            socket.close(linger=0)
            context.term()
            if endpoint.startswith("ipc://"):
                Path(endpoint.removeprefix("ipc://")).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("dreamzero", "xr1"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args(argv)
    if args.backend == "dreamzero":
        from .backends.dreamzero_backend import DreamZeroBackend

        backend = DreamZeroBackend(args.model_path, device=args.device)
    elif args.backend == "xr1":
        from .backends.xr1_backend import Xr1Backend

        backend = Xr1Backend(args.model_path, device=args.device)
    serve(backend, args.endpoint, ready_file=args.ready_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
