"""Own the isolated XR-1 server lifetime around a standard evaluator command."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from ...rollout.runtime import stop_processes
from ...paths import SRC_ROOT
from .train_adapter import checkpoint_dir, xr1_python, xr1_root


def run(command):
    from ...serving.client import RemotePolicyClient

    checkpoint = checkpoint_dir(Path(os.environ["CHECKPOINT"]))
    output = Path(os.environ["OUT_DIR"])
    timeout = float(os.environ.get("XR1_STARTUP_TIMEOUT_S", "600"))
    if timeout <= 0:
        raise ValueError("XR1_STARTUP_TIMEOUT_S must be positive")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bhp-xr1-") as temporary:
        endpoint = f"ipc://{temporary}/policy.sock"
        ready = Path(temporary) / "ready"
        env = dict(os.environ, XR1_ENDPOINT=endpoint)
        server_env = dict(
            env,
            PYTHONPATH=os.pathsep.join(
                (
                    str(SRC_ROOT),
                    str(xr1_root() / "xr1"),
                    env.get("PYTHONPATH", ""),
                )
            ),
        )
        server_env["HF_HUB_OFFLINE"] = "1"
        server_cmd = [
            str(xr1_python()),
            "-m",
            "behavior_humanoid_policy.serving.server",
            "--backend",
            "xr1",
            "--model-path",
            str(checkpoint),
            "--endpoint",
            endpoint,
            "--device",
            env.get("XR1_SERVER_DEVICE", "cuda:0"),
            "--ready-file",
            str(ready),
        ]
        processes = []

        def interrupted(signum, _frame):
            raise SystemExit(128 + signum)

        handlers = {
            sig: signal.signal(sig, interrupted)
            for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)
        }
        try:
            with (output / "xr1-server.log").open("w") as log:
                server = subprocess.Popen(
                    server_cmd,
                    env=server_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                processes.append(server)
                deadline = time.monotonic() + timeout
                while not ready.is_file():
                    if server.poll() is not None:
                        raise RuntimeError(
                            f"XR1 server exited ({server.returncode}); see {output / 'xr1-server.log'}"
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"XR1 server startup exceeded {timeout}s")
                    time.sleep(0.25)
                client = RemotePolicyClient(endpoint, timeout_s=10)
                try:
                    if client.ping().get("backend") != "xr1":
                        raise ValueError("XR1 server handshake failed")
                finally:
                    client.close()
                evaluator = subprocess.Popen(command, env=env)
                processes.append(evaluator)
                while evaluator.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError("XR1 server exited during rollout")
                    time.sleep(0.25)
                return evaluator.returncode if evaluator.returncode >= 0 else 128 - evaluator.returncode
        finally:
            stop_processes(reversed(processes))
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def main():
    command = sys.argv[1:]
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("pass the evaluator command after --")
    return run(command)


if __name__ == "__main__":
    raise SystemExit(main())
