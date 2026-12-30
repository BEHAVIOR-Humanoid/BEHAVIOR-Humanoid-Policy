"""Environment, logging and child lifetime for a simulation rollout."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

from ..checkpoint.run_layout import RESUME_FILE
from ..paths import conda_python
from ..policy._inference import STEP_OPTIONS, rollout_steps


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with tmp.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    tmp.replace(path)


def _save_status(env, status):
    target = env.get("BHP_STATUS_DIR") or status["out_dir"]
    if not target:
        return
    requested = Path(target).expanduser()
    # mkdir on rejected/../reports would also create the rejected output.
    directory = Path(os.path.abspath(requested))
    path = directory / "status.json"
    parents = {*path.parents, requested, *requested.parents}
    if path.is_symlink() or any(p.is_symlink() for p in parents):
        raise OSError(f"refusing to write status through a symlink: {path}")
    # An explicit status sink can report failures before we accept the output.
    if not status["out_dir"] and env.get("OUT_DIR"):
        # realpath keeps the unresolved suffix of a loop. Path.resolve can raise
        # on that same rejected output before we report to an unrelated directory.
        rejected = os.path.realpath(Path(env["OUT_DIR"]).expanduser())
        if path.resolve().is_relative_to(rejected):
            return
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(path, dict(status, finished_at=_now()))


@contextmanager
def job(env, *, preview):
    status = {key.lower(): env.get(key) or None for key in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "BHP_JOB")}
    status.update(schema=1, kind="rollout", started_at=_now(), dry_run=env.get("BHP_DRY_RUN") == "1",
                  host=socket.gethostname().split(".")[0], out_dir=None, exit_code=1)

    interrupted = False

    def interrupt(sig, frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise SystemExit(128 + sig)

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    try:
        yield status
    except SystemExit as exc:
        status["exit_code"] = exc.code
        raise
    except (ValueError, OSError):
        status["exit_code"] = 2
        raise
    finally:
        for sig, old in handlers.items():
            signal.signal(sig, old)
        if not preview:
            try:
                _save_status(env, status)
            except (OSError, RuntimeError) as exc:
                print(f"warning: cannot write status.json: {exc}", file=sys.stderr)


def _executable(path, name):
    path = Path(path).expanduser().absolute()  # preserve the venv symlink
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"{name} is not executable: {path}")
    return str(path)


def prepare_model(env, *, slurm):
    root = Path(env["BHP_REPO_ROOT"])
    if not env.get("HOME"):
        if env.get("CLUSTER_HOME") and Path(env["CLUSTER_HOME"]).is_dir():
            env["HOME"] = env["CLUSTER_HOME"]
        else:
            raise ValueError("Set HOME or point CLUSTER_HOME at an existing directory")
    backend = env["POLICY_BACKEND"]
    if backend == "xr1":
        model_root = Path(env.get("XR1_ROOT") or root.parent / "Xiaomi-Robotics-1").expanduser().resolve()
        env["XR1_ROOT"] = str(model_root)
        env["XR1_PYTHON"] = _executable(env.get("XR1_PYTHON") or model_root / ".venv/bin/python", "XR1_PYTHON")
    if backend == "dreamzero":
        from ..policy.dreamzero.train_adapter import dreamzero_python, dreamzero_root
        env["DREAMZERO_ROOT"] = str(dreamzero_root(env).resolve())
        env["DREAMZERO_PYTHON"] = _executable(dreamzero_python(env), "DREAMZERO_PYTHON")
        # Hydra/LoRA metadata requires PyYAML from the model interpreter.
        model = dict(env, PYTHONDONTWRITEBYTECODE="1")
        add_source(model)
        check = subprocess.run([env["DREAMZERO_PYTHON"], "-", env["CHECKPOINT"]], env=model,
                               input="import sys\nfrom pathlib import Path\n"
                                     "from behavior_humanoid_policy.policy.dreamzero.checkpoint import rollout_base\n"
                                     "rollout_base(Path(sys.argv[1]))\n",
                               text=True, capture_output=True)
        if check.returncode:
            reason = (check.stderr or check.stdout).strip().splitlines()
            raise ValueError(f"DreamZero base check failed: {reason[-1] if reason else check.returncode}")
    if backend in ("xr1", "dreamzero", "psi0", "gr00t"):
        home = env.get(backend.upper() + "_HOME")
        if not home and env.get("DATA_ROOT"):
            home = Path(env["DATA_ROOT"]) / f"{backend}_home"
        if not home and not slurm and backend in ("xr1", "dreamzero", "psi0"):
            home = root / "checkpoints" / backend
        if home:
            if backend == "xr1":
                env["XR1_HOME"] = str(home)
            env["CACHE_ROOT"] = env.get("CACHE_ROOT") or str(Path(home) / "cache")
        elif slurm and (backend == "xr1" or not env.get("CACHE_ROOT")):
            raise ValueError(f"DATA_ROOT is required for {backend}. Set DATA_ROOT to the shared data root")
    if not slurm and not (env.get("DATA_ROOT") or env.get("CACHE_ROOT")):
        env["CACHE_ROOT"] = env.get("XDG_CACHE_HOME") or str(Path(env.get("CLUSTER_HOME") or env["HOME"]) / ".cache")


def _isaac(env, status, preview):
    name = env.get("ISAAC_CONDA_ENV") or env.get("BH_CONDA_ENV") or "bh"
    python = env.get("ISAAC_PYTHON") or conda_python(name, env)
    env["ISAAC_PYTHON"] = status["isaac_python"] = _executable(
        python, "Isaac interpreter (set ISAAC_PYTHON to the full bh Python or choose ISAAC_CONDA_ENV)")
    home = Path(env.get("ISAAC_HOME") or Path(env["XDG_CACHE_HOME"]).parent).resolve()
    if not preview:
        home.mkdir(exist_ok=True, parents=True)
        if not os.access(home, os.W_OK):
            raise ValueError(f"Isaac HOME is not writable: {home}")
    env["HOME"] = status["isaac_home"] = str(home)
    env["OMNI_KIT_ACCEPT_EULA"] = env.get("OMNI_KIT_ACCEPT_EULA") or "YES"
    env["BHP_RENDER_PYTHONPATH"] = env.get("PYTHONPATH", "")


def add_source(env):
    src = str(Path(env["BHP_REPO_ROOT"]) / "src")
    if env.get("PYTHONPATH", "").split(os.pathsep)[0] != src:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")]))


def prepare(env, status, *, slurm, preview):
    root = Path(env["BHP_REPO_ROOT"])
    dry = status["dry_run"]
    if env.get("EVAL_PYTHON"):
        backend = env["POLICY_BACKEND"]
        hint = "EVAL_PYTHON"
        if backend in ("gr00t", "psi0"):
            hint += f" (set {backend.upper()}_PYTHON or run scripts/setup_env.sh --policy {backend})"
        env["EVAL_PYTHON"] = status["eval_python"] = _executable(env["EVAL_PYTHON"], hint)
    # Only Bash needs to know how to activate Conda and the cluster's cache layout.
    setup = ["bash", str(root / "scripts/rollout_env.sh"), "preview" if preview else "run"]
    if slurm and env.get("SLURM_JOB_ID") and not dry and env.get("BHP_ISOLATED_RUNTIME") != "1":
        env["BHP_RUN_ROOT"] = f"{env['OUT_DIR']}/runtime-{env['SLURM_JOB_ID']}-{env.get('SLURM_RESTART_COUNT') or '0'}"
        setup = ["bash", str(root / "scripts/rollout_isolated_job.sh"), *setup]
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    result = subprocess.run(setup, env=env, stdout=subprocess.PIPE)
    messages, separator, exported = result.stdout.partition(b"\0")
    if result.returncode:
        sys.stdout.buffer.write(messages)
        raise SystemExit(result.returncode)
    if not separator:
        raise ValueError("rollout_env.sh returned no environment. Check BHP_REPO_ROOT")
    sys.stdout.buffer.write(messages)
    env.clear()
    env.update(os.fsdecode(pair).split("=", 1) for pair in exported.split(b"\0") if pair)
    if not env.get("EVAL_PYTHON"):
        status.update(conda_env=env["EVAL_CONDA_ENV"], conda_sh=env["CONDA_SH"])
        python = shutil.which("python", path=env["PATH"])
        if not python:
            raise ValueError(f"No python on PATH after activating {env['EVAL_CONDA_ENV']}. Set EVAL_PYTHON.")
        env["EVAL_PYTHON"] = status["eval_python"] = python

    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS=env.get("SLURM_CPUS_PER_TASK") or "8",
               HF_HUB_OFFLINE=env.get("HF_HUB_OFFLINE") or "1", MUJOCO_GL=env["RENDER_BACKEND"])
    vendor = env["EGL_VENDOR_DIR"] = env.get("EGL_VENDOR_DIR") or "/usr/share/glvnd/egl_vendor.d"
    env["__EGL_VENDOR_LIBRARY_DIRS"] = env.get("__EGL_VENDOR_LIBRARY_DIRS") or vendor
    env["LD_LIBRARY_PATH"] = f"{env.get('CONDA_PREFIX', '')}/lib:{env.get('LD_LIBRARY_PATH', '')}"
    if env["MUJOCO_GL"] == "osmesa":
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
    else:
        # Never turn SLURM_STEP_GPUS into an EGL device index.
        icd = env.get("NVIDIA_ICD") or f"{vendor}/10_nvidia.json"
        if Path(icd).is_file():
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = env.get("__EGL_VENDOR_LIBRARY_FILENAMES") or icd
    status.update(hf_home=env["HF_HOME"], physics_solver=env["BH_PHYSICS_SOLVER"], renderer=env["RENDERER"],
                  render_backend=env["RENDER_BACKEND"], embodiment=env["ROLLOUT_EMBODIMENT"],
                  mujoco_egl_device_id=env.get("MUJOCO_EGL_DEVICE_ID") or None,
                  egl_vendor_icd=env.get("__EGL_VENDOR_LIBRARY_FILENAMES") or None)
    _isaac(env, status, preview)
    bh = env["BH_REPO_ROOT"]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [bh, f"{bh}/bhddl", env.get("PYTHONPATH")]))
    add_source(env)
    if dry:
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    else:
        try:
            devices = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                     env=env, capture_output=True, text=True).stdout.splitlines()
        except FileNotFoundError:
            devices = []
        env["GPU_COUNT"] = str(len(devices))


def probe(env, *args):
    result = subprocess.run([env["EVAL_PYTHON"], *args], env=env, cwd=env["BH_REPO_ROOT"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        reason = "\n".join(result.stdout.splitlines()[-5:])
        raise ValueError(f"cannot run evaluator probe with {env['EVAL_PYTHON']}\n{reason}")
    return result.stdout


def _descendants(pid, stack):
    """Pin Linux descendants before their parent can exit and orphan them."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return
    for children in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            for child in children.read_text().split():
                try:
                    fd = os.pidfd_open(int(child))
                    stack.callback(os.close, fd)
                    if child in children.read_text().split():
                        yield fd
                        yield from _descendants(child, stack)
                except ProcessLookupError:
                    continue
        except OSError:
            # The task exited or procfs is restricted.
            continue


def stop_processes(processes):
    """Keep the caller's group for group signals. Never signal that group ourselves."""
    live = [p for p in processes if p.poll() is None]
    if not live:
        return
    with ExitStack() as stack:
        descendants = {fd for p in live for fd in _descendants(p.pid, stack)}
        poller = select.poll()
        for fd in descendants:
            poller.register(fd, select.POLLIN)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for fd in descendants:
                try:
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    pass
            for process in live:
                process.send_signal(sig)
            if sig == signal.SIGTERM:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    for fd, _ in poller.poll(0):
                        poller.unregister(fd)
                        descendants.remove(fd)
                    if not descendants and all(p.poll() is not None for p in live):
                        return
                    time.sleep(0.05)
        for process in live:
            process.wait()


@contextmanager
def _child(command, env, stdout):
    process = subprocess.Popen(command, cwd=env["BH_REPO_ROOT"], env=env,
                               stdout=stdout, stderr=subprocess.STDOUT)
    try:
        yield process
    finally:
        stop_processes([process])
        if process.stdout:
            process.stdout.close()


def _dreamzero(env, status, stack):
    root = env["DREAMZERO_ROOT"]
    pythonpath = f"{env['BHP_REPO_ROOT']}/src:{root}/src/dreamzero:{root}/src:{env['PYTHONPATH']}"
    env["DREAMZERO_ACTION_STEPS"] = str(rollout_steps("dreamzero", 32, env=env))
    env["DREAMZERO_TIMEOUT_S"] = env.get("DREAMZERO_TIMEOUT_S") or "120"
    scratch = Path(env.get("TMPDIR") or "/tmp")
    if status["dry_run"]:
        scratch /= "bhp-dz-preview"
    else:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="bhp-dz-", dir=scratch)))
    sock = Path(env.get("DREAMZERO_SOCKET") or scratch / "dz.sock").absolute()
    dist = Path(env.get("DREAMZERO_DIST_FILE") or scratch / "dz-dist").absolute()
    ready = scratch / "ready"
    paths = (sock, dist, ready)
    if len(set(paths)) < 3 or any(os.path.lexists(p) for p in paths):
        raise ValueError("DreamZero requires unused socket, distributed and ready paths")
    env["DREAMZERO_ENDPOINT"] = status["dreamzero_endpoint"] = f"ipc://{sock}"
    env["DREAMZERO_DIST_FILE"] = str(dist)
    status["dreamzero_action_steps"] = env["DREAMZERO_ACTION_STEPS"]
    command = [env["DREAMZERO_PYTHON"], "-m", "behavior_humanoid_policy.serving.server",
               "--backend", "dreamzero", "--model-path", env["CHECKPOINT"], "--endpoint", env["DREAMZERO_ENDPOINT"],
               "--device", env["DREAMZERO_SERVER_DEVICE"], "--ready-file", str(ready)]
    from ..policy.dreamzero.train_adapter import model_env
    return command, model_env(dict(env, PYTHONPATH=pythonpath)), paths


@contextmanager
def _server(command, env, paths, status):
    log = Path(env["OUT_DIR"]) / "dreamzero-server.log"
    sock, _, ready = paths
    if any(os.path.lexists(path) for path in paths):
        raise ValueError("DreamZero runtime path already exists")
    try:
        with log.open("ab") as output, _child(command, env, output) as server:
            status["dreamzero_server_pid"] = str(server.pid)
            deadline = time.monotonic() + 2400
            while ready.is_symlink() or not ready.is_file():
                if server.poll() is not None:
                    raise ValueError(f"DreamZero inference server exited before becoming ready. See {log}")
                if time.monotonic() >= deadline:
                    raise ValueError("DreamZero inference server did not become ready within 2400 seconds")
                time.sleep(0.2)
            yield
    finally:
        # The socket and dist file can be user-supplied. Never unlink arbitrary regular files.
        if sock.is_socket() and not sock.is_symlink():
            sock.unlink(missing_ok=True)


def _report(env, status, cmd, server):
    fields = dict(env, HOSTNAME=status["host"], CONDA_ENV=status.get("conda_env"),
                  EGL_VENDOR_ICD=env.get("__EGL_VENDOR_LIBRARY_FILENAMES") or env["__EGL_VENDOR_LIBRARY_DIRS"],
                  SLURM_STEP_GPUS=env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS"))
    keys = """SLURM_JOB_ID BHP_JOB HOSTNAME GPU_COUNT BH_REPO_ROOT CONDA_ENV EVAL_PYTHON CHECKPOINT CHECKPOINT_STEP
              ACTIVITY BHDDL_PROBLEM OUT_DIR N_TRIES ROLLOUT_WORKERS MAX_TICKS SEED BODY_CONTROL
              POLICY_DEVICE VIDEO VIDEO_FPS RENDER_BACKEND BH_PHYSICS_SOLVER BHP_SETTLE_RENDER_TICKS
              RENDERER ROLLOUT_EMBODIMENT ISAAC_PYTHON DREAMZERO_PYTHON DREAMZERO_ENDPOINT
              DREAMZERO_SERVER_DEVICE DREAMZERO_TEXT_ENCODER_DEVICE
              MUJOCO_GL MUJOCO_EGL_DEVICE_ID EGL_VENDOR_ICD CUDA_VISIBLE_DEVICES SLURM_STEP_GPUS"""
    lines = [f"{key}={fields.get(key) or '<unset>'}" for key in keys.split()
             if key != "BHDDL_PROBLEM" or env[key] != "0"]
    if env.get("BHP_CUSTOM_FACTORY"):
        lines.append(f"BHP_CUSTOM_FACTORY={env['BHP_CUSTOM_FACTORY']}")
    for settings in STEP_OPTIONS.values():
        lines.extend(f"{key}={env[key]}" for key in settings.values() if env.get(key))
    lines.append(f"COMMAND={shlex.join(cmd)}")
    if server:
        command, model, _ = server
        pythonpath = model["PYTHONPATH"]
        exports = [f"{key}={model[key]}" for key in (
            "DREAMZERO_DIST_FILE", "HF_HUB_OFFLINE", "HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME")]
        lines.append("SERVER_COMMAND=" + shlex.join(["env", f"PYTHONPATH={pythonpath}", *exports, *command]))
    lines.append(f"RESUME={env['RESUME']}")
    if status["dry_run"]:
        lines.append("BHP_DRY_RUN=1: no rollout started.")
    return "\n".join(lines) + "\n"


def _results(out, status):
    metrics = out / "metrics.json"
    if not metrics.is_file():
        print(f"SUCCESS_RATE=<no {metrics}>", file=sys.stderr)
        return
    status["metrics"] = str(metrics)
    try:
        values = json.loads(metrics.read_text())["aggregate"]
        rate, crashed = float(values["success_rate"]), int(values.get("crashed", 0))
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        print(f"SUCCESS_RATE=<unparseable {metrics}>", file=sys.stderr)
        return
    status.update(success_rate=round(rate, 6), crashed=crashed)
    print(f"SUCCESS_RATE={rate:.6f} (crashed trials are not counted)")
    if crashed:
        print(f"CRASHED={crashed}: rerun with RESUME=1 OUT_DIR={out}")


def execute(cmd, env, out, status, *, preview):
    with ExitStack() as stack:
        server = _dreamzero(env, status, stack) if env["POLICY_BACKEND"] == "dreamzero" else None
        report = _report(env, status, cmd, server)
        print(report, end="", flush=True)
        if preview:
            return 0
        log = stack.enter_context(open(
            out / "rollout.log", "ab", opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        ))
        info = os.fstat(log.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("rollout.log must be a regular file without hard links")
        if env["RESUME"] != "1":
            log.truncate(0)
        log.write(report.encode())
        log.flush()
        if status["dry_run"]:
            return 0
        marker = out / RESUME_FILE
        if env["RESUME"] == "1":
            intent = {"--n-tries": env["N_TRIES"], "--seed": env["SEED"],
                      "--checkpoint": env["CHECKPOINT"], "--bhddl-activity": env["ACTIVITY"]}
            if env["BHDDL_PROBLEM"] != "0":
                intent["--bhddl-problem"] = env["BHDDL_PROBLEM"]
            _write_json(marker, intent)
        else:
            marker.unlink(missing_ok=True)
        if server:
            command, model, paths = server
            stack.enter_context(_server(command, model, paths, status))
        process = stack.enter_context(_child(cmd, env, subprocess.PIPE))
        while data := process.stdout.read1(65536):
            log.write(data)
            log.flush()
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        code = process.wait()
        if code:
            return code if code > 0 else 128 - code
    _results(out, status)
    print(f"Rollout finished: {out}")
    return 0
