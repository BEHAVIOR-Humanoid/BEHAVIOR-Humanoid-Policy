"""Run a single simulation rollout on this machine."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import shlex
import sys

from .rollout import runtime
from . import policy
from .checkpoint import run_layout
from ._yaml import load_yaml
from .checkpoint.selection import LEROBOT_REQUIRED
from .paths import REPO_ROOT
from .rollout.embodiment import DEFAULT_EMBODIMENT, EMBODIMENT_ENV, require_default
from .rollout.task_budgets import max_ticks_for
from .policy._inference import deploy_defaults, policy_steps, step_override
from .policy.gr00t import train_adapter as gr00t
from .policy.psi0 import train_adapter as psi0
from .policy.xr1 import train_adapter as xr1

NAMES = tuple(policy.TRAINING_CONFIGS)
BACKENDS = tuple(dict.fromkeys(map(policy.rollout_backend, NAMES)))

_CONFIG_TYPES = {
    "body_control": str, "embodiment": str, "render_backend": str,
    "activity": str, "device": str, "video": bool, "wrist": bool,
    "n_tries": int, "seed": int, "max_ticks": int, "workers": int,
    "video_fps": int, "bhddl_problem": int, "action_steps": int, "inference_steps": int,
}


def _config_options(path: Path, policy_name: str | None) -> dict:
    settings = load_yaml(path)
    if not isinstance(settings, dict):
        raise ValueError(f"{path}: expected a mapping of rollout options")
    if settings.pop("renderer", "isaac") != "isaac":
        raise ValueError(f"{path}: renderer must be isaac")
    options = {}
    if "policies" in settings:
        if not policy_name:
            raise ValueError(f"{path}: choose --policy to select deployment settings")
        settings = policy_steps(settings.pop("policies"), policy_name) | settings
    for key, value in settings.items():
        if key not in _CONFIG_TYPES:
            raise ValueError(f"{path}: unknown rollout option {key!r}")
        kind = _CONFIG_TYPES[key]
        if type(value) is not kind:
            raise ValueError(f"{path}: {key} expects {kind.__name__}")
        if key == "device" and not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*(?::[0-9]+)?", value):
            raise ValueError(f"{path}: expected a device name such as cpu or cuda:0")
        if key in ("action_steps", "inference_steps"):
            variable, text = step_override(policy_name, key, value)
            options[variable] = text
        else:
            env_key = {"device": "POLICY_DEVICE", "workers": "ROLLOUT_WORKERS",
                       "wrist": "BHP_ROLLOUT_WRIST", "embodiment": "ROLLOUT_EMBODIMENT"}.get(key, key.upper())
            options[env_key] = value
    return options


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bhp-infer", description=__doc__, allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
        epilog="CLI overrides YAML, then environment defaults. "
               "Rollouts use the training Python (Slurm activates bh_policy) and the full bh renderer. "
               "GR00T and Psi0 use their own training interpreters. Override with EVAL_PYTHON or "
               "EVAL_CONDA_ENV and ISAAC_PYTHON or ISAAC_CONDA_ENV. "
               "Pass additional evaluator arguments after --. Only run trusted factories.",
    )
    run = parser.add_argument_group("Common")
    selector = run.add_mutually_exclusive_group()
    selector.add_argument("--policy", metavar="NAME|MODULE:FACTORY",
                          help=f"{', '.join(sorted(NAMES))}, lerobot (auto), or a custom SONIC policy")
    selector.add_argument("--controller", metavar="MODULE:FACTORY", help="Custom joint targets without SONIC")
    run.add_argument("--checkpoint", dest="CHECKPOINT", metavar="DIR",
                     help="Checkpoint directory (optional for custom factories with --out)")
    run.add_argument("--activity", dest="ACTIVITY", help="BHDDL activity name")
    run.add_argument("--out", dest="OUT_DIR", help="Output directory, or the run to resume")
    run.add_argument("--n-tries", dest="N_TRIES", help="Trial count")
    options = parser.add_argument_group("Advanced")
    options.add_argument("--seed", dest="SEED", help="First trial seed")
    options.add_argument("--max-ticks", dest="MAX_TICKS",
                         help="Trial budget in control ticks (default: 5x the task's mean teleop duration)")
    options.add_argument("--workers", dest="ROLLOUT_WORKERS", help="Concurrent trials on this GPU (default: 1)")
    options.add_argument("--device", dest="POLICY_DEVICE", help="Policy device (cuda:0)")
    options.add_argument("--video", dest="VIDEO", action=argparse.BooleanOptionalAction, help="Record trial videos")
    options.add_argument("--resume", dest="RESUME", action=argparse.BooleanOptionalAction,
                         help="Retry crashed or missing trials")
    options.add_argument("--dry-run", dest="BHP_DRY_RUN", action=argparse.BooleanOptionalAction,
                         help="Validate and print the command without running the rollout")
    options.add_argument("--config", type=Path, metavar="PATH", help="YAML rollout options (see docs/rollout.md)")
    options.add_argument("--bhddl-problem", dest="BHDDL_PROBLEM", help="BHDDL problem number (default: 0)")
    return parser


def _select(env, options, *, slurm):
    # Slurm forwards the submitter's environment. Only an explicit selector can load a factory.
    env.pop("BHP_CUSTOM_FACTORY", None)
    name = options.get("policy")
    controller = options.get("controller")
    if controller or (name and ":" in name):
        factory = controller or name
        module, _, attr = factory.partition(":")
        if not attr.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
            raise ValueError(f"expected module:factory, got {factory!r}")
        space = "joint" if controller else "sonic"
        if options.get("BODY_CONTROL", space) != space or options.get("BHP_ROLLOUT_WRIST") is False:
            raise ValueError(f"custom {space} rollout requires body_control: {space} and wrist cameras")
        env.update(POLICY_BACKEND="custom", BHP_CUSTOM_FACTORY=factory, BODY_CONTROL=space, BHP_ROLLOUT_WRIST="1")
        return None
    if name and name != "lerobot":
        env["POLICY_BACKEND"] = policy.rollout_backend(name)
        return name
    backend = name or env.get("POLICY_BACKEND") or ("lerobot" if slurm else None)
    if not backend:
        raise ValueError("choose --policy or --controller")
    if backend not in BACKENDS:
        choices = ", ".join(BACKENDS[:-1]) + " or " + BACKENDS[-1]
        raise ValueError(f"POLICY_BACKEND must be {choices}, got {backend!r}")
    env["POLICY_BACKEND"] = backend
    return None


def _inputs(env, options, flags, tail, *, slurm):
    seen = set()
    for token in flags:
        flag = token.partition("=")[0]
        if flag.startswith("--"):
            key = flag.removeprefix("--no-").removeprefix("--")
            if key in seen:
                raise ValueError(f"repeated option {flag}")
            seen.add(key)

    if any(value == "" for value in options.values()):
        raise ValueError("rollout options cannot be empty")
    name = _select(env, options, slurm=slurm)
    if env.get("POLICY_HZ"):
        raise ValueError("Unset POLICY_HZ. The evaluator derives the rate from training data.")
    if slurm and "BHDDL_PROBLEM" in options and os.environ.get("BHDDL_PROBLEM") not in (
            None, "", str(options["BHDDL_PROBLEM"])):
        raise ValueError("--bhddl-problem conflicts with BHDDL_PROBLEM")
    if not (env.get("EVAL_PYTHON") or env.get("EVAL_CONDA_ENV")):
        backend = env["POLICY_BACKEND"]
        interpreter = {"gr00t": gr00t.gr00t_python, "psi0": psi0.psi0_python}.get(backend)
        if interpreter:
            env["EVAL_PYTHON"] = str(interpreter())
        elif slurm:
            env["EVAL_CONDA_ENV"] = "bh_policy"
        else:
            env["EVAL_PYTHON"] = sys.executable
    root = Path(env.get("BHP_REPO_ROOT") or REPO_ROOT).expanduser().resolve()
    for required in ("scripts/cluster_common.sh", "scripts/rollout_env.sh", "src/behavior_humanoid_policy/infer.py"):
        if not (root / required).is_file():
            raise ValueError(f"{root / required} is missing. Set BHP_REPO_ROOT to the policy checkout")
    env["BHP_REPO_ROOT"] = str(root)

    try:
        extra = json.loads(env.pop("BHP_EXTRA_ARGV", "") or "[]")
        if not isinstance(extra, list) or not all(isinstance(v, str) for v in extra):
            raise ValueError("expected a JSON array of strings")
        extra = shlex.split(env.pop("EXTRA_ARGS", "")) + extra + tail
    except ValueError as exc:
        raise ValueError(f"invalid EXTRA_ARGS or BHP_EXTRA_ARGV: {exc}") from exc
    # Both evaluator parsers accept abbreviations and --flag=value.
    reserved = ("--checkpoint", "--bhddl-activity", "--bddl-activity", "--bhddl-problem",
                "--n-tries", "--seed", "--max-ticks", "--policy-hz", "--device", "--policy-device", "--decoder",
                "--video", "--no-video", "--video-fps", "--out", "--isaac-python", "--bh-repo-root",
                "--policy-shim", "--wrist", "--policy-backend", "--body-control", "--resume",
                "--controller", "--workers", "--renderer", "--policy", "--backend", "--activity", "--help",
                "--repo-root", "--eval-python", "--embodiment", "--render-backend",
                "--dry-run", "--no-dry-run", "--no-resume", "--no-wrist",
                "--action-steps", "--inference-steps", "--denoising-steps")
    if env.get("BODY_CONTROL") == "joint":
        reserved += ("--sonic-device",)
    for token in extra:
        flag = token.partition("=")[0]
        if "\0" in token or flag == "-h" or (flag.startswith("--") and any(f.startswith(flag) for f in reserved)):
            raise ValueError(f"invalid or reserved evaluator argument {token!r}")
    return extra, name


def _require(env, key):
    if not env.get(key):
        raise ValueError(f"{key} is required but unset")
    return env[key]


def _positive(value, name):
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _settings(env):
    backend = env["POLICY_BACKEND"]
    deploy = deploy_defaults()
    defaults = dict(N_TRIES=str(deploy["n_tries"]), SEED=str(deploy["seed"]), RESUME="0", POLICY_DEVICE="cuda:0",
                    VIDEO="1", VIDEO_FPS="50", RENDER_BACKEND="egl", RENDERER=deploy["renderer"],
                    BODY_CONTROL="sonic", ROLLOUT_EMBODIMENT="auto",
                    BH_PHYSICS_SOLVER="newton")
    for key, value in defaults.items():
        env[key] = env.get(key) or value
    # Missing means auto-detect from the checkpoint in policy_eval_isaac.
    if env.get("BHP_ROLLOUT_WRIST") not in (None, "", "0", "1"):
        raise ValueError("BHP_ROLLOUT_WRIST must be unset, 0 or 1")
    controls = ("joint", "sonic") if backend == "custom" else ("sonic",)
    for key, values in (("RESUME", ("0", "1")), ("VIDEO", ("0", "1")),
                        ("BODY_CONTROL", controls), ("RENDERER", ("isaac",)),
                        ("ROLLOUT_EMBODIMENT", ("auto", DEFAULT_EMBODIMENT)),
                        ("RENDER_BACKEND", ("egl", "osmesa"))):
        if env[key] not in values:
            raise ValueError(f"{key} must be {' or '.join(values)}, got {env[key]!r}")
    if not re.fullmatch(r"-?[0-9]+", env["SEED"]):
        raise ValueError("SEED must be an integer")
    env["MAX_TICKS"] = env.get("MAX_TICKS") or str(max_ticks_for(env["ACTIVITY"]))
    for key in ("MAX_TICKS", "N_TRIES", "VIDEO_FPS"):
        _positive(env[key], key)
    require_default(backend, env)
    env[EMBODIMENT_ENV] = env["ROLLOUT_EMBODIMENT"] = DEFAULT_EMBODIMENT
    if backend in ("xr1", "dreamzero"):
        key = backend.upper() + "_SERVER_DEVICE"
        env[key] = env.get(key) or ("cuda:0" if backend == "xr1" else env["POLICY_DEVICE"])
        if env[key] == env["POLICY_DEVICE"]:
            if backend == "xr1":
                raise ValueError("XR1 Isaac rollout needs a separate model GPU: set XR1_SERVER_DEVICE=cuda:1")
            if env.get("DREAMZERO_ALLOW_SHARED_GPU") != "1":
                raise ValueError("DreamZero and Isaac would share a GPU. Request two GPUs and set "
                                 "DREAMZERO_SERVER_DEVICE=cuda:1")
        if backend == "dreamzero":
            env["DREAMZERO_TEXT_ENCODER_DEVICE"] = env.get("DREAMZERO_TEXT_ENCODER_DEVICE") or env["POLICY_DEVICE"]


def _files(path, *names):
    for name in names:
        if not (path / name).is_file():
            raise ValueError(f"{path} is missing {name}")


def _checkpoint(backend: str, path: Path) -> Path:
    if not path.is_dir():
        raise ValueError(f"CHECKPOINT directory does not exist: {path}")
    if backend == "lerobot":
        if not (path / "config.json").is_file() and (path / "pretrained_model/config.json").is_file():
            path /= "pretrained_model"
        _files(path, *LEROBOT_REQUIRED)
    elif backend == "xr1":
        selected = xr1.checkpoint_dir(path)
        path = path / selected.relative_to(path.resolve())
    elif backend == "dreamzero":
        from .policy.dreamzero.checkpoint import dreamzero_checkpoint_dir
        selected, _ = dreamzero_checkpoint_dir(path)
        path = path / selected.relative_to(path.resolve())
    elif backend == "psi0":
        run, step = psi0.psi0_run_dir(path)
        _files(run, "argv.txt", "run_config.json")
        if not (run / "checkpoints" / f"{psi0.TrainingConfig.CHECKPOINTS.prefix}{step}").is_dir():
            raise ValueError(f"no matching Psi0 checkpoint under {run}/checkpoints")
    elif backend == "gr00t":
        _files(path, "config.json")
        _files(gr00t.processor_dir(path), *gr00t.PROCESSOR_FILES)
        if not any(path.glob("model*.safetensors")):
            raise ValueError(f"no model weights (model*.safetensors) under {path}")
    return path


def _output(env):
    if env["POLICY_BACKEND"] != "custom":
        _require(env, "CHECKPOINT")
    raw = env.get("BHDDL_PROBLEM") or "0"
    if not re.fullmatch("[0-9]+", raw):
        raise ValueError("BHDDL_PROBLEM must be 0 or a positive integer")
    problem = int(raw)
    env["BHDDL_PROBLEM"] = str(problem)
    if env.get("OUT_DIR"):
        out = Path(env["OUT_DIR"]).expanduser()
    elif not env.get("CHECKPOINT"):
        raise ValueError("Pass --out when omitting --checkpoint for a custom policy or controller")
    else:
        out = run_layout.rollout_directory(env["CHECKPOINT"], env.get("RUN_ID") or None,
                                           _require(env, "RUNS_ROOT"), problem)
        env["OUT_DIR"] = str(out)
        if out.is_dir() and any(out.iterdir()) and env.get("RESUME") != "1":
            raise ValueError(f"Default rollout directory already contains files: {out}. Use a new OUT_DIR")
    run_layout.check_rollout_dir(out, problem)
    # Non-strict resolve can silently turn a dangling link into a new output.
    for path in (out, *out.parents):
        if path.is_symlink() and not path.is_dir():
            raise ValueError(f"Invalid OUT_DIR link: {path}")
    out = out.resolve()
    run_layout.check_rollout_dir(out, problem)
    if (out / "status.json").is_symlink():
        raise ValueError(f"Refusing to read linked status.json in {out}")
    env["OUT_DIR"] = str(out)
    return out


def _check_interrupted_run(env, out, trials):
    """A serial trial can have a complete crash record before the first metrics snapshot."""
    message = f"{out} has no metrics.json or matching serial trial provenance. Use a new OUT_DIR"
    records = sorted((out / "trials").glob("trial_*"))
    if not records or (out / "workers").exists() or len(records) > int(env["N_TRIES"]):
        raise ValueError(message)
    for index, directory in enumerate(records):
        try:
            saved = trials[directory / "trial.json"]
            args = saved["args"]
            if (directory.name != f"trial_{index:04d}" or saved["trial_index"] != index
                    or saved["task"] != env["ACTIVITY"] or saved["seed"] != int(env["SEED"]) + index
                    or args["seed"] != int(env["SEED"]) or args["n_tries"] != int(env["N_TRIES"])
                    or saved["renderer"] != env["RENDERER"] or saved["max_ticks"] != int(env["MAX_TICKS"])):
                raise ValueError(message)
        except (KeyError, TypeError, OSError) as exc:
            raise ValueError(message) from exc


def _worker_count(env):
    workers = _positive(env.get("ROLLOUT_WORKERS") or "1", "ROLLOUT_WORKERS")
    if workers != 1 and env.get("BHP_CUSTOM_FACTORY", "").endswith("serving.remote:load"):
        raise ValueError("The ZMQ REP server holds single-session state. Use --workers 1 or one server per job.")
    count = min(workers, int(env["N_TRIES"]))
    if env["RESUME"] == "1":
        out = Path(env["OUT_DIR"])
        parallel = (out / "workers").is_dir()
        if not parallel and not (out / "trials").is_dir():
            raise ValueError(f"{out} has no trial records (trials/). Use a new OUT_DIR")
        if count > 1 and not parallel:
            raise ValueError(f"{out} has no parallel workers. Resume it with ROLLOUT_WORKERS=1")
        if count == 1 and parallel:
            raise ValueError(f"{out} ran in parallel workers. Resume it with ROLLOUT_WORKERS > 1")
    if count > 1 and env["POLICY_BACKEND"] in ("dreamzero", "xr1"):
        raise ValueError(f"{env['POLICY_BACKEND']} requires ROLLOUT_WORKERS=1")
    return count


def _decoder(bh, env):
    override = env.get("SONIC_DECODER") or env.get("SONIC_DECODER_PATH")
    decoder = Path(override).expanduser() if override else bh / "assets/SONIC_ckpts/model_decoder.onnx"
    legacy = bh / "assets/ckpts/sonic/model_decoder.onnx"
    if not override and not decoder.exists() and legacy.is_file():
        decoder = legacy
    if not decoder.is_file():
        raise ValueError(f"SONIC decoder not found at {decoder} (override SONIC_DECODER)")
    return str(decoder.resolve())


def _validate(env, out, policy_name):
    trials = run_layout.read_trials(out, workers=True, strict=env.get("RESUME") == "1")
    run_layout.check_recorded_problem(out, env["BHDDL_PROBLEM"], trials=trials)
    _require(env, "BH_REPO_ROOT")
    _require(env, "ACTIVITY")
    _settings(env)
    has_metrics = (out / "metrics.json").is_file()
    if env["RESUME"] == "0" and any((out / name).exists() for name in ("metrics.json", "trials", "workers")):
        hint = " or RESUME=1 for the same run" if has_metrics else ""
        raise ValueError(f"{out} already contains rollout results. Use a new OUT_DIR{hint}")
    for name in ("rollout.log", "metrics.json", "workers", "trials",
                 "dreamzero-server.log", "xr1-server.log", run_layout.RESUME_FILE):
        if (out / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink {out / name}")
    bh = Path(env["BH_REPO_ROOT"]).expanduser().resolve()
    _files(bh, "behavior_humanoid/rollout/policy_eval_sync.py")
    if not (bh / "assets").is_dir() or not any((bh / "assets").iterdir()):
        raise ValueError(f"{bh}/assets is missing or empty")
    if not (bh / "bhddl/bhddl").is_dir():
        raise ValueError(f"{bh}/bhddl/bhddl is missing. Run git submodule update --init --recursive")
    env.update(BH_REPO_ROOT=str(bh), BH_ROOT=str(bh))
    # Recorder identity includes both args.checkpoint and the original CLI spelling.
    if env.get("CHECKPOINT"):
        path = Path(env["CHECKPOINT"]).expanduser()
        checkpoint = _checkpoint(env["POLICY_BACKEND"], Path(os.path.abspath(path)))
        if env["POLICY_BACKEND"] == "custom" and env["BODY_CONTROL"] == "sonic":
            _files(checkpoint, "dataset_fps.json")
    else:
        # The evaluator passes a path to every factory, even one without weights.
        checkpoint = out
    custom = run_layout.custom_identity(checkpoint, env)
    if env["BODY_CONTROL"] == "joint":
        env.pop("SONIC_DECODER", None)
        env.pop("SONIC_DECODER_PATH", None)
    else:
        env["SONIC_DECODER"] = _decoder(bh, env)
    if policy_name and env["POLICY_BACKEND"] == "lerobot":
        config = json.loads((checkpoint / "config.json").read_text())
        if not isinstance(config, dict):
            raise ValueError("Expected an object in LeRobot config.json")
        if config.get("type") and config["type"] != policy_name:
            raise ValueError(f"--policy {policy_name} conflicts with checkpoint type {config['type']!r}")
    if env["RESUME"] == "1":
        checkpoint = run_layout.check_resume_identity(
            out, checkpoint, env["BODY_CONTROL"], custom=custom, trials=trials)
        ticks = run_layout.remote_joint_settle_ticks(env)
        if ticks is not None:
            run_layout.check_settle_ticks(trials, ticks)
        if has_metrics and env["POLICY_BACKEND"] == "lerobot":
            metrics = json.loads((out / "metrics.json").read_text())
            saved = metrics.get("config", {}).get("checkpoint")
            if saved and saved not in (str(checkpoint), str(checkpoint.resolve())):
                raise ValueError(f"{out} used checkpoint {saved}. Check the symlink or use a new OUT_DIR")
        if not has_metrics:
            _check_interrupted_run(env, out, trials)
    env["ROLLOUT_WORKERS"] = str(_worker_count(env))
    env["CHECKPOINT"] = str(checkpoint)
    env["CHECKPOINT_STEP"] = checkpoint.parent.name if checkpoint.name == "pretrained_model" else checkpoint.name
    return checkpoint


def _shim(env, status, checkpoint):
    backend = env["POLICY_BACKEND"]
    package = __package__
    if backend == "custom":
        status["body_control"] = env["BODY_CONTROL"]
        status["custom_factory"] = env["BHP_CUSTOM_FACTORY"]
        return f"{package}.rollout.custom_eval"
    if backend == "lerobot":
        return f"{package}.rollout.lerobot_eval"
    if backend == "gr00t":
        processor = gr00t.processor_dir(checkpoint)
        status["gr00t_processor_dir"] = str(processor)
        match = re.search(r'"model_name":\s*"([^"]*)"', (processor / "processor_config.json").read_text())
        status["gr00t_backbone"] = match[1] if match else ""
    return f"{package}.policy.{backend}.eval_adapter"


def _command(env, status, extra, checkpoint):
    py = env["EVAL_PYTHON"]
    backend = env["POLICY_BACKEND"]
    scripts = Path(env["BHP_REPO_ROOT"]) / "scripts"
    problem = env["BHDDL_PROBLEM"]
    module = _shim(env, status, checkpoint)
    _files(scripts, "policy_eval_isaac.py")
    cmd = [py, str(scripts / "policy_eval_isaac.py"), "--isaac-python", env["ISAAC_PYTHON"],
           "--bh-repo-root", env["BH_REPO_ROOT"], "--policy-shim", module]
    if env.get("BHP_ROLLOUT_WRIST") == "1":
        cmd.append("--wrist")
    cmd.extend(["--checkpoint", str(checkpoint), "--bhddl-activity", env["ACTIVITY"]])
    if problem != "0":
        cmd.extend(["--bhddl-problem", problem])
    cmd.extend(["--n-tries", env["N_TRIES"], "--max-ticks", env["MAX_TICKS"], "--seed", env["SEED"],
                "--device", env["POLICY_DEVICE"]])
    if "SONIC_DECODER" in env:
        cmd.extend(["--decoder", env["SONIC_DECODER"]])
    cmd.extend(["--video" if env["VIDEO"] == "1" else "--no-video",
                "--video-fps", env["VIDEO_FPS"], "--out", env["OUT_DIR"], *extra])

    count = status["parallel_workers"] = int(env["ROLLOUT_WORKERS"])
    if count > 1:
        _files(scripts, "parallel_rollout.py")
        return [py, str(scripts / "parallel_rollout.py"), "--workers", str(count), "--", *cmd]
    if backend == "xr1":
        return [py, "-m", f"{__package__}.policy.xr1.launch", "--", *cmd]
    return cmd


def main(argv=None, *, slurm=False) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    flags = argv[:split]
    parser = _parser()
    options = vars(parser.parse_args(flags))
    if "config" in options:
        try:
            defaults = _config_options(options.pop("config").expanduser(), options.get("policy"))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        options = defaults | options
    env = os.environ.copy()
    env.update({key: str(int(value)) if isinstance(value, bool) else str(value)
                for key, value in options.items() if key not in ("policy", "controller")})
    preview = "--dry-run" in flags or (not slurm and env.get("BHP_DRY_RUN") == "1")
    try:
        with runtime.job(env, preview=preview) as status:
            extra, name = _inputs(env, options, flags, argv[split + 1:], slurm=slurm)
            out = _output(env)
            checkpoint = _validate(env, out, name)
            if env["BHDDL_PROBLEM"] != "0":
                status["bhddl_problem"] = int(env["BHDDL_PROBLEM"])
            if env["RESUME"] == "1":
                status["out_dir"] = str(out)
            runtime.prepare_model(env, slurm=slurm)
            if not preview:
                out.mkdir(parents=True, exist_ok=True)
            status.update(checkpoint=str(checkpoint), activity=env["ACTIVITY"],
                          checkpoint_step=env["CHECKPOINT_STEP"], success_rate=None, metrics=None)
            if env.get("PI05_N_ACTION_STEPS"):
                status["pi05_action_steps"] = env["PI05_N_ACTION_STEPS"]
            if env["RESUME"] == "0":
                status["out_dir"] = str(out)
            runtime.prepare(env, status, slurm=slurm, preview=preview)
            cmd = _command(env, status, extra, checkpoint)
            status["exit_code"] = runtime.execute(cmd, env, out, status, preview=preview)
            return status["exit_code"]
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
