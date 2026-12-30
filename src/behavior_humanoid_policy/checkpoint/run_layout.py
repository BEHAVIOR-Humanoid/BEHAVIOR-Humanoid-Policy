"""Standard run paths for manual submissions.

There is no default runs root: pass ``runs_root`` (``--runs-root``, or ``RUNS_ROOT`` in
the launchers).

BHDDL problem 0 uses ``rollout/``. Other problems use ``rollout_problem<N>/`` so
resuming a run cannot mix results from different problems (:func:`rollout_root_name`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

#: The directory of a run that holds its problem-0 rollouts.
ROLLOUT_ROOT = 'rollout'
RESUME_FILE = 'resume_requested.json'
TRIAL_OFFSET_ENV = 'BHP_TRIAL_OFFSET'
SOLVER_ENV = 'BH_PHYSICS_SOLVER'
CRASHED = 'exception'


def rollout_root_name(problem=0) -> str:
    """The run's directory for rollouts of BHDDL ``problem``: ``rollout`` for problem 0,
    ``rollout_problem<N>`` for any other."""
    problem = int(problem)
    if problem < 0:
        raise ValueError(f'BHDDL problem must be 0 or more, got {problem}')
    return ROLLOUT_ROOT if problem == 0 else f'{ROLLOUT_ROOT}_problem{problem}'


def check_rollout_dir(out_dir, problem=0) -> None:
    """Refuse an explicit output directory, for a rollout of ``problem``, that sits in another
    problem's rollout tree: under a ``rollout`` directory for a problem other than 0, or under
    a ``rollout_problem<M>`` one for M other than ``problem`` (problem 0 included: no problem-0
    rollout goes under ``rollout_problem<M>/``, and a ``rollout`` directory is its own)."""
    problem = int(problem)
    own = rollout_root_name(problem)
    for part in Path(out_dir).expanduser().parts:
        if part == own:
            continue
        if part == ROLLOUT_ROOT or re.fullmatch(rf'{ROLLOUT_ROOT}_problem\d+', part):
            raise ValueError(f'OUT_DIR={out_dir} is under a {part}/ directory, but this rollout runs BHDDL '
                             f'problem {problem}, whose rollouts go under {own}/: give an OUT_DIR there')


def read_trials(out_dir, *, workers=False, strict=False) -> dict[Path, dict]:
    root = Path(out_dir).expanduser()
    patterns = ['trials/*/trial.json']
    if workers:
        patterns.append('workers/*/trials/*/trial.json')
    trials = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            try:
                data = json.loads(path.read_text())
                provenance = data['provenance'] if strict else data.get('provenance') or {}
                if not isinstance(provenance, dict):
                    raise ValueError('invalid provenance')
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                if strict:
                    raise ValueError(f'Cannot check resume settings in {path}. Use a new OUT_DIR') from exc
                continue
            trials[path] = provenance
    return trials


def recorded_problem(provenance):
    return int(provenance.get('bhddl_problem') or 0)


def recorded_values(trials, field):
    for path, provenance in trials.items():
        try:
            value = field(provenance)
        except (AttributeError, TypeError, ValueError):
            continue
        yield path, value


def recorded_problems(out_dir, *, trials=None) -> dict:
    """The BHDDL problem of each readable trial, status and metrics file. Legacy runs used 0."""
    out = Path(out_dir).expanduser()
    if trials is None:
        trials = read_trials(out, workers=True)
    found = {str(path): problem for path, problem in recorded_values(trials, recorded_problem)}
    for path in (out / 'status.json', out / 'metrics.json'):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
            found[str(path)] = recorded_problem((data.get('config') or {}) if path.name == 'metrics.json' else data)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return found


def check_recorded_problem(out_dir, problem=0, *, trials=None) -> None:
    """Refuse another problem before a launcher writes anything to the output directory."""
    problem = int(problem)
    for path, recorded in recorded_problems(out_dir, trials=trials).items():
        if recorded != problem:
            raise ValueError(f'OUT_DIR={out_dir} holds a rollout of BHDDL problem {recorded} ({path}), but this '
                             f'rollout runs problem {problem}: give each problem its own OUT_DIR '
                             f'(under {rollout_root_name(problem)}/)')


def physics_solver(environment):
    return ((environment or {}).get(SOLVER_ENV) or 'pgs').strip().lower()


def body_control(value):
    if value is not None and not isinstance(value, str):
        raise ValueError(f'Invalid BODY_CONTROL {value!r}')
    return (value or '').strip() or 'sonic'


def recorded_solver(provenance):
    return physics_solver(provenance.get('environment'))


def rendered_ticks(provenance):
    return int(provenance.get('settle_render_ticks') or 0)


def check_settle_ticks(trials, ticks):
    for path, saved in trials.items():
        previous = saved.get('settle_ticks')
        if previous != ticks:
            had = 'no settle' if previous is None else f'settle_ticks={previous}'
            raise ValueError(f'{path.parent} was recorded with {had}, but this run settles {ticks} ticks. '
                             'Use a new output directory')


def check_dynamics(trials, ticks, rendered, environment):
    check_settle_ticks(trials, ticks)
    solver = physics_solver(environment)
    for path, recorded in recorded_values(trials, recorded_solver):
        if recorded != solver:
            raise ValueError(f'{path.parent} was recorded with physics solver {recorded}, but this run uses '
                             f'{solver} ({SOLVER_ENV}). Resume with {SOLVER_ENV}={recorded} or use a new output directory')
    for path, frames in recorded_values(trials, rendered_ticks):
        if frames != rendered:
            raise ValueError(f'{path.parent} was recorded with settle_render_ticks={frames}, but this run renders '
                             f'{rendered} (BHP_SETTLE_RENDER_TICKS). Use a new output directory')


def recorded_controller(saved):
    return body_control(saved.get('body_control')), saved.get('custom')


def check_controller(path, recorded, controller, custom):
    control, contract = recorded
    if control != controller:
        raise ValueError(f'{path} was recorded with BODY_CONTROL={control}, but this run uses {controller}. '
                         'Use the same controller or a new OUT_DIR')
    if contract != custom:
        raise ValueError(f'{path} used a different custom policy or action contract. Use a new OUT_DIR')


def remote_joint_settle_ticks(env):
    if (env.get("POLICY_BACKEND") == "custom" and env.get("BODY_CONTROL") == "joint"
            and env.get("BHP_CUSTOM_FACTORY") == "behavior_humanoid_policy.serving.remote:load"):
        from ..rollout.settle import settle_ticks

        return settle_ticks(env)
    return None


def custom_identity(checkpoint, env):
    """The custom action contract, available before importing user code or skipping trials."""
    if env.get("POLICY_BACKEND") != "custom":
        return None
    factory = env.get("BHP_CUSTOM_FACTORY")
    space = env.get("BODY_CONTROL")
    if not factory or space not in ("sonic", "joint"):
        raise ValueError("Custom inference requires a factory and BODY_CONTROL=sonic or joint")
    hz = 50
    if space == "sonic" and checkpoint:
        path = Path(checkpoint) / "dataset_fps.json"
        try:
            hz = json.loads(path.read_text())["fps"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Custom SONIC requires fps in {path}") from exc
        if isinstance(hz, bool) or not isinstance(hz, (float, int)) or not 0 < hz <= 50:
            raise ValueError(f"{path} requires numeric fps in (0, 50]")
    version = 2 if remote_joint_settle_ticks(env) else 1
    return {"factory": factory, "space": space, "version": version, "hz": hz,
            "cameras": ["left", "wrist_left", "wrist_right"]}


def check_resume_identity(out_dir, checkpoint, controller, *, custom=None, trials=None):
    """Keep the checkpoint spelling recorded by the first trial, including a logical path."""
    if trials is None:
        trials = read_trials(out_dir, workers=True, strict=True)
    recorded = None
    for path, provenance in trials.items():
        try:
            saved = provenance.get("checkpoint")
            argument = provenance.get("args", {}).get("checkpoint", saved)
            check_controller(path, recorded_controller(provenance), controller, custom)
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"Cannot check resume settings in {path}. Use a new OUT_DIR") from exc
        if not saved or saved != argument:
            raise ValueError(f"{path} lacks a consistent checkpoint. Use a new OUT_DIR")
        if recorded is None:
            if saved not in (str(checkpoint), str(Path(checkpoint).resolve())):
                raise ValueError(f"{path} used checkpoint {saved}. Use the same checkpoint or a new OUT_DIR")
            recorded = saved
        elif saved != recorded:
            raise ValueError(f"{path} used checkpoint {saved}, expected {recorded}. Use a new OUT_DIR")
    return Path(recorded or checkpoint)


def run_directory(run_id, runs_root=None):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('RUN_ID must be a single safe directory name')
    if not runs_root:
        raise ValueError('RUNS_ROOT is required: the directory that holds the run directories')
    root = Path(runs_root).expanduser()
    if not root.is_absolute():
        raise ValueError('RUNS_ROOT must be absolute')
    return root / run_id


def rollout_directory(checkpoint, run_id=None, runs_root=None, problem=0):
    checkpoint = Path(checkpoint).expanduser()
    if checkpoint.name == 'pretrained_model':
        checkpoint = checkpoint.parent
    step = checkpoint.name.removeprefix('checkpoint-').removeprefix('ckpt_')
    if not step.isdigit():
        raise ValueError('Cannot infer checkpoint step; provide an explicit OUT_DIR')
    if not run_id:
        try:
            parts = checkpoint.relative_to(Path(runs_root).expanduser()).parts if runs_root else ()
        except ValueError:
            parts = ()
        if len(parts) < 3 or parts[1] != 'train':
            raise ValueError('Legacy checkpoint outside runs/: set RUN_ID to the original training run ID')
        run_id = parts[0]
    return run_directory(run_id, runs_root) / rollout_root_name(problem) / str(int(step))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--run-id')
    parser.add_argument('--runs-root')
    parser.add_argument('--bhddl-problem', type=int, default=0,
                        help='the BHDDL problem the rollout runs [0]; another one goes under rollout_problem<N>/')
    parser.add_argument('--check-out-dir', metavar='OUT_DIR',
                        help="check only that OUT_DIR is not in another problem's rollout tree and "
                             'holds no rollout of another problem')
    args = parser.parse_args()
    try:
        if args.check_out_dir is not None:
            check_rollout_dir(args.check_out_dir, args.bhddl_problem)
            check_recorded_problem(args.check_out_dir, args.bhddl_problem)
        elif not args.checkpoint or not args.runs_root:
            parser.error('the following arguments are required: --checkpoint, --runs-root')
        else:
            print(rollout_directory(args.checkpoint, args.run_id, args.runs_root, args.bhddl_problem))
    except ValueError as error:
        parser.error(str(error))
