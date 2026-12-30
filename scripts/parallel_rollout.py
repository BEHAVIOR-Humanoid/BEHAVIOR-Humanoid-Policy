"""Run a fixed set of trials in persistent workers sharing the allocated GPU.

Pass the production evaluator command after ``--``. Each
worker loads one policy/renderer and runs a contiguous slice of the original
seeds. Only the parent publishes the aggregate metrics, and each finished trial's directory
(record and videos, hardlinked) as ``trials/trial_<index>/`` under the output directory.

A resume (``resume_requested.json`` in the output directory) keeps every finished trial: a
worker that recorded trials and did not finish its slice cleanly runs again in its own
directory, where the rollout recorder keeps what finished and runs the crashed and missing rest.
Resumed or not, it refuses an output directory holding a trial (published or in a worker) of
another BHDDL problem than the command's ``--bhddl-problem`` (none: problem 0, as for a record
without ``bhddl_problem``).
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    from behavior_humanoid_policy.checkpoint import run_layout
    from behavior_humanoid_policy.checkpoint.run_layout import CRASHED, RESUME_FILE, TRIAL_OFFSET_ENV
    from behavior_humanoid_policy.rollout import settle
finally:
    sys.path.pop(0)

TRIAL_RECORDS = 'trials/trial_[0-9][0-9][0-9][0-9]/trial.json'
TRIAL_DATA = ('rollout.npz',)


def expected_settle_render_ticks(command, settle_ticks):
    """The settle ticks a worker started with ``command`` renders: only the Isaac evaluator
    renders the settle (rollout_settle with policy_eval_isaac's SETTLE_RENDER hook)."""
    if settle_ticks == 0 or not any('policy_eval_isaac' in str(part) for part in command):
        return 0
    return min(settle_ticks, settle.settle_render_ticks())


def get_arg(command, flag):
    positions = [i for i, value in enumerate(command) if value == flag]
    if len(positions) != 1:
        raise ValueError(f'Expected exactly one {flag}, found {len(positions)}')
    return command[positions[0] + 1]


def command_problem(command):
    """The BHDDL problem ``command`` evaluates: its ``--bhddl-problem``, 0 without one."""
    return int(get_arg(command, '--bhddl-problem')) if '--bhddl-problem' in command else 0


def set_arg(command, flag, value):
    result = list(command)
    get_arg(result, flag)
    result[result.index(flag) + 1] = str(value)
    return result


def partitions(trials, workers):
    if trials < 1 or workers < 1:
        raise ValueError('trials and workers must be positive')
    workers = min(trials, workers)
    offset = 0
    result = []
    for index in range(workers):
        count = trials // workers + (index < trials % workers)
        result.append((offset, count))
        offset += count
    return result


def worker_environment(offset):
    """Keep concurrent Isaac logs, settings and caches separate before Python starts."""
    env = dict(os.environ)
    if env.get('BHP_ISOLATED_RUNTIME') == '1':
        scratch = Path(tempfile.mkdtemp(prefix=f'w{offset:04d}-', dir=env['TMPDIR']))
        runtime = Path(env['BHP_RUN_ROOT']) / scratch.name
        cache = runtime / 'cache'
        isaac_home = runtime / 'isaac-home'
        runtime.mkdir(mode=0o700)
        cache.mkdir(mode=0o700)
        isaac_home.mkdir(mode=0o700)
        env.update(
            TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
            XDG_CACHE_HOME=str(cache),
            TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
            TRITON_CACHE_DIR=str(cache / 'triton'),
            TORCH_EXTENSIONS_DIR=str(cache / 'extensions'),
            ISAAC_HOME=str(isaac_home), HOME=str(isaac_home),
            BHP_ISAAC_PORTABLE_ROOT=str(isaac_home),
            BHP_ISAAC_USER_CONFIG=str(isaac_home / 'user.config.json'),
        )
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[name] = '1'
    env[TRIAL_OFFSET_ENV] = str(offset)
    return env


def mirror(source, destination):
    """``destination`` as a hardlink of ``source``. A worker that ran a trial again (a resume)
    replaced its files, so a stale link is replaced too, atomically."""
    if destination.exists() and os.path.samefile(source, destination):
        return
    tmp = destination.with_name(f'.{destination.name}.link')
    tmp.unlink(missing_ok=True)
    os.link(source, tmp)
    tmp.replace(destination)


def publish_trial(root, directory, index, episode):
    """Publish one finished worker trial as root/trials/trial_<index>/: its data and videos
    hardlinked, its trial.json with this evaluation's row. Points the episode's videos there."""
    name = f'trial_{index:04d}'
    record = directory / 'trials' / name
    target = root / 'trials' / name
    target.mkdir(parents=True, exist_ok=True)
    for data in TRIAL_DATA:
        if (record / data).is_file():
            mirror(record / data, target / data)
    for view, video in (episode.get('videos') or {}).items():
        source = Path(video['path']).resolve()
        if not source.is_relative_to(directory.resolve()) or source.suffix != '.mp4':
            raise ValueError(f'Video is outside its worker directory: {source}')
        if not view.replace('_', '').isalnum():
            raise ValueError(f'Invalid video view {view!r}')
        destination = target / f'{view}.mp4'
        mirror(source, destination)
        video['path'] = str(destination)
    if (record / 'trial.json').is_file():
        trial = json.loads((record / 'trial.json').read_text())
        trial['result'] = {k: v for k, v in episode.items() if k != 'recording'}
        text = json.dumps(trial, indent=2, default=str) + '\n'
        path = target / 'trial.json'
        if not path.is_file() or path.read_text() != text:
            tmp = target / '.trial.json.tmp'
            tmp.write_text(text)
            tmp.replace(path)


def collect(root, slices, base_seed, task):
    """Read atomic worker snapshots and publish each finished trial under root/trials/."""
    episodes = []
    template = None
    for offset, count in slices:
        directory = root / 'workers' / f'{offset:04d}'
        path = directory / 'metrics.json'
        if not path.exists():
            continue
        metrics = json.loads(path.read_text())
        template = template or metrics
        seen = set()
        for original in metrics['episodes']:
            episode = copy.deepcopy(original)
            local = int(episode['trial_index'])
            if local in seen or not 0 <= local < count:
                raise ValueError(f'Duplicate/out-of-range worker trial: {directory}, {local}')
            seen.add(local)
            index = offset + local
            if episode['seed'] != base_seed + index or episode['task'] != task:
                raise ValueError(f'Incorrect task/seed in worker {directory}')
            episode['trial_index'] = index
            episode['episode'] = f'{task}/trial_{index:04d}'
            publish_trial(root, directory, index, episode)
            episodes.append(episode)
    return sorted(episodes, key=lambda e: e['trial_index']), template


def publish(root, slices, base_seed, task, requested, workers, writer):
    episodes, template = collect(root, slices, base_seed, task)
    if template is not None:
        config = dict(template['config'])
        config.update(n_tries_requested=requested, base_seed=base_seed,
                      parallel_workers=workers, worker_trial_counts=[n for _, n in slices])
        writer(root, episodes, task_name=task,
               total_stages=max((e['total_stages'] for e in episodes), default=0),
               config=config, video=template.get('video'))
    return len(episodes)


def stop_workers(workers):
    from behavior_humanoid_policy.rollout.runtime import stop_processes

    stop_processes(process for process, _ in workers)
    for _, log in workers:
        log.close()


def recorded_slice(directory, trials):
    """The slice a worker was started with (its --n-tries), from the rollout recorder's trial
    records; None for a worker that recorded none."""
    for path in sorted(directory.glob(TRIAL_RECORDS)):
        return int(trials[path]['args']['n_tries'])
    return None


def resume_slices(root, requested, concurrency, seed, task, trials):
    """Split earlier workers into finished slices, slices to run again in their own directory
    and new slices for the trials no worker reached.

    A worker that recorded trials runs again in place over its whole slice unless its metrics
    list every trial and none crashed. The recorder keeps what finished, so a worker stopped
    early, or interrupted while running again (its metrics then list fewer trials), loses
    nothing. A worker's metrics alone do not establish its checkpoint or controller.
    """
    saved = []
    rerun = []
    occupied = set()
    for directory in sorted((root / 'workers').glob('[0-9][0-9][0-9][0-9]')):
        offset = int(directory.name)
        path = directory / 'metrics.json'
        episodes = json.loads(path.read_text())['episodes'] if path.exists() else []
        indices = sorted(int(e['trial_index']) for e in episodes)
        if indices != list(range(len(episodes))):
            raise ValueError('Cannot resume non-contiguous worker results')
        for index in indices:
            record = directory / 'trials' / f'trial_{offset + index:04d}' / 'trial.json'
            if not record.is_file():
                raise ValueError(f'Missing {record} for saved worker metrics. Use a new OUT_DIR')
        count = recorded_slice(directory, trials)
        if count is None:
            continue
        covered = set(range(offset, offset + count))
        if occupied & covered or max(covered) >= requested:
            raise ValueError('Overlapping or out-of-range saved trials')
        occupied.update(covered)
        finished = len(episodes) == count and not any(e['termination_reason'] == CRASHED for e in episodes)
        (saved if finished else rerun).append((offset, count))
    collect(root, saved + rerun, seed, task)  # Validate seeds and preserve completed video links.
    pending = []
    for start, count in partitions(requested, concurrency):
        missing = [i for i in range(start, start + count) if i not in occupied]
        if missing:
            if missing != list(range(missing[0], start + count)):
                raise ValueError('Cannot resume a worker with gaps in completed trials')
            pending.append((missing[0], len(missing)))
    return saved, rerun, pending


def run(command, concurrency, writer, resume=False):
    requested = int(get_arg(command, '--n-tries'))
    seed = int(get_arg(command, '--seed'))
    root = Path(get_arg(command, '--out')).resolve()
    task = get_arg(command, '--bhddl-activity')
    if not task.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Invalid activity name')
    slices = partitions(requested, concurrency)
    root.mkdir(parents=True, exist_ok=True)
    problem = command_problem(command)
    trials = run_layout.read_trials(root, workers=True, strict=resume)
    for path, recorded in run_layout.recorded_values(trials, run_layout.recorded_problem):
        if path.match(TRIAL_RECORDS) and recorded != problem:
            raise ValueError(f'{path.parent} ran BHDDL problem {recorded}, but this run evaluates problem {problem}. '
                             'Give each problem its own output directory')
    rerun = []
    if resume:
        if (root / 'trials').exists() and not (root / 'workers').exists():
            raise ValueError(f'{root} ran in one evaluator; resume it with ROLLOUT_WORKERS=1')
        checkpoint = get_arg(command, '--checkpoint')
        controller = run_layout.body_control(os.environ.get('BODY_CONTROL'))
        custom = run_layout.custom_identity(checkpoint, os.environ)
        checkpoint = run_layout.check_resume_identity(root, checkpoint, controller, custom=custom, trials=trials)
        command = set_arg(command, '--checkpoint', checkpoint)
        ticks = settle.settle_ticks()
        worker_trials = {path: p for path, p in trials.items() if path.relative_to(root).match('workers/*/' + TRIAL_RECORDS)}
        run_layout.check_dynamics(worker_trials, ticks, expected_settle_render_ticks(command, ticks), os.environ)
        saved, rerun, pending = resume_slices(root, requested, concurrency, seed, task, trials)
        slices = saved + rerun + pending
    else:
        if (root / 'metrics.json').exists() or (root / 'workers').exists():
            raise ValueError('Use a new output directory; refusing to mix earlier trial results')
        pending = slices
    workers = []
    try:
        for offset, count in rerun + pending:
            directory = root / 'workers' / f'{offset:04d}'
            argv = set_arg(command, '--out', directory)
            argv = set_arg(argv, '--seed', seed + offset)
            argv = set_arg(argv, '--n-tries', count)
            in_place = (offset, count) in rerun
            if in_place:
                intent = {flag: get_arg(argv, flag) for flag in ('--n-tries', '--seed', '--checkpoint')}
                intent['--bhddl-activity'] = task
                if '--bhddl-problem' in argv:
                    intent['--bhddl-problem'] = get_arg(argv, '--bhddl-problem')
                (directory / RESUME_FILE).write_text(json.dumps(intent, indent=2) + '\n')
            else:
                if directory.exists():
                    directory.rename(directory.with_name(directory.name + '.interrupted-' + str(time.time_ns())))
                directory.mkdir(parents=True)
            env = worker_environment(offset)
            log = (directory / 'worker.log').open('a' if in_place else 'w')
            try:
                process = subprocess.Popen(argv, env=env, stdout=log,
                                           stderr=subprocess.STDOUT)
            except BaseException:
                log.close()
                raise
            workers.append((process, log))
        previous = -1
        while True:
            complete = publish(root, slices, seed, task, requested, concurrency, writer)
            if complete != previous:
                print(f'[parallel_rollout] completed {complete}/{requested} trials '
                      f'with {len(workers)} active workers', flush=True)
                previous = complete
            statuses = [p.poll() for p, _ in workers]
            if any(code not in (None, 0) for code in statuses):
                raise RuntimeError(f'Rollout worker failed: exit codes {statuses}; see workers/*/worker.log')
            if all(code is not None for code in statuses):
                complete = publish(root, slices, seed, task, requested, concurrency, writer)
                if complete != requested:
                    raise RuntimeError(f'Workers exited with only {complete}/{requested} trials')
                return
            time.sleep(2)
    finally:
        stop_workers(workers)
        # Publish any completed trials left by workers interrupted by failure/cancellation.
        publish(root, slices, seed, task, requested, concurrency, writer)


def check_intent(command, intent):
    """Refuse a resume request (``resume_requested.json``) for other flags than ``command``'s; a
    request without ``--bhddl-problem`` asks for problem 0."""
    for flag in ('--bhddl-activity', '--n-tries', '--seed', '--checkpoint'):
        if str(intent[flag]) != get_arg(command, flag):
            raise ValueError(f'Resume intent mismatch: {flag}')
    if int(intent.get('--bhddl-problem') or 0) != command_problem(command):
        raise ValueError('Resume intent mismatch: --bhddl-problem')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', required=True, type=int)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or len(visible.split(',')) != 1:
        parser.error('Parallel rollout requires exactly one visible allocated GPU')
    from behavior_humanoid.rollout.policy_eval_sync import write_outputs
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    marker = Path(get_arg(command, '--out')) / RESUME_FILE
    if marker.exists():
        check_intent(command, json.loads(marker.read_text()))
    run(command, args.workers, write_outputs, resume=marker.exists())


if __name__ == '__main__':
    main()
