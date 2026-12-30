# Rollouts

Follow [Policy inference](../README.md#policy-inference) if you installed your model with `./bh`.
For manual setup, [install the policy](training.md#prepare-the-trainer) and [prepare the simulator](quickstart.md#prepare-the-simulator).
Run `bhp-infer` in `bh_policy` from the Policy repo. MuJoCo runs the physics.
Isaac Sim renders observations in `bh` on an RTX GPU even with `--no-video`.

## Rollout environments

Both local and Slurm launches select the evaluator for your policy.
If you installed the policy with `./bh`, the evaluator is ready.
For manual setup, run the [evaluator installer](../scripts/setup_eval_env.sh)
only for the rows that use `bh_policy`.

| Policy | Default evaluator | Setup |
|---|---|---|
| ACT, Diffusion, pi0.5 | `bh_policy` | Run `scripts/setup_eval_env.sh --bh-repo "$BH_REPO_ROOT"` once. |
| [GR00T](../src/behavior_humanoid_policy/policy/gr00t/README.md#rollout) | `gr00t` | Training setup includes the rollout dependencies. |
| [Ψ₀](../src/behavior_humanoid_policy/policy/psi0/README.md#rollout) | `../Psi0/.venv` | Training setup includes the rollout dependencies. |
| [XR1](../src/behavior_humanoid_policy/policy/xr1/README.md#slurm-training-and-rollout), [DreamZero](../src/behavior_humanoid_policy/policy/dreamzero/README.md#rollout) | `bh_policy` for the client | Use the same evaluator setup as ACT. The launcher starts the model server in the policy's training environment. [Request two GPUs](#slurm-and-environment-variables). |
| [Custom policy or controller](#custom-policies-and-controllers) | `bh_policy` | Install the launcher with `scripts/setup_env.sh`, then use the same evaluator setup as ACT. |

The local launcher uses its own Python for the `bh_policy` rows.
Slurm uses the `bh_policy` conda environment. For existing installations with
different names, see [interpreter overrides](#interpreter-overrides).

## One checkpoint, one task

Use the ACT checkpoint and run directory from the [quick start](quickstart.md). If you installed a wheel, also set
`BHP_REPO_ROOT` to the matching Policy checkout. An editable install finds it
automatically. Preview one local trial before you run it.

```bash
bhp-infer --policy act --checkpoint "$checkpoint" --activity make_coffee \
  --out "$run/rollout" --n-tries 1 --seed 7 --dry-run
```

Remove `--dry-run` to start. Use a new output directory for each evaluation.
[Check the trial results](#reading-the-results) even if the launcher exits 0.

- For a built-in policy, choose `act`, `diffusion`, `pi05`, `gr00t`, `psi0`,
  `xr1`, or `dreamzero`. Use `--policy lerobot` for automatic LeRobot detection.
- For your own model, choose [one custom interface](#custom-policies-and-controllers).
- Pass extra evaluator options after `--`, for example
  `-- --goal-hold-seconds 0.1 --sonic-device cpu` for a SONIC run.

`bhp-infer` runs locally. For cluster jobs, use the [Slurm adapter](#slurm-and-environment-variables).
For the Warehouse catch task, use `--activity catch_falling_box_from_shelf`
with a checkpoint trained on `Warehouse/catch_falling_box_from_shelf`.

## Custom policies and controllers

Run only trusted code. In the evaluator environment, install your package
with `python -m pip install -e /path/to/package`. Give the launcher an
importable `module:factory` and an existing checkpoint directory.
`--dry-run` checks the launch settings without importing your factory.

### Use SONIC

Save the training rate in `$checkpoint/dataset_fps.json`, for example
`{"fps": 25}`. The rate must be greater than 0 and at most 50 Hz.

```bash
bhp-infer --policy my_policy:load --checkpoint "$checkpoint" \
  --activity make_coffee --out "$run/sonic" --n-tries 1 --seed 7
```

Return `SonicAction(latent, left_hand, right_hand, neck)` with lengths
`64, 7, 7, 2`. SONIC decodes the latest latent at 50 Hz between policy updates.

### Supply joint targets

```bash
bhp-infer --controller my_controller:load --checkpoint "$checkpoint" \
  --activity make_coffee --out "$run/joint" --n-tries 1 --seed 7
```

Return `JointTargets(body, left_hand, right_hand, neck)` with lengths
`29, 7, 7, 2` at 50 Hz. This path skips SONIC and its decoder.
The simulator accepts absolute position targets in radians. It applies its
own gains and does not accept torques.

### Implement the factory

Import the return types from [`behavior_humanoid_policy.custom`](../src/behavior_humanoid_policy/custom.py).
The evaluator calls `load(checkpoint, device=device)` with a `pathlib.Path` and
a device string. Load the weights once and return an object with these methods.

1. `reset(*, seed, activity)` clears the model state and any queued actions before each trial.
2. For joint control, `settle_target(proprio)` returns the 29 body targets
   on each warmup tick. Hands and neck get zero targets. Warmup runs for
   up to 100 ticks by default, outside the trial budget.
3. `step(obs)` returns one action of the selected type. Use finite,
   one-dimensional NumPy arrays for its fields. Queue predicted chunks
   inside your model and return one action per call.

| Observation | Contents |
|---|---|
| `obs["instruction"]` | Full task instruction for this trial |
| `obs["images"]` | `left`, `wrist_left`, and `wrist_right` RGB arrays, each `uint8[224, 224, 3]` |
| `obs["state"]` | `float32[48]` with body, left hand, right hand, and neck positions, then projected gravity |
| `obs["proprio"]` | Joint control only. Same fields as the input to `settle_target` |

`proprio` contains `body_pos`, `left_hand_pos`, `right_hand_pos`, `neck_pos`,
the corresponding `_vel` fields, `root_rot` in quaternion order `w, x, y, z`,
and `root_ang_vel`. Body targets follow `MJ_BODY` in the simulator's
`behavior_humanoid/g1.py`. Neck targets are yaw and pitch.

Both action types use G1 actuator order for each hand. Use `ctrl[22:29]`
for the left hand and `ctrl[36:43]` for the right. The evaluator maps
the hand positions and velocities in `proprio` to that order using the compiled
model. The hands in `state` stay in joint order. Copying those slices directly
can swap the index and middle fingers.

To test the joint interface, save this example as `my_controller.py`.
Add its directory to `PYTHONPATH` and run the controller command above
with `--max-ticks 8`. This example echoes positions and cannot balance the robot.

```python
from behavior_humanoid_policy.custom import JointTargets


class Echo:
    def reset(self, *, seed, activity):
        pass

    def settle_target(self, proprio):
        return proprio["body_pos"]

    def step(self, obs):
        q = obs["proprio"]
        return JointTargets(q["body_pos"], q["left_hand_pos"], q["right_hand_pos"], q["neck_pos"])


def load(checkpoint, *, device):
    return Echo()
```

### Custom policy with its own controller

Put your checkpoints in `weights/policy.pt` and `weights/controller.pt`.
Pass their parent directory to `--checkpoint`. Each worker loads both
models once. Select `--controller` and omit `--policy`.

Save this adapter as `my_stack.py` on the evaluator's `PYTHONPATH`.
Replace the `my_models` loaders and model calls with your own.
You define the command that passes between the two models.

```python
from behavior_humanoid_policy.custom import JointTargets
from my_models import load_controller, load_policy


class Stack:
    def __init__(self, checkpoint, device):
        self.policy = load_policy(checkpoint / "policy.pt", device=device)
        self.controller = load_controller(checkpoint / "controller.pt", device=device)

    def reset(self, *, seed, activity):
        self.policy.reset(seed=seed, activity=activity)
        self.controller.reset(seed=seed, activity=activity)

    def settle_target(self, proprio):
        return self.controller.stand(proprio)

    def step(self, obs):
        command = self.policy(obs["images"], obs["state"], obs["instruction"])
        body, left, right, neck = self.controller(command, obs["proprio"])
        return JointTargets(body, left, right, neck)


def load(checkpoint, *, device):
    return Stack(checkpoint, device)
```

During warmup, `stand` returns 29 body targets. At 50 Hz, `step` returns all
four target arrays in radians with hands in actuator order. If the policy
runs more slowly, cache its last command and clear the cache in `reset`.

```bash
bhp-infer --controller my_stack:load --checkpoint ./weights \
  --activity make_coffee --out ./runs/my_stack --n-tries 1 --seed 7
```

### Connect a remote policy or agent over ZMQ

Run the server in your model environment on a trusted network. This example
binds to all interfaces. Replace the zero actions with your model's predictions.

```python
import numpy as np
from behavior_humanoid_policy.serving.server import serve


class MyBackend:
    backend_name = "example"
    image_keys = ("left", "wrist_left", "wrist_right")
    image_shape = (224, 224, 3)
    state_shape = (48,)
    action_space = "sonic"
    action_shape = (4, 80)

    def reset(self):
        pass

    def act(self, image, state, prompt, *, proprio=None):
        return np.zeros(self.action_shape, dtype=np.float32)

    def close(self):
        pass


serve(MyBackend(), "tcp://0.0.0.0:5555")
```

Return `K` rows in the [custom action order](#custom-policies-and-controllers).
Use `"sonic"` and `(K, 80)` for `SonicAction`, or `"joint"` and `(K, 45)`
for `JointTargets`. The client consumes one row per step. The evaluator
renders the full task instruction from the packaged catalog and sends it as
`prompt`. Joint control also sends `proprio`.

For a remote joint controller, replace the `serve` line above with this adapter.
Import your own controller. Have `controller.step` return one `JointTargets`.

```python
from my_models import controller


class JointBackend(MyBackend):
    action_space = "joint"
    action_shape = (1, 45)

    def reset(self):
        controller.reset()

    def settle_target(self, proprio):
        return controller.stand(proprio)

    def act(self, image, state, prompt, *, proprio=None):
        targets = controller.step(image, state, prompt, proprio)
        return np.concatenate(targets)[None, :]


serve(JointBackend(), "tcp://0.0.0.0:5555")
```

After `reset` and before the first `act`, the evaluator calls
`backend.settle_target(proprio)` on every warmup tick. Return a finite
`(29,)` vector of absolute body targets in radians. The evaluator keeps
hand and neck targets at zero. `BHP_SETTLE_TICKS` defaults to 100.
Set `BHP_SETTLE_TICKS=0` to skip warmup, including on older servers.

For protocol v1, `serve` advertises `supports_settle_target=true` in `ping`
when the backend implements the method. Each `settle_target` request carries
`proprio`. The reply carries `target`. Only joint runs with warmup require
this capability. Upgrade older servers for these runs. The client has no
local fallback.

For remote joint runs, `--resume` requires the same warmup tick count.
Use a new `--out` if you change the count, if a trial lacks the count, or
if the evaluator held body positions locally during warmup. You can resume
older trials that recorded zero ticks with `BHP_SETTLE_TICKS=0`.

Set the server address in the evaluator shell. Run the command that matches
the server's action space.

```bash
export BHP_REMOTE_ENDPOINT=tcp://127.0.0.1:5555
bhp-infer --policy behavior_humanoid_policy.serving.remote:load \
  --activity make_coffee --out ./runs/remote-sonic --workers 1
bhp-infer --controller behavior_humanoid_policy.serving.remote:load \
  --activity make_coffee --out ./runs/remote-joint --workers 1
```

Any custom factory can omit `--checkpoint` if you pass `--out`. The factory
then receives the output path and runs at 50 Hz by default. Each ZMQ server
holds one session. Use one server per job and one worker per server.
`BHP_REMOTE_TIMEOUT_S` defaults to 120 seconds. `--dry-run` skips the connection.

## Launch settings

### Migrate existing commands

| Previous option | Use now |
|---|---|
| `--backend lerobot` | `--policy lerobot`, or name the trained policy |
| `--policy-device` | `--device` |
| `--bh-repo-root`, `--repo-root` | `BH_REPO_ROOT`, `BHP_REPO_ROOT` |
| `--eval-python`, `--isaac-python`, `--decoder` | `EVAL_PYTHON`, `ISAAC_PYTHON`, `SONIC_DECODER` |
| `--action-steps`, `--inference-steps` or `--denoising-steps` | YAML `action_steps`, `inference_steps` |
| `--video-fps`, `--render-backend`, `--body-control` | YAML `video_fps`, `render_backend`, `body_control` |
| `--wrist`, `--no-wrist` | YAML `wrist: true` or `wrist: false` for built-ins |
| `--embodiment` | Omit it. The simulator uses the standard G1. |

See [interpreter overrides](#interpreter-overrides) for the Python settings.
For SONIC, the launcher looks in `$BH_REPO_ROOT/assets/SONIC_ckpts/model_decoder.onnx`,
then `assets/ckpts/sonic/model_decoder.onnx`. Set `SONIC_DECODER` for another path.

Local runs use `XDG_CACHE_HOME` or `~/.cache` unless you set `CACHE_ROOT`
or `DATA_ROOT`. XR1 and DreamZero keep model files under `checkpoints/`.

### Interpreter overrides

The defaults need no exports for either Python executable. If you use a
separate installation, set only the variables you need. The launcher checks
each row from left to right. Use absolute paths for Python executables.

| Process | Python executable | Conda environment | Default |
|---|---|---|---|
| Evaluator | `EVAL_PYTHON` | `EVAL_CONDA_ENV` | [Policy-specific evaluator](#rollout-environments) |
| Renderer | `ISAAC_PYTHON` | `ISAAC_CONDA_ENV`, then `BH_CONDA_ENV` | `bh` with Isaac Sim |

With no evaluator override, GR00T checks `GR00T_PYTHON`, then
`GR00T_CONDA_ENV` (default `gr00t`). Ψ₀ checks `PSI0_PYTHON`, then
`$PSI0_ROOT/.venv/bin/python`.

To restore automatic selection, unset any `EVAL_PYTHON`, `EVAL_CONDA_ENV`,
`ISAAC_PYTHON`, or `ISAAC_CONDA_ENV` overrides from earlier runs.
Keep `BH_CONDA_ENV` if you renamed the simulator environment.

If you already use separate environments for ACT, you can keep either or
both. Run only the line for each environment you want to keep.

```bash
export EVAL_PYTHON="$(conda run -n bh_eval python -c 'import sys; print(sys.executable)')"
export ISAAC_PYTHON="$(conda run -n bh_render python -c 'import sys; print(sys.executable)')"
```

To create a separate ACT evaluator, use `scripts/setup_eval_env.sh --name bh_eval --bh-repo "$BH_REPO_ROOT"`.
Never use `--force` on a training environment.
[The standalone renderer installer](../scripts/setup_isaac_render_env.sh)
creates `bh_render` if needed.

### Reuse rollout settings

[deploy.yml](../src/behavior_humanoid_policy/policy/deploy.yml) sets the shared
defaults (seed 0, 20 trials) and the few policy settings that differ from
the checkpoint. Choose a task with `--activity`. No task is selected by default.

| Policy | Actions per prediction | Denoising steps |
|---|---|---|
| ACT | Checkpoint, 1 with temporal ensembling | — |
| Diffusion | Checkpoint | Checkpoint |
| pi0.5 | 25 | Checkpoint |
| GR00T | 20 | — |
| Psi0 | Model horizon | 10 |
| XR1 | 30 | — |
| DreamZero | 16 | — |

Set `action_steps` to execute fewer actions per prediction. Keep it within
the model horizon. ACT with temporal ensembling requires a value of 1.
Set `inference_steps` for Diffusion, pi0.5, or Psi0. Both keys require
a named training policy.

Save a subset of settings in a local file such as `rollout.yaml`.
Older files with `renderer: isaac` still work. Omit this field in new files.

```yaml
activity: make_coffee
n_tries: 3
seed: 7
action_steps: 8
inference_steps: 4
```

This preview uses seed 12 for the first trial.

```bash
bhp-infer --policy diffusion --checkpoint /path/to/checkpoints/100000 \
  --config rollout.yaml --out /path/to/new-rollout --seed 12 --dry-run
```

CLI flags override `--config`, then environment variables, then the packaged
defaults. A custom file can also use the `policies` mapping from `deploy.yml`.
A top-level step setting takes precedence over the selected policy's entry.
There is no working-directory config lookup. The shipped YAML uses flow syntax
readable by standalone Python. Custom files and block syntax require PyYAML.

Keep the training rate with the checkpoint. For ACT, Diffusion and pi0.5, copy
`pretrained_model/dataset_fps.json` with the weights. GR00T and Psi0 save
`dataset_fps.json` in the training output directory. XR1 and DreamZero use their native metadata.
Remove any old `POLICY_HZ` environment setting before launching a rollout.

If an older GR00T or Psi0 checkpoint lacks the rate, restore the converted dataset
at the path in the training config. If you know the exact training rate after frame
skipping, you can instead save `dataset_fps.json` beside GR00T's `config.json`
or Psi0's `run_config.json`. Use a positive integer, for example `{"fps": 25}`
for 25 Hz. Keep this file out of the dataset.

Slurm accepts `--config` after the script name. Its launcher `python3` needs
PyYAML for custom YAML files. Slurm rejects any selected problem that conflicts
with `BHDDL_PROBLEM`.

For YAML, use the keys above and the options in the table below except
`resume`. Replace hyphens with underscores and drop the leading `--`.
Use integers for counts, seeds, and playback rate, and booleans for
`video` and `wrist`. Keep checkpoint paths and factory names out of YAML.

### Slurm and environment variables

The Slurm adapter runs the same planner. Submit it from the policy checkout.
Select a partition, account and GPU for your cluster.

```bash
mkdir -p logs
POLICY_BACKEND=lerobot CHECKPOINT=/path/to/checkpoints/100000 \
  ACTIVITY=make_coffee OUT_DIR=/path/to/new-rollout \
  N_TRIES=1 SEED=7 sbatch slurm/sbatch_rollout.sh
```

The shell defaults to `POLICY_BACKEND=lerobot` for ACT, Diffusion, and pi0.5.
For another built-in policy, set `POLICY_BACKEND` to its name.
The [interpreter overrides](#interpreter-overrides) also apply to Slurm.
Set `DATA_ROOT` for shared caches or `CACHE_ROOT` for the cache itself. XR1 also needs `XR1_HOME` or
`DATA_ROOT`. Use `BHP_EXTRA_ARGV` for a JSON array of extra arguments.
Legacy `EXTRA_ARGS` accepts shell quoting. Neither format expands globs.

| Local option | Environment | Default |
|---|---|---|
| `--activity` | `ACTIVITY` | Required |
| `--n-tries`, `--seed` | `N_TRIES`, `SEED` | 20, 0 |
| `--max-ticks` | `MAX_TICKS` | 5x the task's mean teleop duration ([task budget](../src/behavior_humanoid_policy/rollout/task_budgets.py)) |
| `--video`, `--no-video`, YAML `video_fps` | `VIDEO`, `VIDEO_FPS` | 1, 50 |
| YAML `wrist` | `BHP_ROLLOUT_WRIST` | Automatic for built-ins, required for custom runs |
| `--device`, YAML `render_backend` | `POLICY_DEVICE`, `RENDER_BACKEND` | `cuda:0`, `egl` |
| `--workers` | `ROLLOUT_WORKERS` | 1 |
| YAML `body_control` | `BODY_CONTROL` | Custom selectors choose `sonic` or `joint` automatically |
| `--resume`, `--no-resume`, `--bhddl-problem` | `RESUME`, `BHDDL_PROBLEM` | 0, 0 |

`render_backend` selects the MuJoCo offscreen graphics context (`MUJOCO_GL`).
Isaac supplies RGB images in all cases.

Without `--max-ticks`, each trial runs for five times the task's mean
teleoperation duration, rounded up to 100 control ticks. An activity without a
measured budget needs an explicit `--max-ticks`. Runs recorded under the earlier
fixed default resume only with that value: pass `--max-ticks 2000`.

Leave `BHP_ROLLOUT_WRIST` unset for checkpoint detection. The values `1` and
`0` force wrist cameras on and off. Only Isaac with the standard robot supports
wrist cameras. Forcing them off for a wrist checkpoint can crash the trial.
Check `aggregate.crashed` in `metrics.json` even when the command exits 0.

Set `HOME` or an existing `CLUSTER_HOME`.
Rollouts use one worker by default. Set `--workers`, `workers` in YAML or
`ROLLOUT_WORKERS` to run trials in parallel. The worker count cannot exceed
the number of trials. XR1 and DreamZero require one worker. Dry runs skip GPU detection.

Use a fresh output directory. To retry crashed or missing trials, use `--resume`
with the same checkpoint, controller, activity, seed, problem and trial count.
Resume a parallel evaluation with parallel workers. The launcher checks previous
trial records, including finished workers, before starting new trials.
Use the same logical checkpoint path, including any symlink. Keep its target
and weights unchanged. The launcher compares paths and recorded settings,
and cannot detect an in-place replacement of the weights or code.
For custom runs, resume also checks the factory name, action space,
interface version, camera set, and update rate.

`--dry-run` leaves output and status untouched in both modes. The local
CLI also previews on `BHP_DRY_RUN=1`. Use `--no-dry-run` to override that
setting. The legacy shell variable alone still writes a log and status.
Only resume appends to `rollout.log`. A fresh start replaces the previous
preview log. The launcher rejects linked logs.

Point `BHP_STATUS_DIR` at a dedicated directory outside `OUT_DIR` to
receive `status.json` even when the checkpoint, rate or extra arguments
fail validation. Avoid symlinks in the status path. With no independent
directory, a rejected run leaves the previous results intact. Argument
syntax errors occur before job setup. For cancellation, signal the launcher
or its job's private process group. SIGKILL cannot write a final status.
For a hard stop, kill the entire private job group. Targeted TERM and INT
also clean up descendants on Linux with readable procfs and pidfd support.

For a full evaluation, use [checkpoint selection](training.md#checkpoints-and-resume)
and run each chosen checkpoint on each task. Use 20 trials per task at 50 Hz.
The launcher applies the
[task budget](../src/behavior_humanoid_policy/rollout/task_budgets.py) by default,
for example 9200 ticks for `clean_up_desktop`.

For XR1 or DreamZero, request two GPUs with `sbatch --gres=gpu:2`.
The script requests one by default. Keep the renderer and evaluator on
`cuda:0`. Set `XR1_SERVER_DEVICE=cuda:1` or `DREAMZERO_SERVER_DEVICE=cuda:1`
for the model server.

## What the policy sees

The following settings apply to built-in policies. Custom models use the
[factory observations](#implement-the-factory).

- **Cameras.** The checkpoint selects the left eye, both eyes or the left eye
  and two wrist cameras. Isaac renders the views and the evaluator uses the
  checkpoint's image geometry. Keep the matching G1 model and camera assets.
- **Control.** The policy predicts at the rate recorded during training.
  SONIC runs at 50 Hz and can execute queued actions between predictions.
  A control update does not necessarily mean the model produced a new chunk.
- **Language.** The evaluator fills the [full-task instruction](stage_language.md)
  once after reset using the objects in the scene. The prompt stays fixed
  throughout the trial.
- **Appearance.** Trial seeds determine texture choices. The render server
  receives the trial's texture sets on reset. Check `provenance.texture_sets`,
  `provenance.ego_render` and `provenance.eyes` in the trial record.

## Private runtime files

Slurm uses `scripts/rollout_isolated_job.sh` for each live rollout. It puts
sockets and temporary files under `/dev/shm` and saves compiler caches, Isaac
settings and logs under `runtime-<jobid>-<restart>` in the output directory.
Isaac uses the first assigned GPU unless `BH_ISAAC_GPU` is set.

The adapter replaces its shell process with Python before evaluation. A running
rollout never reads more lines from `sbatch_rollout.sh`.

Parallel workers get their own temporary and runtime directories. The runtime directories are
private, while videos and metrics keep the job's output umask and inherited ACLs. Small
temporary files use host RAM and count toward the job's memory. Nothing in shared caches or
other users' files is deleted.

## Reading the results

For the [ACT quick start](quickstart.md#evaluate-a-checkpoint), check the
trial before interpreting the score. The launcher can exit successfully
even if a trial crashed.

```bash
python - "$run/rollout" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
stats = json.loads((root / "metrics.json").read_text())["aggregate"]
if stats["crashed"]:
    raise SystemExit(f"Trial crashed. Check {root / 'rollout.log'}")
trial = json.loads((root / "trials/trial_0000/trial.json").read_text())["result"]
print("New action chunks", trial["fresh_policy_chunks"])
print("Task success", trial["success"])
print("Final progress", trial["final_progress"])
PY
```

One or more new action chunks confirm that ACT made a prediction.
`success` tells you whether the G1 finished the task. For `make_coffee`,
`final_progress` gives the fraction of stages complete at the end of the trial.

For a learned policy, look in `trials/trial_0000/trial.json` under `result`.
`fresh_policy_chunks` counts new model predictions. `policy_updates` also
counts actions taken from a previously predicted chunk. `sonic_updates`
counts low-level control steps. A long chunk can supply several actions
before the model runs again. For custom models, the evaluator counts
each `step` call as a fresh prediction. Joint runs report zero `sonic_updates`.
The trial's `rollout.npz` stores `rollout_body_target` in place of SONIC tokens.

`metrics.json` is rewritten after each complete trial. An episode with `success=false` is a
valid result; a crashed process with no completed trial is not a 0% success rate. Runtime
files are kept for diagnosis, so use a new `OUT_DIR` when retrying a failed evaluation.

Each trial has its own directory, and `OUT_DIR` itself keeps only the summaries:

```text
OUT_DIR/
  metrics.json  summary.svg  rollout.log  status.json  slurm-<job>.out/.err
  trials/trial_<index>/
    rollout.npz        the teleop episode columns, the replay columns and the rollout's own
    trial.json         its result row and what it ran
    robot.mp4          the stereo robot view
    third_person.mp4   the follow camera
```

`<index>` counts over the whole evaluation. With parallel workers each one also keeps its own
records under `workers/<first index>/`: `trials/` hardlinks their data and videos, and its
`trial.json` is a copy whose result row has the evaluation-wide index and video paths. The record
format is in `rollout/recording.py`.

When a trial crashes, the recorder saves its traceback and adds the trial to
`episodes` with `termination_reason: "exception"`. The crash counts toward
`aggregate.crashed` and `crashed_trials`. It does not count toward attempts or
the success rate. The job log prints `CRASHED=<n>`.

Three consecutive crashes stop evaluation. A `StageLanguageError` stops it
immediately so the results cannot silently exclude seeds with missing object
names or invalid layouts. The log prints `evaluation stopped by a language error`
and `status.json` records exit code 1. Fix the error before resuming. A resume
reruns the failed trial with the same seed.

If a serial run stops
before writing `metrics.json`, `--resume` requires trial records with matching
checkpoint, controller, problem, task, seed, trial count, budget and renderer.
If the records are incomplete or a parallel run has no root metrics, use a
fresh `OUT_DIR`. To fill in crashed trials, submit the same evaluation again with `RESUME=1` and the same `OUT_DIR`: the trials
that finished there are kept, the crashed and missing ones run again with their own seeds, and
`metrics.json` then covers all `N_TRIES`. Keep the same BHDDL problem and
output directory when resuming an evaluation.
