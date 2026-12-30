# Training

Run `bhp-train` in `bh_policy` to start the trainer on this machine.
Add `--slurm` before `--` to submit one batch job instead.
`python -m behavior_humanoid_policy.train` accepts the same options as `bhp-train`.
If an older editable install still points to the previous launcher, run
`python -m pip install -e .` from the repo root in `bh_policy` to refresh `bhp-train`.
To check this checkout without reinstalling, run
`PYTHONPATH="$PWD/src" python -m behavior_humanoid_policy.train --help` from the repo root.

## Prepare the trainer

If you installed the policy with [`./bh`](../README.md#set-up-training-environment), skip the manual installer.
For manual setup, run `scripts/setup_env.sh --policy NAME` from the repo root with conda available.
Use Python 3.12 or newer for the Policy package. The script creates or reuses
`bh_policy` (Python 3.12 by default) for conversion and the launchers, then installs the
selected policy's dependencies. Add `--dry-run` to preview the steps before installing.
Each upstream installer manages its own pins, patches and downloads. For policies that
build CUDA extensions, use a machine with the CUDA toolkit and enough disk space.

For cluster jobs, set absolute paths on storage accessible to the training node.
Keep `--output-dir` and the [dataset cache](datasets.md#dataset-cache) outside the input dataset.
If the installer fetches gated assets, authenticate with Hugging Face first.
Keep tokens out of shared caches and logs.

```bash
export DATA_ROOT=/path/to/data OUTPUT_ROOT=/path/to/runs
mkdir -p "$DATA_ROOT" "$OUTPUT_ROOT"
df -h "$DATA_ROOT" "$OUTPUT_ROOT"
```

### Model requirements

| `--policy` | Environment and setup requirements |
|---|---|
| `act`, `diffusion` | Both use LeRobot in `bh_policy`. The base setup covers both. |
| `pi05` | [Get PaliGemma access](#prepare-the-pi05-base) first. Setup installs `lerobot[pi]` and prepares the default base checkpoint. |
| `gr00t` | Creates the `gr00t` conda env and patches `../Isaac-GR00T`. Follow the [backbone and tokenizer instructions](../src/behavior_humanoid_policy/policy/gr00t/README.md#upstream-and-environment) for `nvidia/Cosmos-Reason2-2B`. |
| `psi0` | Builds [`../Psi0/.venv`](../src/behavior_humanoid_policy/policy/psi0/README.md#upstream-and-environment) and downloads the weights. |
| `xr1` | Builds [`../Xiaomi-Robotics-1/.venv`](../src/behavior_humanoid_policy/policy/xr1/README.md#upstream-assets-and-setup) and verifies or downloads the weight bundle. |
| `dreamzero` | Builds [`../Psi0-DreamZero/.venv-dreamzero`](../src/behavior_humanoid_policy/policy/dreamzero/README.md#setup) and downloads DreamZero-AgiBot and the UMT5 tokenizer. |

If you use a custom `CONDA_ENVS_PATH`, set `GR00T_PYTHON` to the absolute path
of the Python executable in the `gr00t` environment before training GR00T.

Activate only `bh_policy`. The launcher starts the selected trainer in its own environment.
For Psi0 and DreamZero, setup uses uv to install Python 3.11 when needed.
Keep the interpreter installed while either virtual environment links to it.
The two trainers use different upstream revisions. Keep their checkouts and caches separate.
If you override a path, use the same setting for training and rollout.

### Prepare the pi0.5 base

Request [PaliGemma access](https://huggingface.co/google/paligemma-3b-pt-224) and run `hf auth login` or set `HF_TOKEN` before setup.
See [pi0.5 setup](../src/behavior_humanoid_policy/policy/pi05/README.md#setup) for checkpoint options.
Allow about 14 GB per checkpoint for the widened base and the default `new_projections` variant.

## Train one policy

Use the [training commands](../README.md#policy-training) for a task, a scene, or the full dataset.
For the examples below, [download the data](datasets.md#prepare-a-local-dataset-for-training) to `./behavior-humanoid` or substitute your local path.

The launcher prepares native formats automatically. You can also pass the
result of [manual conversion](datasets.md#optional-manual-preparation).
These single-node recipes use large batches. Check GPU memory on a short run before scaling up.

| `--policy` | Trainer format | GPUs | Task / merged epochs | Save interval flag after `--` |
|---|---|---:|---|---|
| `act` | LeRobot v3.0 | 4 | 60 / 60 | `--save_freq` |
| `diffusion` | LeRobot v3.0 | 4 | 100 / 100 | `--save_freq` |
| `pi05` | LeRobot v3.0 | 8 | 20 / 4 | `--save_freq` |
| `gr00t` | GR00T v2.1 | 4 | 20 / 15 | `--save-steps` |
| `psi0` | Psi0 v2.0 | 4 | 20 / 20 | `--train.checkpointing_steps` |
| `xr1` | Packed XR1 | 4 | 15 / 6 | `--save_freq` |
| `dreamzero` | GR00T v2.1 | 4 | 6,000 steps | `--save_steps` |

### Launch directly

Choose a GPU count that fits your machine. On a managed cluster, get an allocation first.
Direct training needs no Slurm commands or `DATA_ROOT` when you supply paths.
For a new run, create **only the parent directory**. LeRobot requires the
`train` child to be absent. With `--output-dir "$run/train"`, pi0.5 records
its action initialization in `$run/train.pi05_init.json`.

```bash
dataset="$PWD/behavior-humanoid/Office/make_coffee"
run=$(mktemp -d "${OUTPUT_ROOT:?}/coffee-act.XXXXXXXX") && (
  set -o noclobber
  args=(--policy act --dataset "$dataset" --output-dir "$run/train" --job-name "${run##*/}")
  echo "Training log: $run/train.log"
  bhp-train "${args[@]}" --dry-run &&
    PYTHONUNBUFFERED=1 bhp-train "${args[@]}" > "$run/train.log" 2>&1
)
```

The preview goes to the terminal. Unbuffered output keeps the launch command and process
count near the top of `train.log`. In another shell, run `tail -f` on the printed path.
Direct redirection preserves the exit code and `noclobber` refuses an existing log.
For a fresh attempt rerun the whole block with a new parent.

A direct launch writes no `train/status.json` and skips the wrapper's
pi0.5 log check. Discard a pi0.5 run if the log says
`Returning model without loading pretrained weights`, even if training exited successfully.

`--dry-run` reads metadata and prints the trainer command without creating the output directory.
Only a real run checks trainer dependencies and starts training.
The default policy is `diffusion`. Use `--dataset` to select a local directory.
To pin a dataset version, pass `--revision` to `hf download` when you download it.

### Training options

Run `bhp-train --help` for common and advanced options.
Pass these options before `--` to override the selected recipe for one run.

```bash
bhp-train --policy act --dataset "$dataset" --num-gpus 1 --batch-size 32 \
  --epochs 12 --save-every 2000 --seed 0 --dry-run
```

| Option | Meaning |
| --- | --- |
| `--num-gpus N` | Run N processes on one machine. With `--slurm`, request N GPUs. Use `CUDA_VISIBLE_DEVICES` to select local devices. |
| `--batch-size N` | Samples per GPU per forward pass. For GR00T the launcher multiplies N by the GPU count to set the global batch. |
| `--epochs E` | Train for E passes over the data. See [step calculation and rounding](#training-length-in-epochs). |
| `--steps N` | Set the total optimizer updates, including completed steps on resume. This overrides the YAML epoch budget. |
| `--resume-from PATH` | Continue training from a [checkpoint with trainer state](#checkpoints-and-resume). |
| `--save-every N` | Save a checkpoint every N optimizer updates. |
| `--wandb` | Enable [W&B logging](#logging-wb) for this run. Default is off. |
| `--seed N` | Pass a nonnegative seed to the trainer. GR00T does not expose a seed and rejects this option. |

Choose either `--epochs` or `--steps`. To use recipe defaults, omit both.
Check the process count, per-GPU batch, effective batch and step target in the dry-run output.
A Slurm preview shows `steps=deferred` when epoch sizing needs metadata unavailable on this machine.
Use `--` for trainer-specific overrides. Specify each setting once across both parts of the command.
For example, preview a separate pi0.5 experiment after preparing the `new_expert` variant.

```bash
pi_run=$(mktemp -d "${OUTPUT_ROOT:?}/coffee-pi05.XXXXXXXX") &&
bhp-train --policy pi05 --dataset "$dataset" --output-dir "$pi_run/train" \
  --job-name "${pi_run##*/}" --dry-run \
  --epochs 12 --save-every 2000 -- --action_init new_expert
```

## Submit the same training through Slurm

Use an editable install in a shared checkout. The job must see your current directory,
the checkout, the dataset and the output paths. Export `DATA_ROOT` for the job's caches.
The wrapper activates the `bh_policy` conda environment by default. Set `CONDA_ENV`
to use a different one. Use `--device auto` or `--device cuda` for GPU jobs.
The compute node merges and converts datasets on demand.
Set `BHP_DATASET_CACHE` to a writable directory visible from that node.

The script defaults to 16 CPUs per task and 100 GB of memory. Slurm supports
[`SBATCH_MEM_PER_NODE` and `SBATCH_CPUS_PER_GPU`](https://slurm.schedmd.com/sbatch.html#SECTION_INPUT-ENVIRONMENT-VARIABLES).
It has no `SBATCH_CPUS_PER_TASK` input. Command-line options override environment
variables. For a specific GPU type, CPUs per task or other custom resources,
[submit the wrapper by hand](#submit-the-wrapper-by-hand).

```bash
dataset="$PWD/behavior-humanoid/Office/make_coffee"
run=$(mktemp -d "${OUTPUT_ROOT:?}/coffee-slurm.XXXXXXXX") && (
  args=(--slurm --policy act --dataset "$dataset" --output-dir "$run/train" --job-name "${run##*/}")
  bhp-train "${args[@]}" --dry-run &&
    bhp-train "${args[@]}"
)
```

`--slurm --dry-run` previews the submission without running `sbatch` or creating
output directories. A real submission returns the exit code of
`sbatch`. The job runs the same Python launcher with the wrapper's dataset checks,
logging and checkpoint checks. Look for `bhp-<policy>-<job id>.out` and `.err` in the
submission directory. With the example above, inspect `$run/train.log` and
`$run/train/status.json` for the training result. Without `--output-dir`, the wrapper
names the output under `outputs_lw/train/` using the Slurm job ID.
If setup fails before the trainer creates its output, check the error log for
`train.failed.*/status.json` beside the requested `train` directory.
You can retry the same path while it remains absent.

The request uses the same GPU count as the launcher. If you omit `--num-gpus`,
Psi0 and DreamZero check `PSI0_NPROC_PER_NODE` and `DREAMZERO_NPROC_PER_NODE`,
respectively, before falling back to the recipe. Existing scripts can still use
GR00T's `--num-gpus` or XR1's `--num_gpus` after `--`. GR00T's native
`--global-batch-size` must be a multiple of the GPU count.
The wrapper refuses existing LeRobot output directories. It also refuses symlinks
at the output or log path.
Choose a fresh output path for each LeRobot run. The wrapper preserves Psi0's nested
checkpoints on requeue and when resuming into the same directory.

### Submit the wrapper by hand

For custom Slurm options, run `sbatch` on `slurm/sbatch_train_lerobot.sh` directly.
Direct submissions fail if either `DATASET_REPO_ID` or `DATASET_REVISION` has a value,
so unset both as `bhp-train --slurm` does automatically.
Create `logs/` first or specify output and error paths. Set the GPU count explicitly.
The script defaults to one GPU. Set `ACCOUNT`, `PARTITION` and `GPU_TYPE`
for your cluster. Adjust CPU and memory requests to your share of the node.

```bash
dataset="$PWD/behavior-humanoid/Office/make_coffee"
mkdir -p logs
POLICY_TYPE=act DATASET_DIR="$dataset" \
  sbatch --account="$ACCOUNT" --partition="$PARTITION" --gres="gpu:$GPU_TYPE:4" \
    --cpus-per-task=64 --mem=720G slurm/sbatch_train_lerobot.sh
```

The wrapper takes `DATA_ROOT`, `CONDA_ENV`, `POLICY_TYPE`, `DATASET_DIR`, `OUTPUT_DIR`,
and `BHP_RUN_NAME`. Use `BHP_EXTRA_ARGV` for a JSON list of extra tokens or
`EXTRA_ARGS` for a word-split string. The `bhp-train --slurm` command takes these
training options from the CLI and forwards each token after `--` unchanged.

## Recipes and language

`--policy` selects `src/behavior_humanoid_policy/policy/<name>/train.yaml`.
For example, edit [ACT's train.yaml](../src/behavior_humanoid_policy/policy/act/train.yaml)
in an editable checkout and start a new process to preview the command.

```bash
bhp-train --policy act --dataset "$dataset" --dry-run
bhp-train --policy act --dataset "$dataset" --dry-run --batch-size 32 --epochs 12
```

- `training` applies to wrist datasets. GR00T uses a global batch.
  Other policies use a per-device batch. The common CLI option `--batch-size`
  always takes a per-device value.
- `multitask` overrides those settings for merged datasets with multiple activities.
- `constructor` preserves the defaults of direct Python calls to `TrainingConfig()`.
  Edit `training` for both local and Slurm launches.

Each training process uses 8 DataLoader workers by default. To change this count,
edit `training.num_workers` in the policy's `train.yaml`.

Explicit trainer options after `--` override the recipe for one run. To specify a fixed
step budget in YAML, set `epochs: null` and edit `steps`. Single-task runs normally
compute the save interval from the step budget. See [training length](#training-length-in-epochs)
for the calculation. The launcher derives the W&B project from the run name. Supply a
specific project or a resume checkpoint on the command line for that run.
Keep the checked-in values when comparing policies.

pi0.5, GR00T, Psi0, XR1 and DreamZero use one
[full-task instruction](stage_language.md) per episode. ACT and Diffusion ignore text.

GR00T fine-tuning with a
local `--base-model-path` can set `GR00T_STATS_MERGE_WITH_BASE=1` to merge statistics.
The job writes an overlay and records its choice in `gr00t_init.json` beside `train/`.

## Training length in epochs

`steps` counts optimizer updates, so a fixed step count gives a short-episode task many more
passes over its data than a long one. Every recipe accepts `--epochs N` at the top level.
The launcher also accepts the older `-- --epochs N` spelling. It computes the step target as follows.

```text
steps = ceil(epochs x total_frames / effective_batch)
```

The launcher keeps targets under 1,000 steps and rounds larger targets up to a multiple of 1,000.

`total_frames` comes from the dataset's `meta/info.json`. Psi0 counts the validation
split declared in the local Psi0 conversion unless `PSI0_HOLDOUT_VAL=1`.
The table uses each recipe's native fields after overrides.
The effective batch counts all samples consumed by one optimizer update.

| Policy | Effective batch |
| --- | --- |
| ACT, Diffusion, pi0.5 | `batch_size` x `num_gpus` |
| GR00T | `batch_size` (already global) x `gradient_accumulation_steps` |
| Psi0 | `batch_size` x `num_gpus` x `gradient_accumulation_steps` |
| XR1 | `batch_size` x `num_gpus` x `gradient_accumulation_steps` |
| DreamZero | `batch_size` x `num_gpus` x `gradient_accumulation_steps` |

pi0.5's `scheduler_decay_steps` follows the derived steps unless set. Passing both `epochs`
and a step count is an error. The log prints `[train_lerobot] epochs=... -> N steps`. Equal
epochs on a five times larger dataset take five times as long, so check the time limit.

## Checkpoints and resume

### Resume the ACT example

In the [quick start](quickstart.md#train-act) shell, resume from step 10,000
and train for 1,000 more updates. The step target includes the saved steps.
Keep the original dataset and supply a new output directory.

```bash
dataset="$PWD/behavior-humanoid/Office/make_coffee"
continuation=$(mktemp -d "$HOME/coffee-act.XXXXXXXX")
bhp-train --policy act --dataset "$dataset" --output-dir "$continuation/train" \
  --device cuda --num-gpus 1 --batch-size 32 --steps 11000 --save-every 1000 \
  --resume-from "$checkpoint"
cat "$continuation/train/checkpoints/011000/training_state/training_step.json"
```

Expect step 11,000. To continue an interrupted run, select the latest complete
checkpoint and keep the original step target if it is still ahead of that checkpoint.

### Select a checkpoint

Single-task recipes generally aim for five saves. Merged datasets can use a fixed interval.
Use `--save-every N` to override it. Budget space for optimizer state as well as
weights.

For every policy except DreamZero, inspect the run parent. Pass the policy and dataset
for a direct launch.

```bash
python -m behavior_humanoid_policy.checkpoint.selection "$run" --policy act --dataset "$dataset"
```

Check the reported batch and run list before using the epoch estimates.

- For LeRobot the reader multiplies the latest complete checkpoint's saved `batch_size`
  by `--num_processes` from the first 200 lines of its run's Slurm output or `train.log`.
  It assumes one process if that flag is missing. With missing or stale logs, pass the
  actual examples per update, e.g. `--effective-batch 3968` for 992 per GPU on four GPUs.
  Use the same flag for overrides on trainers that fall back to recipe defaults.
- Repeat `--also /path/to/earlier-run` for missing source runs, oldest first. LeRobot
  can echo `--resume=true` and a config path without the source flag the reader follows.
  The report uses one dataset and effective batch for the whole chain. If either changed,
  the combined epoch estimates are unreliable.

Use the last complete checkpoint and the one nearest half its effective epochs for rollout.
Ties go to the earlier step. Old `pipeline_request.json` files and training logs can identify
earlier runs. Archived `run.json` files can supply the camera sizes. An inference-only copy
lacks the optimizer state needed to resume training.

Resume with the same dataset and task prompts. The trainer does not compare
the prompts with the previous run. Use a fresh run parent unless the trainer
resumes in place. Pass `--resume-from "$checkpoint"` before `--`.
Relative paths start in the directory where you invoke `bhp-train`. Use absolute paths
when submitting the shell script by hand. The last column shows the native forms
for existing scripts that pass options after `--`.

| Policy | Checkpoint under `train/` | Native resume |
|---|---|---|
| ACT, Diffusion, pi0.5 | `checkpoints/<step>` with `training_state/` | `--resume_from PATH`, with a target beyond the saved step |
| GR00T | `<job>/checkpoint-<step>` | `--resume_from PATH`, same GPU count and same filesystem for hard links |
| Psi0 | `finetune/<run>/checkpoints/ckpt_<step>` | `--resume_from PATH`, same process count |
| XR1 | `checkpoint-<step>` with `trainer.ckpt/` | Native `--resume PATH` |
| DreamZero | `checkpoint-<step>` with trainer state | `--resume_from_checkpoint PATH` |

To resume DreamZero from the latest complete checkpoint, pass the original
`--output-dir` before `--` and omit the explicit checkpoint path.

For single-GPU GR00T, keep `trainer_state.json`, `optimizer.pt`, `scheduler.pt`
and `rng_state.pth` alongside the model. Multi-GPU training stores the optimizer
as one DeepSpeed shard per GPU under `global_step<step>/`.

XR1 restores the trainer and optimizer. Its data loader cannot restore the
position within an epoch, so a mid-epoch restart can repeat or skip samples.

## State noise

Every recipe adds fresh, independent Gaussian noise to every robot-state dimension during
training: `state_noisy = state_normalized + 0.05 * N(0, 1)`. The standard deviation is in
each policy's normalized units, not 5% of the joint value; for states normalized to [-1, 1]
it is 2.5% of the range. State covers body, hand and neck joints and projected gravity.
Actions and stored datasets are unchanged, and the noise is not clipped.

The launchers install it as a process-local hook (`training/noise.py`): LeRobot after
normalization (before pi0.5's state tokenization), Psi0 on normalized states entering the
model, DreamZero after its state-normalization transform, XR1 after quantile normalization,
and GR00T in its processor hook, after its 20% whole-state dropout. Evaluation and saved
inference processors stay noise-free.

`BHP_STATE_NOISE=0` turns it off; another nonnegative value changes the scale. For GR00T, an
explicit `GR00T_STATE_NOISE` wins. Invoking an upstream trainer directly bypasses the hook.
The effective setting is printed in the training log.

## Logging (W&B)

W&B is off by default for every policy. Add `--wandb` to `bhp-train` before
the `--` separator to enable it. To record a local W&B run without syncing,
set `WANDB_MODE=offline` as well.

```bash
WANDB_MODE=offline bhp-train --wandb --policy act --dataset "$dataset" \
  --num-gpus 1 --batch-size 32 --steps 20
```

LeRobot 0.5.1 prints `Logs will be synced with wandb.` even in offline mode.
For ACT, Diffusion and pi0.5, look for the local run in `<output-dir>/wandb/offline-run-*`.

W&B logs metrics and any image or video diagnostics the trainer produces.
Model checkpoints stay in the training directory. Slurm puts the W&B cache under `DATA_ROOT`.

For online runs, you can set `BHP_WANDB_CREDENTIAL_FILE` to a JSON file with an `api_key`.
Use a regular file owned by the job user with mode 0600. The launcher reads it only
for the training process. Keep credentials out of the repo, job payloads and command lines.
