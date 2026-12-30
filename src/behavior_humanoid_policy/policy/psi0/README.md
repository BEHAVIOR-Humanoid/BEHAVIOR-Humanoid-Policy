# Ψ₀ (Psi-0)

`psi0` finetunes [USC PSI Lab's Ψ₀](https://github.com/physical-superintelligence-lab/Psi0)
(arXiv 2603.12263, Apache-2.0) on the same 80-D SONIC action space. Ψ₀ drives whole-body
control through **SONIC**, the controller this project's data is already built on, and its
SONIC action label splits at indices **64 and 78** — latent SONIC (64), hand joints (14),
optional neck (2). That is exactly this repo's `sonic_token(64) + hand_left(7) +
hand_right(7) + neck(2)`, in the same order. Ψ₀ even ships a production recipe at this
width (`finetune-sonic-neck-realsense.sh`, `--model.action-dim=80`); we differ from it only
in `odim` (48 vs 45, our extra `projected_gravity`) and `action_chunk_size` (50 vs 30, to
keep a 1.0 s horizon at 50 Hz).

The launcher runs Ψ₀ in a separate virtual environment for Python 3.11, PyTorch 2.7.0,
`datasets==3.6.0`, and the upstream LeRobot fork. The launcher uses Python 3.12 in `bh_policy`.

Ψ₀ reads LeRobot v2.0 with split action columns.
`bhp-train` converts LeRobot v3.0 downloads automatically.

| File | What it is |
| --- | --- |
| [`train.yaml`](train.yaml) | Training defaults and multi-task overrides |
| [`train_adapter.py`](train_adapter.py) | The launch command, the dataset and checkout preflight |
| [`convert.py`](convert.py) | LeRobot v3.0 to v2.0 with `bhp-convert-psi0` |
| `eval_adapter.py` | The rollout shim, run in the Ψ₀ `.venv` |
| `image_geometry.py` | The resize/crop geometry a checkpoint was trained with |
| `setup_env.sh` | Builds the checkout, its `.venv`, `.env` and weights |
| `patches/` | Our changes to the Ψ₀ checkout |

## Upstream and environment

Run setup from the Policy repo root. It clones Ψ₀ into `../Psi0`, creates
`../Psi0/.venv`, and downloads about 5.8 GB of weights to `checkpoints/psi0/`.

```bash
scripts/setup_env.sh --policy psi0
conda activate bh_policy
```

Setup uses uv to install Python 3.11 if needed. To supply your own interpreter,
export `UV_PYTHON=/path/to/python3.11` before setup. Keep that interpreter installed.
If the Python link is broken or DreamZero uses the same checkout, set
`PSI0_ROOT` to a fresh directory and rerun setup.

The default `PSI0_HOME` is `checkpoints/psi0`, or `$DATA_ROOT/psi0_home` if you set `DATA_ROOT`.
The Qwen processor cache is under `$PSI0_HOME/cache/huggingface`.
To reuse weights, set `PSI0_CHECKPOINT_ROOT` to the parent of `psi0/`.
Keep path overrides set for setup, training, and rollout.

The launcher runs `.venv/bin/python -m torch.distributed.run`. To use a different
environment with the Ψ₀ dependencies installed, set `PSI0_PYTHON` to its Python executable.

## Data

To choose the conversion directory yourself, run the optional preparation step.

```bash
v3="$PWD/behavior-humanoid/Office/make_coffee"
bhp-dataset --policy psi0 --dataset "$v3" --output-dir /path/to/new/psi0
```

The converter renames the left eye to `observation.images.egocentric` and keeps
`observation.images.wrist_left` and `observation.images.wrist_right`. Training
uses these three views in that order. The right eye stays in the v3.0 dataset.

By default, `--val_fraction 0` uses every episode for training and computes
`meta/stats_psi0.json` across all episodes. Training ignores old `_val`
directories when the manifest declares no split. The recipe disables validation
with `eval_freq=0`. Without a validation split, Ψ₀ evaluates on the training set
if you enable validation.

To reserve the last 10% of episodes for validation, choose a fresh output path
and run both commands. The converter writes the split to a sibling directory
named `psi0_split_val`. **Set `PSI0_HOLDOUT_VAL=1` when you train.** Otherwise,
Ψ₀ includes the validation episodes in training too.

```bash
dataset=/path/to/new/psi0_split
bhp-convert-psi0 --input "$v3" --output "$dataset" --val_fraction 0.1 &&
	PSI0_HOLDOUT_VAL=1 bhp-train --policy psi0 --dataset "$dataset" \
		--output-dir /path/to/new/run/train -- --train.validation_steps 500
```

Keep the train and validation directories together. Training checks both
manifests and stops if the declared split is missing or belongs to another
conversion. Use a fresh output directory when changing `--val_fraction`.

## Training

`bhp-train --policy psi0` trains Ψ₀ with settings from [`train.yaml`](train.yaml).

Use the [direct launch example](../../../../docs/training.md#launch-directly) with
`--policy psi0`. Set `--dataset` to a [task directory, scene directory, or dataset root](../../../../docs/datasets.md#layout).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).
The recipe uses four GPUs. Pass `--num-gpus 2` to launch two processes and size
the step budget for two GPUs. Add `--slurm` to request those GPUs through Slurm.
Without `--num-gpus`, a nonempty `PSI0_NPROC_PER_NODE` overrides the recipe.
With 400 samples per GPU and two accumulation steps, one optimizer update
consumes 3,200 samples on four GPUs or 1,600 on two GPUs.

The pinned Psi0 `src/psi/trainers/finetune.py` uses `prefetch_factor=4`,
`persistent_workers=True`, and `pin_memory=True`.
`setup_env.sh` applies the loader patch that maps `num_workers` to
`--data.num_workers`. Training defaults to 8 workers per GPU.
Pass `-- --data.num_workers=2` to use two. Persistent workers require at least one worker.

Four things that are load-bearing and easy to get wrong, all enforced by the recipe or its
preflight:

- **`finetune_sonic_psi0_config`, never `finetune_real_psi0_config`.** The "real" variant
  hardcodes `assert ...shape[-1] == 36`, and validation, once enabled, runs on the first
  step, so at `action_dim=80` it dies minutes in.
- **`stat-path` must be absolute.** `SonicActionStateTransform` is not an
  `ActionStateTransform`, so `LerobotDataConfig.load_stats` skips it and the only loader is
  its own `model_post_init`. A path that misses returns *silently* and training dies at the
  first batch.
- **`--train.warmup_ratio None`** must accompany `warmup_steps`: `warmup_ratio` defaults to
  0.05 and `check_warmup` rejects having both set.
- **No bake script**, unlike pi0.5. Ψ₀ re-initializes the action head itself when its shape
  differs from the pretrained header's (~405k params, 0.08%). The log line `action header
  size mismatch, only loaded transformer blocks` is **expected**; `slurm/sbatch_train_lerobot.sh`
  warns when it is *absent*, since that would mean the dims silently matched.

## Checkpoints

Ψ₀ checkpoints are `accelerate save_state` directories (~10 GB each) under
`<output_dir>/finetune/<run_name>/checkpoints/ckpt_<step>`. Use a local Ψ₀ dataset.

## Rollout

Rollout runs against an **unmodified, shared** Behavior-Humanoid checkout — the same one
ACT, diffusion and pi0.5 use. `eval_adapter.py` is a shim: it
rebinds the four LeRobot-specific names in `policy_eval_sync` and calls its `main()`, so
SONIC decoding, env stepping, the scheduler, metrics, videos and the SVG are upstream's
code, untouched.

That is deliberate, and it is the whole reason there is no fork of the simulator repo:
every policy then evaluates against the **same** `env.py`, the same `bhddl` submodule and
the same scene assets, so their success rates are actually comparable. A private fork
pinned to a different commit quietly breaks that comparison, and has to be rebased
forever.

```bash
export BH_REPO_ROOT=/path/to/Behavior-Humanoid
bhp-infer --policy psi0 \
  --checkpoint /path/to/run/checkpoints/ckpt_6000 \
  --activity pick_grocery_from_left_shelf_to_cart --out /path/to/new-rollout --dry-run
```

For a [Slurm rollout](../../../../docs/rollout.md#slurm-and-environment-variables),
set `POLICY_BACKEND=psi0`. Both launchers select the training checkout's
`.venv` automatically. See [interpreter overrides](../../../../docs/rollout.md#interpreter-overrides)
for custom paths.

[Prepare the simulator](../../../../docs/quickstart.md#prepare-the-simulator)
and skip the shared evaluator installer. Isaac Sim renders in `bh`.
Training setup already installs `mujoco` for simulation and `onnxruntime-gpu`
for SONIC in the Ψ₀ environment.

One consequence of installing them with `uv pip` rather than adding them to Ψ₀'s lockfile:
a later bare `uv sync` **prunes** packages the lock does not list, so it removes these and
flash-attn. Re-run `setup_env.sh` afterwards, or use `uv sync --inexact`.

The launcher adds `behavior_humanoid` and `bhddl` to `PYTHONPATH` from
`BH_REPO_ROOT`. This avoids writing `.egg-info` into the shared simulator checkout.

The cost of rebinding is that it binds to four upstream names. They are checked at import
(`eval._bind`), so a rename fails loudly rather than silently evaluating the wrong
thing — that check is the thing to keep an eye on when the simulator repo moves.

Four differences from a LeRobot rollout, all enforced rather than assumed:

- **Training rate.** Keep `dataset_fps.json` in the training output directory for rollout.
- **The checkpoint is a run directory, not a LeRobot four-file checkpoint.** Pass either
  `<run>/checkpoints/ckpt_<step>` or `<run>` itself; the script checks for `argv.txt` and
  `run_config.json`, which is what Ψ₀'s loader actually reads.
- **Image geometry follows the saved checkpoint.** New Ψ₀ conversion and training
  default to 224×224. Isaac rollouts resolve resize/crop geometry from
  `run_config.json` before rendering. Older checkpoints keep their saved settings,
  including 240×320; scalar resize preserves the native camera aspect ratio.
- **The state is normalized before the model sees it.** Training min-max scaled the 48-D
  state to [-1, 1] (`normalize_state`), and `Psi0Model` feeds it straight into a linear
  layer, so the runtime passes the sim state through Ψ₀'s own `Server._prepare_states` with
  the run's saved bounds. Rollouts before this fix fed the raw state.

Ψ₀'s RTC (real-time chunking) is deliberately **off** in the evaluator. RTC hides
inference latency, and `policy_eval_sync` has no wall-clock rate limiter — success is
counted in simulation ticks — so it would change nothing about the score.
