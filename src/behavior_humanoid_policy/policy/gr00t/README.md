# GR00T N1.7

`gr00t` finetunes [NVIDIA Isaac-GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T)
(`nvidia/GR00T-N1.7-3B`) on the same 80-D SONIC action space, as a `NEW_EMBODIMENT`
fine-tune. The action layout needs no reshaping: GR00T slices one 80-D `action` column into
four named groups by index range, and `sonic_latent(64) + left_hand(7) + right_hand(7) +
neck(2)` is exactly this repo's layout in exactly this order. The [converter](convert.py) writes the ranges to
`meta/modality.json`. Both the converter and the [training adapter](train_adapter.py)
read them from [`sonic_action_ranges`](../../data/schema.py).

Like Ψ₀, GR00T is **not** a LeRobot policy, so it does not run through `lerobot-train`, and
the same two consequences follow — its own environment and its own dataset conversion.

| File | What it is |
| --- | --- |
| [`train.yaml`](train.yaml) | Training defaults and multi-task overrides |
| [`train_adapter.py`](train_adapter.py) | The launch command, the dataset and checkout preflight |
| `_offline.py` | The training entry point for each rank and the tokenizer fix shared with rollouts |
| [`convert.py`](convert.py) | LeRobot v3.0 to v2.1 with `bhp-convert-gr00t` |
| `eval_adapter.py` | The rollout shim, run in the `gr00t` env |
| `modality/gr00t_modality.py` | The `NEW_EMBODIMENT` modality config, alone in its folder because `launch_finetune.py` imports it by stem |
| `setup_env.sh` | Builds the checkout and the `gr00t` env |
| `patches/` | Our changes to the pinned Isaac-GR00T checkout |

## Upstream and environment

One-time setup (clones Isaac-GR00T at the pinned upstream commit as a sibling, applies the
patches in `patches/`, builds the `gr00t` conda env, and adds `mujoco` + `onnxruntime-gpu` so
the same env can run rollouts):

```bash
scripts/setup_env.sh --policy gr00t
conda activate bh_policy
```

**The default backbone is GATED.** `nvidia/Cosmos-Reason2-2B` is publicly *visible* but its
files 401 until your HuggingFace account accepts the NVIDIA Open Model License on the model
page (log in first — the form is not rendered for anonymous visitors; approval is automatic).
To download the files, log in once on a machine with Hub access.

```bash
HF_TOKEN_PATH="$HOME/.cache/huggingface/token" hf auth login   # HOME as the jobs see it (CLUSTER_HOME if set)
```

The Slurm launcher reads `HF_TOKEN_PATH` under the job's `HOME`. An exported `HF_TOKEN`
takes precedence. Keep the token out of shared storage and command-line arguments.

The reference runs used Cosmos; an ungated same-architecture substitute
(`Qwen/Qwen3-VL-2B-Instruct`) also trains and needs no token. Whichever is used is **written
into every checkpoint's `processor_config.json`** and must still resolve at inference, so do
not switch between them for one model.

### Train and roll out with a populated Hub cache

Set `HF_HUB_CACHE` to the directory that contains `models--nvidia--Cosmos-Reason2-2B`.
For example, if the cache lives under `$DATA_ROOT/cache`, export these variables before
you launch the job or submit it to Slurm.

```bash
export HF_HUB_CACHE="$DATA_ROOT/cache/huggingface/hub"
export HF_HUB_OFFLINE=1
```

The Hub resolves the checkpoint's model ID through `refs/main` and `snapshots/`.
Keep the cache's `blobs/` and symlinks intact. Leave the ID in `config.json` and
`processor_config.json` unchanged. Offline loads use the cached files without a token.
If a file is missing, check the cache path in the job log and fetch the missing files
on a machine with access.

Training also needs the base model. Cache `nvidia/GR00T-N1.7-3B` for the default recipe,
or append `-- --base-model-path "$CHECKPOINT"` to `bhp-train` for a local checkpoint.
An explicit `GR00T_BACKBONE_MODEL_NAME` still selects the training backbone.

## Data

For LeRobot v3.0 downloads, `bhp-train` converts the data and caches
the v2.1 layout that GR00T reads. Each episode has a Parquet file and
a video per camera. The converter copies encoded video packets without
re-encoding and checks the frame counts.
The converter copies `video.left`, `video.wrist_left`, and `video.wrist_right` in that order.
The right eye stays in the v3.0 dataset.

To choose the conversion directory yourself, run the optional preparation step.

```bash
v3="$PWD/behavior-humanoid/Office/make_coffee"
bhp-dataset --policy gr00t --dataset "$v3" --output-dir /path/to/new/gr00t
```

## Training

`bhp-train --policy gr00t` trains GR00T with settings from [`train.yaml`](train.yaml).

The default recipe freezes the language and vision backbones and trains the projector and diffusion action head.

Use the [direct launch example](../../../../docs/training.md#launch-directly) with
`--policy gr00t`. Set `--dataset` to a [task directory, scene directory, or dataset root](../../../../docs/datasets.md#layout).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).

### Batch size semantics

GR00T's `batch_size` (`--global-batch-size`) is the total microbatch across all GPUs
before gradient accumulation.

- Per-GPU batch = `batch_size / num_gpus` (must divide evenly).
- Effective batch = `batch_size * gradient_accumulation_steps`.
- Training sample exposures = effective batch × optimizer steps. Repeated samples count
  again; these are not unique demonstrations or individual action timesteps.

These semantics are specific to GR00T; XR1's batch-size field is per GPU. The pinned GR00T
training code uses DeepSpeed ZeRO-2 for multiple GPUs.

### Three knobs are environment variables, not flags

The recipe passes these settings through the environment to `launch_finetune.py`.
An exported value overrides the recipe default.

| variable | default | what it does |
|---|---|---|
| `G1_SONIC_ACTION_HORIZON` | 40 | Action chunk length. **40 is N1.7's hard max**, not just a default. Costs the last 39 frames of every episode. |
| `GR00T_BACKBONE_MODEL_NAME` | `nvidia/Cosmos-Reason2-2B` | The vision backbone. |
| `GR00T_STATE_NOISE` | `BHP_STATE_NOISE`, otherwise `0.05` | Train-time Gaussian proprio noise standard deviation, in normalized units. `0` disables it. |

So the noise round is one variable, not a code change:

```bash
GR00T_STATE_NOISE=0.05 POLICY_TYPE=gr00t TASK=... sbatch slurm/sbatch_train_lerobot.sh
```

**`--state-dropout-prob` composes oddly with `GR00T_STATE_NOISE`.** The noise hook runs
*after* the dropout branch, so on a dropped step a zeroed state becomes a nonzero noise
vector. This is what the reference runs did; it is documented rather than changed.

### Shards and episode mixing

GR00T's loader trains from shards of `shard_size=1024` timesteps, one shard per loader worker
at a time. Each episode is split into `1 / episode_sampling_rate` pieces of scattered
timesteps, and pieces fill the shards. Upstream's rate 0.1 puts only about 4 episodes in a
shard, so a batch draws from a handful of episodes. The recipe uses 0.01: about 40 episodes
per shard, with the same shard size and RAM.

Upstream decodes the whole episode for every piece. At 0.01 that would be about 100 decoded
frames per frame used, so `patches/0002` decodes only the frames a shard's steps read. It also
opens videos in torchcodec's "approximate" seek mode, as LeRobot does: the default "exact"
mode reads every packet of a file on each open, and a shard now opens about 40 episodes'
videos. The steps and their data are unchanged. The recipe's preflight refuses a checkout
without that patch.

### Relative-stats file

Upstream GR00T rewrote `meta/relative_stats.json` inside the dataset at every training start,
even though our actions are all absolute and the file only ever held `{}`. One failed write
(full or read-only storage) left an empty file that crashed every later run on that dataset.
`patches/0003` stops the write when there are no relative actions, writes atomically when
there are, and ignores an empty or broken file with a warning.

## Checkpoints

Checkpoints are HF-Trainer shaped — `<output_dir>/<run_id>/checkpoint-<step>` — not LeRobot
four-file checkpoints and not Ψ₀'s `checkpoints/ckpt_<step>`.

## Rollout

[Training setup](#upstream-and-environment) installs `mujoco` and `onnxruntime-gpu` in `gr00t`.
Both `bhp-infer` and Slurm select this environment automatically.
[Prepare the simulator](../../../../docs/quickstart.md#prepare-the-simulator)
and skip the shared evaluator installer. Isaac Sim renders in `bh`.

```bash
POLICY_BACKEND=gr00t \
BH_REPO_ROOT=/path/to/Behavior-Humanoid \
CHECKPOINT=/path/to/run/checkpoint-40000 \
ACTIVITY=checkout_grocery_at_self_checkout_counter \
OUT_DIR=/path/to/new-rollout \
sbatch slurm/sbatch_rollout.sh
```

Three differences from a Ψ₀ rollout:

- **The render is *not* patched.** GR00T trained on the same 224×224 left view as the LeRobot
  recipes, so upstream's `render_left_policy_image` is already correct. The shim rebinds three
  names, not four — but still checks all four exist, so an upstream rename fails loudly rather
  than silently evaluating the wrong thing.
- **The action horizon comes from the checkpoint**, not from `G1_SONIC_ACTION_HORIZON`.
  `Gr00tPolicy` reads its modality configs from the checkpoint's own processor, so the horizon
  baked in at training time is the one that runs. A rollout executes 20 of its 40 actions
  (0.4 s at 50 Hz) before predicting again, as NVIDIA's SONIC deployment does
  ([`deploy.yml`](../deploy.yml) → `action_steps`, GR00T-WholeBodyControl `run_vla_inference.py`), with no
  blending at the chunk boundary. `GR00T_EXEC_HORIZON` overrides it.
- **The HF cache must be warm.** Rollouts default to `HF_HUB_OFFLINE=1`. Point the
  [Hub cache](#train-and-roll-out-with-a-populated-hub-cache) at the backbone that the
  checkpoint names.

Keep `dataset_fps.json` in the training output directory for rollout.
