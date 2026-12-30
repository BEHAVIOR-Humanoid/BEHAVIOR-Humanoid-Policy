# DreamZero

`dreamzero` trains LoRA adapters by default using its own checkout of Psi0 at `617f4c9`.
DreamZero reads the GR00T v2.1 conversion of the four-camera LeRobot v3.0 release.
It uses `video.left`, `video.wrist_left` and `video.wrist_right`. Each view is 224×224.
DreamZero places the left eye at top left, the right wrist at top right and the
left wrist at bottom left. The fourth quadrant stays black. The resulting
448×448 frame produces 784 visual tokens.

The G1 config uses `state.proprio` and the action order
`sonic_latent + left_hand + right_hand + neck`. DreamZero resolves the numeric
`task_index` through `meta/tasks.jsonl` as `annotation.human.task_description`.

| File | What it is |
| --- | --- |
| [`train.yaml`](train.yaml) | Training defaults and multi-task overrides |
| [`train_adapter.py`](train_adapter.py) | The launch command, the dataset and checkout preflight |
| `checkpoint.py`, `lora.py` | Checkpoint layout and resume, and LoRA loading (patch 0002 imports `lora` as `behavior_humanoid_policy.dreamzero_lora`, which therefore stays as a permanent alias) |
| `eval_adapter.py` | The rollout shim talking to the DreamZero model server |
| `setup_env.sh`, `constraints.txt`, `configs/g1_bh.yaml`, `patches/` | Builds `$DREAMZERO_ROOT/.venv-dreamzero` and installs our G1 config and patches into the checkout |

## Setup

Run setup from the Policy repo root. Rerun it on an existing checkout
to install the three-view config and matching camera prompts.

```bash
scripts/setup_env.sh --policy dreamzero
conda activate bh_policy
```

Setup installs the launcher in `bh_policy` and the trainer in `../Psi0-DreamZero/.venv-dreamzero`.
Setup uses uv to install Python 3.11 if needed. To supply your own interpreter,
set `DREAMZERO_BASE_PYTHON` to its executable before setup. Keep that interpreter installed.

The default `DREAMZERO_HOME` is `checkpoints/dreamzero`, or `$DATA_ROOT/dreamzero_home` if you set `DATA_ROOT`.
Keep `DREAMZERO_ROOT` and `DREAMZERO_HOME` separate from the Ψ₀ checkout and cache.
If the Python link is broken, set `DREAMZERO_ROOT` to a fresh directory and rerun setup.
Use the same paths for setup, training, and rollout.

To install dependencies only, run `SKIP_WEIGHTS=1 scripts/setup_env.sh --policy dreamzero`.
Run setup without `SKIP_WEIGHTS` to fetch DreamZero-AgiBot and the UMT5 tokenizer.
DreamZero-AgiBot includes the Wan weights used for training and LoRA rollout.
Full checkpoints from this recipe save those weights too. Keep any separate Wan
files that an older checkpoint explicitly loads.

The defaults are LoRA (rank 16, alpha 16) on 4 H200 GPUs with ZeRO-2 CPU offload,
6,000 steps, learning rate `1e-5`, 17 video frames, a 32-step action chunk, 48-D state,
80-D action, and normalized training-only state noise `BHP_STATE_NOISE=0.05`.

## Training

Use the [direct launch example](../../../../docs/training.md#launch-directly) with
`--policy dreamzero`. Set `--dataset` to a [task directory, scene directory, or dataset root](../../../../docs/datasets.md#layout).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).
Add `--slurm` to [submit the run](../../../../docs/training.md#submit-the-same-training-through-slurm).

LoRA freezes the pretrained diffusion weights, text encoder, image encoder, and VAE.
It trains adapters on `q,k,v,o,ffn.0,ffn.2` plus the G1 state encoder, action encoder,
and action decoder. For full fine-tuning, add `-- --train_architecture full`
to the same command. Rank and alpha are configurable with `--lora_rank` and
`--lora_alpha`. Both must be positive.

Adapter checkpoints contain the adapters and trained G1 modules, and require their
original DreamZero-AgiBot base for rollout. If the base moved from the path in
`experiment_cfg/conf.yaml`, set `DREAMZERO_BASE_PATH` to its new directory.
Every referenced safetensors shard must be present. Full checkpoints remain loadable
without a separate base. Re-run setup to install the LoRA loader/checkpoint patch.

Rollout uses the UMT5 tokenizer in `$DREAMZERO_HOME/cache/checkpoints/umt5-xxl`
when available. Otherwise it uses the path saved in the checkpoint. Set
`DREAMZERO_TOKENIZER_PATH` to override both paths with a local tokenizer directory.

Resume selects the latest complete checkpoint with optimizer/trainer state and retains
its saved mode. Start a new run when switching from a single-view checkpoint or
changing the mode, rank, alpha, target modules or base.

## Data

`bhp-train` prepares the GR00T v2.1 format in the dataset cache. To share one
conversion between DreamZero and GR00T, choose a new directory outside the download.

```bash
v3="$PWD/behavior-humanoid/Office/make_coffee"
out="$PWD/derived/gr00t/Office/make_coffee"
bhp-dataset --policy dreamzero --dataset "$v3" --output-dir "$out"
bhp-train --policy dreamzero --dataset "$out" --dry-run
```

Before training, the launcher checks modality ranges, task prompts, statistics,
frame counts and the episode files. Each episode must support the 32-action window.

## Rollout

[Prepare the rollout client](../../../../docs/rollout.md#rollout-environments) in `bh_policy`.
The launcher starts the DreamZero model server in the training environment,
`$DREAMZERO_ROOT/.venv-dreamzero`. The server requests the checkpoint's camera views and
accepts one uint8 224×224 RGB image per view, a finite 48-D state and a non-empty
task prompt.
The server returns a finite `(32, 80)` action chunk. The evaluator executes the first 16 actions by default (`DREAMZERO_ACTION_STEPS`).
The evaluator fills the
[full-task instruction](../../../../docs/stage_language.md) once after reset.
Request two GPUs for rollout. Keep Isaac on `cuda:0` and set
`DREAMZERO_SERVER_DEVICE=cuda:1`.

The three-view model processes four times as many visual tokens per frame as
the single-view model. On two cards,
the adapter moves the frozen text encoder next to the renderer
(`DREAMZERO_TEXT_ENCODER_DEVICE=cuda:0`, the default); the action model stays on
`DREAMZERO_SERVER_DEVICE=cuda:1`, with weights and precision unchanged. Setting the
text-encoder device equal to the server device turns the split off, for a larger GPU. Model
loading reaches about 117 GiB of host memory, so request `--mem=256G` (and
`--time=3-00:00:00`, the generic rollout limit). The upstream transform returns names such
as `action.sonic_latent`; the adapter accepts them and keeps the 64 + 7 + 7 + 2 action order
without renormalizing.
