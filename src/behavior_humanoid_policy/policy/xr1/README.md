# Xiaomi-Robotics-1 (XR1) on G1

XR1 fine-tunes Xiaomi-Robotics-1-5B on G1 demonstrations. It takes three
224×224 RGB images per frame at 50 Hz, in left-eye, left-wrist, right-wrist
order. The right-eye video stays in the LeRobot v3.0 dataset. The model
uses 48 state values and predicts 30 actions (0.6 seconds) with 80 values each.

| File | What it is |
| --- | --- |
| [`train.yaml`](train.yaml) | Training defaults and multi-task overrides |
| [`train_adapter.py`](train_adapter.py) | The launch command, the dataset and checkout preflight |
| [`convert.py`](convert.py) | LeRobot v3.0 to packed XR1 with `bhp-convert-xr1` |
| `data.py`, `dataset.py`, `model.py` | The packed-data contract and normalization, the training dataset, the model and its prompts |
| `trainer.py`, `resources.py`, `training_runtime.sh` | The trainer (run with `-m` in the XR1 `.venv`), its optional resource reports, and the per-job runtime directories `slurm/sbatch_train_lerobot.sh` sources |
| `eval_adapter.py`, `launch.py` | The rollout shim and the launcher that starts the XR1 model server beside the evaluator |
| `setup_env.sh`, `download_assets.py`, `patches/` | Builds the checkout, its `.venv` and the weight bundle; our patch to the pinned checkout |

## Implementation and limits

Training uses upstream Lightning/DeepSpeed ZeRO-2, BF16, gradient checkpointing, and the upstream embedding freeze. As upstream, each GPU seeds its own randomness with `seed + RANK` (flow-matching noise, timesteps, prefix lengths, masks), while every GPU shuffles the data with the same `seed` and reads its own share (`trainer.py`, `rank_seed` and `train_sampler`). The five projections whose shapes change from Xiaomi's 60-D embodiment are initialized afresh. Every other released tensor must match exactly; missing backbone weights are an error. This is a new embodiment adaptation and requires fine-tuning before useful G1 rollout.

[Prepare the rollout client](../../../../docs/rollout.md#rollout-environments) in `bh_policy`.
The XR1 model server uses the training checkout's `.venv`.
Request two GPUs for rollout. Keep the evaluator on `cuda:0` and set `XR1_SERVER_DEVICE=cuda:1`. XR1 runs in its own Python process, connected by a local IPC socket. Only one rollout worker is supported per XR1 job. The evaluator applies queued actions at 50 Hz; this does not claim the model generates chunks in real time. `xr1_action_steps` controls how many actions are executed before the next observation (1–30, default 30).

## Training

In the [direct launch example](../../../../docs/training.md#launch-directly),
`--policy xr1` trains XR1 with settings from [`train.yaml`](train.yaml).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).

End-to-end trains both backbones and robot projections/action head. The upstream
frozen token embeddings remain frozen. This does not change SONIC. Learning rate,
BF16 and gradient checkpointing remain unchanged. Adam runs on the GPU (FusedAdam, as
upstream's trainer config). `--offload_optimizer true` moves it to the CPU.

### Backbone freezing

`freeze_language_backbone` freezes the language transformer and LM head;
`freeze_vision_encoder` freezes the vision encoder, including its visual merger.
Both default to `false` for end-to-end training. Robot-specific projections and
the action head also train. To freeze both backbones, append these recipe overrides.

```bash
--freeze_language_backbone true --freeze_vision_encoder true
```

Logs and `trainable_parameters.json` record the parameter counts; `run_config.json` and
checkpoints preserve the settings. Resume with the same freeze settings.
Changing the trainable parameters invalidates the saved optimizer state.

Freezing reduces trainable gradients and optimizer state, but does not remove
the backbone's forward pass. Gradients still pass through the frozen language
transformer to train robot state projections, so speedup must be measured and
is not equivalent to skipping all backbone backward computation. This is a
different training recipe; evaluate rollout quality before adopting it broadly.

## Upstream, assets and setup

Pinned upstream source: `0dd7aef8dc87296246aae812a1f59ccb708e5546` from [Xiaomi-Robotics-1](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1). The checked-in patch adds configurable robot dimensions and a local processor path while preserving upstream defaults.

The downloader pins [XiaomiRobotics/Xiaomi-Robotics-1-5B](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B) to `ee21d524b5c52ac961d941e1bc7d6d92836c3d5e` and pins the Qwen config/processor revision. It downloads Qwen tokenizer/config assets only; Qwen's model weights are already in Xiaomi's checkpoint. `assets.json` records revisions, sizes, and SHA256 hashes. Downloads resume through `.partial` files.

A downloaded portable bundle looks like this:

```text
<checkout>/checkpoints/xr1/
  assets.json
  checkpoints/Xiaomi-Robotics-1-5B/model_states.pt
  processor/...
```

The model file is 10,226,684,862 bytes (9.52 GiB), SHA256 `94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7`. Git ignores this directory.

Setup verifies the bundle in `checkpoints/xr1` or downloads it if missing.
If `DATA_ROOT` points to an existing directory, setup uses `$DATA_ROOT/xr1_home`.
To reuse a bundle elsewhere, set `XR1_HOME` to the directory containing `assets.json`.
Installation needs network access and a CUDA toolkit for FlashAttention and DeepSpeed.

```bash
scripts/setup_env.sh --policy xr1
conda activate bh_policy
```

Keep any path overrides set when you train. For a checkout outside `../Xiaomi-Robotics-1`,
also export `XR1_ROOT` before setup and training. Setup installs `uv` if needed
and builds a Python 3.11 environment with Torch 2.8.0 and Transformers 4.57.1.

To download again on any connected host without Torch:

```bash
PYTHONPATH=src python3 -m behavior_humanoid_policy.policy.xr1.download_assets --home checkpoints/xr1
```

## Prepare XR1 data

[Download the task](../../../../docs/datasets.md#prepare-a-local-dataset-for-training) and train from `bh_policy`. The launcher packs episodes
in the external cache.

```bash
bhp-train --policy xr1 --dataset ./behavior-humanoid/Office/make_coffee --output-dir ./runs/coffee-xr1/train
```

For one scene, pass `--dataset ./behavior-humanoid/Office`.
For all downloaded tasks across scenes, pass `--dataset ./behavior-humanoid`.

To choose the packed output directory yourself, run this optional command.

```bash
export DATASET="$PWD/derived/xr1/Office/make_coffee"
bhp-dataset --policy xr1 --dataset ./behavior-humanoid/Office/make_coffee --output-dir "$DATASET"
```

The output contains episode arrays, per-camera videos, task metadata and
normalization statistics. The packed frame index counts released frames.
Each episode has one [full-task instruction](../../../../docs/stage_language.md).
Action chunks stop at episode boundaries. Padding repeats the last action
and contributes to neither loss nor statistics. State normalization uses
clipped 1st and 99th percentiles. Action normalization uses the mean and
standard deviation at each horizon position. Checkpoints carry these statistics.
Training adds `BHP_STATE_NOISE` after normalization (default 0.05).

## Slurm training and rollout

New XR1 output uses the same layout as other policies:
`<runs root>/<run-id>/train` and `<runs root>/<run-id>/rollout/<step>`.

Set `OUT_DIR` to a fresh output directory when submitting `slurm/sbatch_rollout.sh`.

The Slurm training launcher uses a private short `/dev/shm/bhp-xr1-*` directory
for multiprocessing sockets, independent of the run name or inherited `TMPDIR`.
Compiler caches go under the training output's `runtime/`, not shared caches or
RAM-backed scratch.

To run two updates with frequent checkpoints, set `DATASET`
to the downloaded task directory or the packed output above.

```bash
mkdir -p logs
export DATASET_DIR="$DATASET"
export OUTPUT_DIR=/path/to/runs/xr1_smoke/train
export BHP_EXTRA_ARGV='["--steps","2","--save_freq","1","--batch_size","1","--gradient_accumulation_steps","1","--warmup_steps","1"]'
POLICY_TYPE=xr1 sbatch --gres=gpu:<type>:2 --cpus-per-task=32 --mem=186G slurm/sbatch_train_lerobot.sh
```

`BHP_EXTRA_ARGV` is JSON, as for the existing launchers. To test optimizer resume, submit the same output with `--resume /.../train/checkpoint-2` and `--steps 3` added to the overrides. Compare the logged global step and loss, then check that `checkpoint-3` is complete. Resume refuses incompatible model dimensions, normalization, noise, camera views, frame rate, or episode task indices. Use the same dataset path for a resumed training run.

Adjust the total host RAM requested with `--mem` when changing the GPU count.

## Checkpoints and rollout artifacts

Each published `checkpoint-<step>` contains `model_states.pt`, resumable `trainer.ckpt` (DeepSpeed directory), `run_config.json`, `stats.json`, `processor/`, and `xr1_checkpoint.json`. Publication uses a hidden staging directory and an atomic rename; partial saves are not offered for rollout. A single-task run keeps all five of its checkpoints; a merged-dataset run keeps up to 20. Size includes both full model weights and optimizer state, so reserve substantially more disk space than the released 9.52 GiB download.

Each checkpoint can be moved on its own for inference. The inference process needs the prepared XR1 source/environment but does not need the original dataset or asset cache. The launcher saves backend output to `xr1-server.log`, propagates evaluator failure, and shuts down both processes on failure, startup timeout, SIGINT, or SIGTERM. The shared evaluator writes the metrics and videos in the rollout directory.
