# Diffusion

`diffusion` trains LeRobot Diffusion directly on LeRobot v3.0. See [train.yaml](train.yaml).

[train_adapter.py](train_adapter.py) maps these settings to the shared LeRobot trainer.

## Training

Run `scripts/setup_env.sh --policy diffusion` from the checkout root, then `conda activate bh_policy`.

Use `--policy diffusion` in the [training example](../../../../docs/training.md#launch-directly).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).
The model predicts 64 actions and executes 32 per prediction by default.
The DDIM sampler uses eight denoising steps.

## Vision and weight averaging

The ResNet-18 encoder trains from scratch with GroupNorm. It takes random
201×201 crops from 224×224 inputs during training and center crops at
inference. The checkpoint's `config.json` stores `crop_shape`.

**EMA.** `decay = clamp(1 - (1 + s / inv_gamma) ** -power, min, max)` with
`s = max(0, k - update_after_step - 1)` before update `k` (0 for the first two updates):
0.999 at ~10K updates, 0.9999 at ~215K. BatchNorm and frozen parameters are copied, not
averaged (the ResNet has GroupNorm now anyway); buffers are always the live model's. The
settings are the recipe's `ema*` fields, launcher-only: `train` passes them to the
trainer as `BHP_EMA*` environment variables (`policy/_shared.ema_env`). `ema_power=None`
gives a constant decay (`ema_max_decay`), as openpi's 0.99; pi0.5 carries that set-up with
`ema=False`, and ACT has no EMA.

How it hooks in: LeRobot's loop has no EMA, so `training/noise.py lerobot` (which runs in
the trainer's interpreter, each accelerate worker included) installs
`training/ema.py` around three functions of `lerobot.scripts.lerobot_train`:
`update_policy` (after each optimizer step the main process updates an fp32 shadow of the
unwrapped policy; DDP replicas are identical), `save_checkpoint` (swaps the EMA weights in
for LeRobot's save, then back) and `load_training_state` (notes the checkpoint a resume
continues). The trainer logs `[bhp] ema: step N decay D` every 1000 updates.
If you enable W&B, it also logs `ema_decay` at each logging step.

Checkpoint files (`checkpoints/<step>/`):

| File | Holds |
| --- | --- |
| `pretrained_model/model.safetensors` | the **EMA** weights loaded for rollout (`checkpoint_select.inference_files` includes them) |
| `training_state/raw_model.safetensors` | the raw (optimized) weights and buffers; a resume continues training from these |
| `training_state/ema_state.json` | the EMA step count, last decay and schedule |
| `training_state/ema_shadow.safetensors` | the fp32 shadow, written only when some parameter is not fp32; for fp32 Diffusion the shadow is exactly `pretrained_model/model.safetensors` |
| `training_state/optimizer_*`, `scheduler_state.json`, `rng_state.safetensors`, `training_step.json` | LeRobot's own, unchanged |

A resume (`--resume_from`) builds the policy from `pretrained_model/` as LeRobot does; before
the first update the hook takes the shadow from those weights (or `ema_shadow.safetensors`),
loads `raw_model.safetensors` into the policy on every rank, and continues the EMA step
count. For a checkpoint without an EMA state, averaging starts from the loaded weights.
