# ACT

`act` trains LeRobot ACT directly on a Behavior Humanoid LeRobot v3.0 dataset.
Training defaults live in [`train.yaml`](train.yaml).

[train_adapter.py](train_adapter.py) maps these settings to the shared LeRobot trainer.

## Training

Run `scripts/setup_env.sh --policy act` from the checkout root, then `conda activate bh_policy`.

Use `--policy act` in the [training example](../../../../docs/training.md#launch-directly).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).
The default model predicts chunks of 60 actions and updates the policy on
every tick. It uses no weight averaging. For Slurm, see the
[submission example](../../../../docs/training.md#submit-the-same-training-through-slurm).
