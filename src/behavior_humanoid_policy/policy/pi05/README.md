# π₀.₅ (pi0.5)

`pi05` fine-tunes `lerobot/pi05_base` on the simulator's 80-D latent action space.
π₀.₅ ships a **32-wide action head**. The prepared base's projection width matches the dataset.
Only three of the checkpoint's
812 tensors depend on the action dimension. Our actions mean something else than pi05_base's 32-D
joint actions, so the recipe's `action_init` picks what the action side starts
from, each a baked base of its own:

- `new_projections` (default, `checkpoints/pi05_base_a80_newproj`): `action_in_proj`
  and `action_out_proj` freshly initialized as a newly built LeRobot PI05 model has
  them; the action expert, `time_mlp_*` and the VLM pretrained;
- `new_expert` (`checkpoints/pi05_base_a80_newexpert`): also the action expert and
  `time_mlp_*` fresh; the VLM pretrained;
- `pretrained` (`checkpoints/pi05_base_a80`): the pretrained 32-block, zero padding.

Training is end to end in every case. Choose per run with `-- --action_init <value>`.

| File | What it is |
| --- | --- |
| [`train.yaml`](train.yaml) | Training defaults and multi-task overrides |
| [`train_adapter.py`](train_adapter.py) | The LeRobot command, the base and dataset preflight |
| `prepare_base.py` | Bakes the widened base and each `action_init` variant into `checkpoints/` |

## Setup

Request access to [PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224).
Run `hf auth login` or set `HF_TOKEN` before setup.

```bash
scripts/setup_env.sh --policy pi05
conda activate bh_policy
```

Setup widens the action head to 80 dimensions and prepares the default `new_projections` checkpoint.
It raises the tokenizer limit so the state and task prompt fit together.
Rerunning setup verifies the existing checkpoint. To defer this step, set `SKIP_WEIGHTS=1`
and rerun setup without it before training.

For a different initialization, prepare the matching checkpoint in `bh_policy`.
Use `new_expert` or `pretrained` for both `--action-init` here and `-- --action_init` in `bhp-train`.

```bash
python -m behavior_humanoid_policy.policy.pi05.prepare_base --action-init new_expert
python -m behavior_humanoid_policy.policy.pi05.prepare_base --action-init new_expert --verify
```

## Training

`bhp-train --policy pi05` trains pi0.5 with settings from [`train.yaml`](train.yaml).


Use the [direct launch example](../../../../docs/training.md#launch-directly) with
`--policy pi05`. Set `--dataset` to a [task directory, scene directory, or dataset root](../../../../docs/datasets.md#layout).
Add `--wandb` to `bhp-train` to enable [W&B logging](../../../../docs/training.md#logging-wb).

A healthy run logs **`All keys loaded successfully!`**. `slurm/sbatch_train_lerobot.sh`
fails the job if it sees `Returning model without loading pretrained weights` —
LeRobot swallows a failed weight download and trains a random 3.6B model while
still exiting 0.

## Rollout

`slurm/sbatch_rollout.sh` runs pi0.5 through `behavior_humanoid_policy.rollout.lerobot_eval`.
The evaluator fills the [full-task instruction](../../../../docs/stage_language.md)
once after reset.

pi0.5 predicts 50 actions (`chunk_size`) and runs `n_action_steps` of them before predicting
again; checkpoints store the 50 they were trained with. A rollout runs 25 of them (0.5 s at
50 Hz), as openpi's ALOHA real-robot runner does at the same rate and chunk length
([`deploy.yml`](../deploy.yml) → `action_steps`), with no blending at the chunk boundary, as
upstream. `PI05_N_ACTION_STEPS` overrides it. The rollout's `status.json` records it when set, and every trial's
`trial.json` records the steps executed in `provenance.policy`.
