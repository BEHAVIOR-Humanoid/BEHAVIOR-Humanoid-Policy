# Repository map

The three commands use the package in [src/behavior_humanoid_policy](../src/behavior_humanoid_policy).
The [entry points](../pyproject.toml) work from an editable install.
Keep the matching source tree available for the shell and simulator helpers.

| Workflow | Start here | What happens next |
|---|---|---|
| [Dataset preparation](datasets.md) | [dataset.py](../src/behavior_humanoid_policy/dataset.py) | Read the v3.0 metadata and use the policy registry to select a converter |
| [Training](training.md) | [train.py](../src/behavior_humanoid_policy/train.py) | Resolve the recipe, build the trainer command and launch it locally or through Slurm |
| [Checkpoint selection](training.md#checkpoints-and-resume) | [checkpoint/selection.py](../src/behavior_humanoid_policy/checkpoint/selection.py) | Check the files required to resume or run inference for each policy |
| [Simulation](rollout.md) | [infer.py](../src/behavior_humanoid_policy/infer.py) | Validate the checkpoint, task and rollout settings, then start the evaluator |
| [Model serving](../src/behavior_humanoid_policy/serving/server.py) | XR1 and DreamZero | Run the model in its own Python environment and exchange observations and actions with the evaluator |

## Shared code

| Directory | What belongs here |
|---|---|
| [data](../src/behavior_humanoid_policy/data) | Read and merge LeRobot v3.0 datasets, then [prepare trainer caches](../src/behavior_humanoid_policy/data/prepare.py) |
| [language](../src/behavior_humanoid_policy/language) | Fill task instructions with object names from the [catalog](../src/behavior_humanoid_policy/stage_language_catalog) |
| [training](../src/behavior_humanoid_policy/training) | Apply state noise, track the training rate and manage EMA and logging |
| [checkpoint](../src/behavior_humanoid_policy/checkpoint) | Resolve run paths, check resume compatibility and select rollout checkpoints |
| [rollout](../src/behavior_humanoid_policy/rollout) | Launch evaluators, record trials and report results |

## Changing a policy

Start with the [policy guide](../src/behavior_humanoid_policy/policy/README.md).
Each policy keeps defaults in `train.yaml` and trainer-specific logic in `train_adapter.py`.
The [registry](../src/behavior_humanoid_policy/policy/__init__.py) maps policy names
to training recipes, dataset formats and rollout backends.
[Language catalogs](stage_language.md) live in this repository.

## Running on a cluster

[Environment setup](../scripts/setup_env.sh) installs the requested trainer.
The [Slurm scripts](../slurm) use [cluster_common.sh](../scripts/cluster_common.sh)
for cache directories, conda activation and job status. Supply the account,
partition and GPU resources for your site at submission time.

The simulator and its assets live in a separate checkout selected by
`BH_REPO_ROOT`. The [rollout guide](rollout.md) explains how the evaluator
runs MuJoCo physics and gets camera frames from the [Isaac bridge](../scripts/policy_eval_isaac.py).
