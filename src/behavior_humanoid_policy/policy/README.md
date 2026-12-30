# Policies

Each model has a directory under `policy/`. To change a training default, edit
`<name>/train.yaml`. To change how the trainer uses it, edit
`<name>/train_adapter.py`. The [registry](__init__.py) maps each policy name
to its `TrainingConfig`. [Shared fields](_shared.py) apply across models.

See [supported policies](../../../README.md#supported-policies) for training formats
and [trainer setup](../../../docs/training.md#prepare-the-trainer) for environments.
[deploy.yml](deploy.yml) contains shared
rollout defaults and each model's execution or denoising settings. See [rollout options](../../../docs/rollout.md#reuse-rollout-settings).

## Where training runs

[train.py](../train.py) selects a policy and launches its trainer. Follow
`train_adapter.py` for the arguments passed to the trainer. To change the
optimization loop, start at the trainer entry point below.

| Policy | Trainer entry point |
|---|---|
| ACT, Diffusion, pi0.5 | `lerobot.scripts.lerobot_train.main` in LeRobot |
| GR00T | `gr00t/experiment/launch_finetune.py` in Isaac-GR00T |
| Psi0 | `scripts/train.py` in Psi0 |
| DreamZero | `src/dreamzero/groot/vla/experiment/experiment.py` in DreamZero |
| XR1 | [`_train` in xr1/trainer.py](xr1/trainer.py) in this repo |

[training/noise.py](../training/noise.py) installs training hooks before
calling LeRobot, Psi0 or DreamZero.

## What a policy folder holds

| File | When | What it is |
|---|---|---|
| [`train.yaml`](act/train.yaml) | always | Training defaults and overrides for merged datasets |
| `__init__.py` | always | Exports `TrainingConfig` for the registry |
| [`train_adapter.py`](act/train_adapter.py) | always | The typed `TrainingConfig`, validation, dataset preflight and any trainer-specific command builder |
| `README.md` | always | Setup, training and evaluation instructions |
| `convert.py` | the policy has its own format | LeRobot v3.0 to that format, called by [data/prepare.py](../data/prepare.py) or `bhp-dataset` |
| `eval_adapter.py` | rollouts do not go through `rollout/lerobot_eval.py` | [GR00T and Ψ₀](../../../docs/rollout.md#rollout-environments) use their training environments. XR1 and DreamZero clients run in `bh_policy` and call a server in the model's training environment. |
| `setup_env.sh` | the policy has its own env | Clones the upstream checkout at its pin, builds the env, applies `patches/`. See [training setup](../../../docs/training.md#prepare-the-trainer) |
| `patches/NNNN-*.patch` | upstream needs changes | Applied to the upstream checkout in order |
| other modules and tools | as needed | Trainer pieces, configs, validators (XR1's `trainer.py`, DreamZero's `lora.py`, pi0.5's `prepare_base.py`) |

Rules the code relies on:

- **Registry imports use only the standard library** and work on Python 3.10.
  The first training configuration request loads the selected policy's YAML with PyYAML. The policies' own environments
  (gr00t on 3.10, Psi0, XR1, DreamZero) import the package, and with it every recipe.
- **Run a tool with `python -m behavior_humanoid_policy.policy.<p>.<tool>`**, never as a
  file. A file run directly puts its own folder first on `sys.path`, so its package-relative
  imports fail and siblings such as `data.py` or `model.py` shadow third-party modules.
- **Paths come from `paths.py`** (`REPO_ROOT`, `SRC_ROOT`, `PACKAGE_ROOT`), not
  `Path(__file__).parents[N]`. A `setup_env.sh` finds the checkout four levels up and
  computes every path before its first `cd`.
- The launcher runs `training/noise.py` by path. Keep its sibling modules
  `ema.py` and `rate.py` importable from a trainer process.
- GR00T loads `gr00t/modality/gr00t_modality.py` by filename. DreamZero patch
  0002 imports `behavior_humanoid_policy.dreamzero_lora` from its own checkout.

## Adding a policy

Follow [ACT](act/train_adapter.py) for the typed `TrainingConfig` subclass. Place
`@recipe_defaults` immediately below `@dataclass(frozen=True)`. Put every input field,
including inherited ones, in the `training` section of `policy/<p>/train.yaml`.
Use empty mappings for `multitask` and `constructor` when there are no overrides.
Export `TrainingConfig` in `policy/<p>/__init__.py` and register it in `policy/__init__.py`. The public `scripts/setup_env.sh --policy NAME`
lists policies by their `train.yaml` before an interpreter is available. For an isolated
trainer, supply `policy/<name>/setup_env.sh`. For a shared trainer, select its base or
extra in `scripts/setup_env.sh`. Run `tests/test_setup_env.py` to check dispatch.

- A LeRobot policy is then launched by `lerobot-train`. Any other sets `TRAINER` to the
  policy's name and adds a keyword-only `build_command(*, dataset_root, output_dir, job_name,
  recipe_args, extra_args)` classmethod, as GR00T, Psi0, XR1 and
  DreamZero do.
- To support `--resume_from` in a non-LeRobot trainer, set `RESUMABLE = True` and define `resume_args`.
