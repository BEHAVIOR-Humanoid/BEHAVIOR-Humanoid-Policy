<a name="quick-start"></a>

# ACT walkthrough

<a name="train-any-policy"></a>
<a name="policy-setup-in-the-simulator-menu"></a>
For the `./bh` menu and training commands for all policies, see the [README](../README.md#set-up-training-environment).
If the menu cannot find a single Policy repo next to the simulator, export `BHP_REPO_ROOT` with the absolute path to your Policy repo.

## Train and evaluate ACT

Train ACT on 200 demonstrations of `make_coffee` with one NVIDIA GPU,
then watch the G1 try the task in simulation. You'll need Linux, Git and conda.
Evaluation requires the simulator and an RTX GPU.

Run this example in one Bash session. If you already have an ACT checkpoint,
activate `bh_policy` in the Policy repo, set `checkpoint` to the step directory
and `run` to a fresh output directory, then [prepare the simulator](#prepare-the-simulator).

### Installation

If you installed **ACT / Diffusion** with `./bh`, run `conda activate bh_policy` in the Policy repo and skip to [Train ACT](#train-act).
For manual installation, run the following commands.

```bash
git clone https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy.git
cd BEHAVIOR-Humanoid-Policy
scripts/setup_env.sh --policy act
conda activate bh_policy
```

The installer creates or reuses `bh_policy` with Python 3.12. The first training run
downloads ResNet-18 weights unless they are already in your Torch cache.

### Train ACT

[Download the task](datasets.md#prepare-a-local-dataset-for-training) with its `meta/`, `data/`, and `videos/` directories.
If you downloaded it with `./bh`, replace `./behavior-humanoid` below with your download directory.
ACT uses the left eye and both wrists from the [four views](datasets.md#cameras).
Choose a fresh output directory. LeRobot creates `train/` and saves a checkpoint
every 1,000 steps.

```bash
bhp-train --policy act --dataset ./behavior-humanoid/Office/make_coffee --output-dir ./runs/coffee-act/train --device cuda --num-gpus 1 --batch-size 32 --steps 10000 --save-every 1000
```

W&B is off by default. To enable it, add `--wandb` to the `bhp-train` command.
For [offline logging](training.md#logging-wb), also set `WANDB_MODE=offline`.

### Find the ACT checkpoint

After 10,000 steps, check that `step` is `10000`. Run the following commands
from the Policy repo in the same shell you will use for evaluation.

```bash
run="$PWD/runs/coffee-act"
checkpoint="$run/train/checkpoints/010000"
cat "$checkpoint/training_state/training_step.json"
```

The rollout uses the weights in `$checkpoint/pretrained_model/`.
Keep `training_state/` to [resume training](training.md#resume-the-act-example).

### Prepare the simulator

From the Policy repo, set `BH_REPO_ROOT` to the Benchmark checkout.
Skip the clone if you already have it.

```bash
export BH_REPO_ROOT="$(dirname "$PWD")/Behavior-Humanoid"
git clone https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid.git "$BH_REPO_ROOT"
```

If you installed the policy, simulator, and assets with `./bh`, skip to [Evaluate a checkpoint](#evaluate-a-checkpoint).
For manual setup, follow the steps below.

Initialize the pinned BHDDL submodule and download the
[scenes, objects and SONIC checkpoints](https://huggingface.co/datasets/Stanford-Behavior-Humanoid/Assets).
If access requires authentication, run `hf auth login` first.

```bash
git -C "$BH_REPO_ROOT" submodule update --init -- bhddl
hf download Stanford-Behavior-Humanoid/Assets --repo-type dataset \
  --local-dir "$BH_REPO_ROOT/assets"
```

If you installed your policy with `./bh` or chose GR00T or Ψ₀, skip the next command.
Otherwise, keep `bh_policy` active in the Policy repo and add the MuJoCo and SONIC dependencies once.

```bash
scripts/setup_eval_env.sh --bh-repo "$BH_REPO_ROOT"
```

Isaac Sim renders images in `bh`. Skip the next command if you installed
**Simulator** in `./bh` or already ran `./install.sh --skip-teleop`.
A MuJoCo-only installation lacks Isaac Sim.
For a new installation, allow more than 30 GB of free space.
Run this command only if you accept the NVIDIA Isaac Sim EULA.

```bash
CONDA_BASE="$(conda info --base)" "$BH_REPO_ROOT/install.sh" --skip-teleop
```

### Evaluate a checkpoint

Run one trial. The launcher applies the
[task budget](../src/behavior_humanoid_policy/rollout/task_budgets.py) by default:
39,000 control ticks (780 simulated seconds at 50 Hz) for `make_coffee`. This example runs
SONIC on the CPU and ACT on the GPU. To check the setup first, try the
[eight-tick rollout](#troubleshooting).

```bash
bhp-infer --policy act --checkpoint "$checkpoint" --activity make_coffee \
  --n-tries 1 --seed 7 --video --out "$run/rollout" \
  -- --sonic-device cpu
```

Watch `$run/rollout/trials/trial_0000/third_person.mp4` or open `robot.mp4`
in the same directory for the robot's view.
[Read the results](rollout.md#reading-the-results) to check for crashes,
new predictions and task success.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing metadata or wrist cameras | Finish each task download and check the [camera keys](datasets.md#cameras) in each task's `meta/info.json`. |
| Training runs out of GPU memory | Reduce `--batch-size` and start in a fresh run directory. |
| Missing simulator files | Look for `bhddl/bhddl/` and `assets/SONIC_ckpts/model_decoder.onnx` under `$BH_REPO_ROOT`. Repeat [simulator setup](#prepare-the-simulator) if needed. |
| The launcher picks the wrong Python | Check for [interpreter overrides](rollout.md#interpreter-overrides) from an earlier rollout. |
| First rollout starts slowly | Isaac Sim builds its cache on first use. Check free space in your home directory and read `$run/rollout/rollout.log`. |

Run eight ticks to check that ACT can drive the simulator. With `--no-video`,
Isaac Sim still renders the camera views ACT needs. Expect `max_ticks` in
`$run/smoke/trials/trial_0000/trial.json` under `result.termination_reason`.

```bash
bhp-infer --policy act --checkpoint "$checkpoint" --activity make_coffee \
  --n-tries 1 --seed 7 --max-ticks 8 --no-video --out "$run/smoke" -- --sonic-device cpu
```
