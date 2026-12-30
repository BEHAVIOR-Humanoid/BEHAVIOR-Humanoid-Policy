<p align="center">
  <a href="https://behavior-humanoid.stanford.edu/"><img src="docs/readme/behavior-humanoid-policy.svg" width="800" alt="BEHAVIOR Humanoid Policy"/></a>
</p>

<p align="center">
  <strong>Train and evaluate whole-body policies for the Unitree G1</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44088"><img src="docs/readme/nav/paper.svg" width="95" height="40" alt="Paper"/></a>&thinsp;
  <a href="https://behavior-humanoid.stanford.edu/"><img src="docs/readme/nav/website.svg" width="112" height="40" alt="Website"/></a>&thinsp;
  <a href="https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid"><img src="docs/readme/nav/benchmark-repository.svg" width="216" height="40" alt="Benchmark Repository"/></a>&thinsp;
  <a href="https://behavior-humanoid.stanford.edu/documentation/"><img src="docs/readme/nav/docs.svg" width="90" height="40" alt="Docs"/></a>&thinsp;
  <a href="docs/datasets.md"><img src="docs/readme/nav/dataset.svg" width="105" height="40" alt="Dataset"/></a>&thinsp;
  <a href="https://behavior-humanoid.stanford.edu/leaderboard/"><img src="docs/readme/nav/leaderboard.svg" width="139" height="40" alt="Leaderboard"/></a>
</p>

## <sub><img src="docs/readme/sections/controllers.svg" width="38" height="29" alt=""/></sub>Supported policies

All seven policies train on [LeRobot v3.0 demonstrations](docs/datasets.md). All except ACT and Diffusion also use language instructions.

| Policy | `--policy` |
| --- | --- |
| [ACT](src/behavior_humanoid_policy/policy/act/README.md) | `act` |
| [Diffusion](src/behavior_humanoid_policy/policy/diffusion/README.md) | `diffusion` |
| [π0.5](src/behavior_humanoid_policy/policy/pi05/README.md) | `pi05` |
| [GR00T N1.7](src/behavior_humanoid_policy/policy/gr00t/README.md) | `gr00t` |
| [Ψ₀](src/behavior_humanoid_policy/policy/psi0/README.md) | `psi0` |
| [XR1](src/behavior_humanoid_policy/policy/xr1/README.md) | `xr1` |
| [DreamZero](src/behavior_humanoid_policy/policy/dreamzero/README.md) | `dreamzero` |

## <sub><img src="docs/readme/sections/start.svg" width="38" height="29" alt=""/></sub>Quick start

### Set up training environment

Use Linux with Git, Python 3.9 or later, and conda. Clone the repositories side by side. Skip any repo you already have.
GR00T and Ψ₀ can skip the BHDDL submodule step until rollout.

```bash
git clone https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid.git Behavior-Humanoid
git clone https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy.git
cd Behavior-Humanoid
git submodule update --init -- bhddl
./bh
```

Check the [model requirements](docs/training.md#model-requirements) before installation.
Choose **Install Environment** > **Policy (Training & Inference)** and select your model.
Review the commands and press **y** to create or update `bh_policy`. ACT and Diffusion share one installation.

### Download Dataset

Use your local data or reopen `./bh` and choose **Download** > **Training Dataset**.
The examples below use the default download directory, `~/datasets/BEHAVIOR-Humanoid`.

### Policy training

Exit the menu and switch to the Policy repo.

```bash
cd ../BEHAVIOR-Humanoid-Policy
conda activate bh_policy
```

Replace `<policy>` with a value from the table above. Use a new output directory for each run.
Adjust the [GPU count and batch size](docs/training.md#training-options) to fit your hardware.

```text
bhp-train --policy <policy> --dataset <dataset-dir> --output-dir <output-dir>
```

For **Single Task**, pass the task directory.

```text
bhp-train --policy <policy> --dataset ~/datasets/BEHAVIOR-Humanoid/Office/make_coffee \
  --output-dir ./runs/coffee/train
```

For **Entire Scene**, pass the scene directory. Download all 10 tasks to cover `Office`.

```text
bhp-train --policy <policy> --dataset ~/datasets/BEHAVIOR-Humanoid/Office \
  --output-dir ./runs/office/train
```

For **Full Dataset**, pass the dataset root. The launcher uses only the tasks you downloaded across scenes.
Download all 50 tasks to train on the full dataset.

```text
bhp-train --policy <policy> --dataset ~/datasets/BEHAVIOR-Humanoid \
  --output-dir ./runs/all/train
```

The first run merges multiple tasks automatically. Add `--dry-run` to preview the command.
To save space, set [`BHP_DATASET_CACHE`](docs/datasets.md#dataset-cache) outside the dataset on the same filesystem.

### Policy inference

<a name="prepare-the-simulator"></a>
Rollouts require an NVIDIA RTX GPU. If you already have the simulator and assets, skip this setup.
In the Benchmark repo, run `./bh` and choose **Install Environment** > **Simulator**.
Reopen `./bh` and choose **Download** > **Simulation Assets**.

Back in the Policy repo with `bh_policy` active, set `BH_REPO_ROOT` to the Benchmark checkout.

```bash
export BH_REPO_ROOT="$(dirname "$PWD")/Behavior-Humanoid"
```

```text
bhp-infer --policy <policy> --checkpoint <checkpoint-dir> --activity <task> --out <output-dir> --n-tries 20
```

[ACT walkthrough](docs/quickstart.md) · [Rollouts](docs/rollout.md) · [Custom Policy and Controller](docs/rollout.md#custom-policies-and-controllers)

## <sub><img src="docs/readme/sections/license.svg" width="38" height="29" alt=""/></sub>License

The BEHAVIOR Humanoid Policy code is released under the [MIT License](LICENSE).
Third-party code, datasets, and model weights have their own license terms.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&amp;labelColor=334155" height="22" alt="License MIT"/></a>
</p>
