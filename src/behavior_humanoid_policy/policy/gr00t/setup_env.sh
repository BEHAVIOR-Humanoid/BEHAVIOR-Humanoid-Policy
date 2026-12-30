#!/usr/bin/env bash
# Build the environment NVIDIA Isaac-GR00T N1.7 needs, for both training and rollout.
#
#     src/behavior_humanoid_policy/policy/gr00t/setup_env.sh
#
# GR00T pins python 3.10 + torch 2.7.1 (cu128) + transformers 4.57 + flash-attn, while
# bh_policy is python 3.12 / torch 2.10 / lerobot 0.5.1 -- and lerobot==0.5.1 itself
# requires python>=3.12, so the two cannot be merged.
#
# Unlike Psi-0, which uv gives a checkout-local .venv, this is a plain conda env. It serves
# BOTH training and rollout: numpy stays at 1.26, which is what the simulator wants, so
# mujoco + onnxruntime-gpu are installed here too and behavior_humanoid_policy.policy.gr00t.eval_adapter
# runs the evaluator in-process. That is the whole reason there is no inference server.
#
# Re-running is safe: every step is skipped when its result already exists.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

# Upstream pin. Our changes sit on top of this as the patches in patches/ beside this script,
# applied in order, so the diff stays reviewable and reproducible rather than living in
# someone's worktree.
GR00T_REPO="${GR00T_REPO:-https://github.com/NVIDIA/Isaac-GR00T.git}"
GR00T_COMMIT="${GR00T_COMMIT:-23ace64}"
GR00T_ROOT="${GR00T_ROOT:-$(dirname "${REPO_ROOT}")/Isaac-GR00T}"
GR00T_CONDA_ENV="${GR00T_CONDA_ENV:-gr00t}"
PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches"

TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.7.4.post1}"

echo "[setup_gr00t] repo root   = ${REPO_ROOT}"
echo "[setup_gr00t] gr00t root  = ${GR00T_ROOT}"
echo "[setup_gr00t] conda env   = ${GR00T_CONDA_ENV}"

# 1. the checkout, pinned and patched
if [[ ! -d "${GR00T_ROOT}/.git" ]]; then
  echo "[setup_gr00t] cloning ${GR00T_REPO}"
  git clone "${GR00T_REPO}" "${GR00T_ROOT}"
else
  echo "[setup_gr00t] checkout already present"
fi

cd "${GR00T_ROOT}"
if ! git cat-file -e "${GR00T_COMMIT}^{commit}" 2>/dev/null; then
  git fetch --all --tags
fi
# Detach at the pin ONLY when we are not already sitting on the patched tree; re-running
# after the patch is applied must not throw the patch away.
if git diff --quiet && git diff --cached --quiet; then
  if ! git log -1 --format=%s | grep -q "GR00T_STATE_NOISE"; then
    echo "[setup_gr00t] checking out ${GR00T_COMMIT}"
    git checkout --detach "${GR00T_COMMIT}"
  fi
else
  echo "[setup_gr00t] WARNING: working tree is dirty; leaving it alone" >&2
fi

for patch in "${PATCH_DIR}"/*.patch; do
  [[ -e "${patch}" ]] || continue
  if git apply --reverse --check "${patch}" 2>/dev/null; then
    echo "[setup_gr00t] already applied: $(basename "${patch}")"
  elif git apply --check "${patch}" 2>/dev/null; then
    echo "[setup_gr00t] applying $(basename "${patch}")"
    git apply "${patch}"
  else
    echo "[setup_gr00t] ERROR: $(basename "${patch}") neither applies nor is applied." >&2
    echo "               The checkout is not at ${GR00T_COMMIT}, or has other edits." >&2
    exit 1
  fi
done

# The hooks the patches add. Checked by content, because a silently unpatched checkout
# trains with the WRONG (gated) backbone, no proprio noise, or whole-episode video decodes
# (several times slower at our episode_sampling_rate), and all three failures are quiet;
# without 0003 a failed write can leave an empty relative_stats.json that breaks later runs.
for hook in GR00T_BACKBONE_MODEL_NAME:gr00t/experiment/launch_finetune.py \
            GR00T_STATE_NOISE:gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py \
            episode_loader.get_episode:gr00t/data/dataset/sharded_single_step_dataset.py \
            read_rel_stats:gr00t/data/dataset/lerobot_episode_loader.py; do
  name="${hook%%:*}"; file="${hook#*:}"
  if ! grep -q "${name}" "${GR00T_ROOT}/${file}"; then
    echo "[setup_gr00t] ERROR: ${file} has no ${name} hook after patching." >&2
    exit 1
  fi
done
echo "[setup_gr00t] all patch hooks present"

# 2. the conda env
CONDA_SH="${CONDA_SH:-$(dirname "$(dirname "$(command -v conda 2>/dev/null || echo /nonexistent)")")/etc/profile.d/conda.sh}"
if [[ ! -f "${CONDA_SH}" ]]; then
  echo "[setup_gr00t] ERROR: cannot find conda.sh (set CONDA_SH=...)" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${CONDA_SH}"

if ! conda env list | awk '{print $1}' | grep -qx "${GR00T_CONDA_ENV}"; then
  echo "[setup_gr00t] creating conda env ${GR00T_CONDA_ENV} (python 3.10)"
  conda create -y -n "${GR00T_CONDA_ENV}" python=3.10 pip
else
  echo "[setup_gr00t] conda env ${GR00T_CONDA_ENV} already exists"
fi
conda activate "${GR00T_CONDA_ENV}"

GR00T_PYTHON="$(command -v python)"
echo "[setup_gr00t] interpreter = ${GR00T_PYTHON}"

# A failed `conda activate` is silent, and in a batch shell it is easy to miss. Without
# this guard the installs below land in whatever interpreter is first on PATH -- which
# on this cluster is Debian's externally-managed python 3.12, so the run dies several
# minutes in with a PEP 668 wall of text that names neither conda nor this script.
case "${GR00T_PYTHON}" in
  *"/envs/${GR00T_CONDA_ENV}/bin/python") ;;
  *) echo "[setup_gr00t] FATAL: conda activate did not take; refusing to install into ${GR00T_PYTHON}" >&2
     exit 1 ;;
esac
# python -m pip, never bare `pip`: it binds the install to the interpreter above rather
# than to whatever pip PATH happens to resolve.
PIP=("${GR00T_PYTHON}" -m pip)

# torch first and from its own index: installing it as a transitive dependency picks a
# default-CUDA wheel that flash-attn then refuses to build against.
if ! python -c "import torch" 2>/dev/null; then
  echo "[setup_gr00t] installing torch ${TORCH_VERSION} (${TORCH_INDEX})"
  "${PIP[@]}" install "torch==${TORCH_VERSION}" torchvision --index-url "${TORCH_INDEX}"
fi

# flash-attn BEFORE the editable install, not after. Isaac-GR00T's pyproject pins
# flash-attn==2.7.4.post1, so `pip install -e` resolves it transitively -- and flash-attn's
# setup.py imports torch at build time, which pip's isolated build env does not have. That
# is exactly how build 17424251 died ("No module named 'torch'" from inside pip's build
# overlay), taking every other GR00T dependency down with it: tyro was never installed
# and the training run died in 36 s on `import tyro`. Installing flash-attn here, with
# torch already present, means the editable install finds the pin satisfied.
#
# Prebuilt wheel first. GR00T's own pyproject carries wheel URLs, but only under
# [tool.uv.sources] (pip ignores them) and only for cxx11abiFALSE -- torch 2.7.1 from the
# cu128 index is abiTRUE, so even uv would pick a mismatched binary. Derive the tag from
# the torch that is actually installed, as policy/psi0/setup_env.sh does; fall back to a
# source build (30+ min) only if the wheel is missing.
if ! python -c "import flash_attn" 2>/dev/null; then
  FA_TAGS="$("${GR00T_PYTHON}" -c '
import sys, torch
major = torch.__version__.split("+")[0].rsplit(".", 1)[0]
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
cu = "cu12" if (torch.version.cuda or "12").startswith("12") else "cu11"
print(f"{cu}torch{major}cxx11abi{abi}", f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
  read -r FA_BUILD FA_PY <<<"${FA_TAGS}"
  FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+${FA_BUILD}-${FA_PY}-${FA_PY}-linux_x86_64.whl"
  echo "[setup_gr00t] installing flash-attn ${FLASH_ATTN_VERSION}: ${FA_URL}"
  if ! "${PIP[@]}" install "${FA_URL}"; then
    echo "[setup_gr00t] prebuilt wheel unavailable; building from source (slow)"
    # --no-build-isolation: flash-attn's setup.py imports torch, which build isolation hides.
    MAX_JOBS="${MAX_JOBS:-8}" "${PIP[@]}" install --no-build-isolation "flash-attn==${FLASH_ATTN_VERSION}"
  fi
fi

echo "[setup_gr00t] installing Isaac-GR00T (editable)"
"${PIP[@]}" install -e "${GR00T_ROOT}"


# 3. rollout extras -- what makes the in-process evaluator possible
echo "[setup_gr00t] installing mujoco + onnxruntime-gpu for rollout"
# Match the simulator and Psi0: with MuJoCo 3.13.0, BHDDL's joint-type
# membership check rejects valid hinges, preventing open/close task initialization.
"${PIP[@]}" install mujoco==3.11.0 onnxruntime-gpu
# What behavior_humanoid and bhddl import that GR00T does not already bring -- the same
# extras policy/psi0/setup_env.sh installs. Without `future`, bhddl fails at import and the first
# real gr00t rollout died in its --help probe. "numpy<2" rides along so pip resolves these
# against the pin instead of upgrading past it.
echo "[setup_gr00t] installing the simulator's remaining imports"
"${PIP[@]}" install future imageio-ffmpeg dora-rs "numpy<2"

python - <<'PY'
import numpy
major = int(numpy.__version__.split(".")[0])
if major >= 2:
    raise SystemExit(
        f"numpy is {numpy.__version__}. The simulator's compiled extensions want 1.26, and "
        "the in-process rollout shim (behavior_humanoid_policy.policy.gr00t.eval_adapter) depends on GR00T "
        "and the simulator sharing one interpreter. Pin numpy<2 in this env, or move the "
        "rollout behind an inference server."
    )
print(f"[setup_gr00t] numpy {numpy.__version__} -- compatible with the simulator")
PY

# 4. what still has to be done by hand
cat <<'NOTE'

[setup_gr00t] done.

Two things this script deliberately does NOT do:

  1. HuggingFace access. The default backbone, nvidia/Cosmos-Reason2-2B, is GATED, and the
     reference runs used it. Accept the license on the model page (logged in), then log in
     ONCE on the cluster, to the file every launcher reads:

         HF_TOKEN_PATH="$HOME/.cache/huggingface/token" hf auth login

     with HOME being the home your jobs run with (CLUSTER_HOME, when that is set).

     To avoid the gate entirely, train with an ungated backbone of the same architecture:

         GR00T_BACKBONE_MODEL_NAME=Qwen/Qwen3-VL-2B-Instruct POLICY_TYPE=gr00t ... sbatch slurm/sbatch_train_lerobot.sh

     Whichever is chosen is written into every checkpoint's processor_config.json and must
     still resolve at INFERENCE time, so do not switch between them for one model.

  2. Warming the HF cache. Rollouts run with HF_HUB_OFFLINE=1, and Gr00tPolicy rebuilds the
     vision processor from that backbone name, so fetch it once on a login node first:

         python -c "from transformers import AutoProcessor; AutoProcessor.from_pretrained('nvidia/Cosmos-Reason2-2B')"

NOTE
