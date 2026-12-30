#!/usr/bin/env bash
#   Ψ₀ pins python==3.11.*, torch==2.7.0, transformers==4.57.1, datasets==3.6.0 and
#   lerobot from a git fork (songlin/lerobot@09929d80). bh_policy is python 3.12 with
#   torch 2.10, datasets 4.8.5 and lerobot 0.5.1 from PyPI. These cannot be merged:
#   lerobot==0.5.1 itself requires python>=3.12 and numpy>=2.0,<2.3, so it cannot be
#   installed on 3.11 beside Ψ₀ -- and both lerobots claim the same distribution name,
#   so only one can exist per environment.
#
# Keep the base Python 3.11 installed. Both .venv/bin/python and pyvenv.cfg refer to it.
# If the link breaks, restore the base interpreter or set PSI0_ROOT to a new directory.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches"

PSI0_REPO="${PSI0_REPO:-https://github.com/physical-superintelligence-lab/Psi0.git}"
# The commit our training runs used. Only a fresh clone is checked out to it: an existing
# checkout is left alone, since policy/dreamzero/setup_env.sh pins the same checkout elsewhere.
PSI0_COMMIT="${PSI0_COMMIT:-a7db4fbb9e3ed55bb46978e890224fa3ff723ad9}"
PSI0_CHECKPOINT_ROOT="${PSI0_CHECKPOINT_ROOT:-${REPO_ROOT}/checkpoints}"
SKIP_WEIGHTS="${SKIP_WEIGHTS:-0}"

source "${REPO_ROOT}/scripts/psi_env_common.sh"
bhp_check_psi_env psi0
[[ "$PSI0_ROOT" == /* ]] || PSI0_ROOT="$PWD/$PSI0_ROOT"
[[ "$PSI0_HOME" == /* ]] || PSI0_HOME="$PWD/$PSI0_HOME"
unset UV_PROJECT_ENVIRONMENT
UV_PYTHON="$(bhp_python311 "$PSI0_ROOT/.venv" "${UV_PYTHON:-}")"
export UV_PYTHON

VLM_CKPT="psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k"
HEADER_CKPT="psi0/postpre.1by1.pad36.2601131206.ckpt.he30k"

echo "[setup_psi0] PSI0_ROOT=${PSI0_ROOT}"

if [[ ! -d "${PSI0_ROOT}/.git" ]]; then
  echo "[setup_psi0] cloning ${PSI0_REPO}"
  git clone "${PSI0_REPO}" "${PSI0_ROOT}"
  git -C "${PSI0_ROOT}" checkout --detach "${PSI0_COMMIT}"
else
  echo "[setup_psi0] checkout already present"
fi

cd "${PSI0_ROOT}"

# Expose the loader setting already consumed by FinetuneTrainer. Preserve local edits.
for patch in "${PATCH_DIR}"/*.patch; do
  [[ -e "${patch}" ]] || continue
  if git apply --reverse --check "${patch}" 2>/dev/null; then
    echo "[setup_psi0] already applied: $(basename "${patch}")"
  elif git apply --check "${patch}" 2>/dev/null; then
    git apply "${patch}"
  else
    echo "[setup_psi0] ERROR: patch neither applies nor is applied: ${patch}" >&2
    exit 1
  fi
done

PSI0_PYTHON="${PSI0_ROOT}/.venv/bin/python"
if [[ ! -x "${PSI0_PYTHON}" ]] || ! "${PSI0_PYTHON}" -c 'import psi, torch' >/dev/null 2>&1; then
  echo "[setup_psi0] uv sync (torch 2.7.0 and dependencies, several GB if missing)"
  uv sync --inexact --group serve --group psi --index-strategy unsafe-best-match
else
  echo "[setup_psi0] .venv already present"
fi

# flash_attn is COMMENTED OUT of their [dependency-groups] psi, but
# FinetuneTrainer.init_qwen3vl_models hardcodes attn_implementation="flash_attention_2".
# L40S/A100/H200 are all supported. --no-build-isolation because it needs torch present.
if ! "${PSI0_PYTHON}" -c "import flash_attn" >/dev/null 2>&1; then
  # uv builds the .venv WITHOUT pip, so install through `uv pip --python`, and prefer
  # the prebuilt wheel: compiling flash-attn from source takes 30+ minutes. The wheel
  # name encodes the exact torch/CUDA/ABI/python combination, so derive it rather than
  # hardcoding one that silently stops matching after a torch bump.
  FA_TAGS="$("${PSI0_PYTHON}" -c '
import sys, torch
major = torch.__version__.split("+")[0].rsplit(".", 1)[0]
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
cu = "cu12" if (torch.version.cuda or "12").startswith("12") else "cu11"
print(f"{cu}torch{major}cxx11abi{abi}", f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
  read -r FA_BUILD FA_PY <<<"${FA_TAGS}"
  FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+${FA_BUILD}-${FA_PY}-${FA_PY}-linux_x86_64.whl"
  echo "[setup_psi0] installing flash-attn: ${FA_URL}"
  if ! uv pip install --python "${PSI0_PYTHON}" "${FA_URL}"; then
    echo "[setup_psi0] prebuilt wheel unavailable; building from source (slow)"
    MAX_JOBS="${MAX_JOBS:-8}" uv pip install --python "${PSI0_PYTHON}" \
      --no-build-isolation flash_attn==2.7.4.post1 || {
      echo "[setup_psi0] WARNING: flash-attn failed. Training dies inside" >&2
      echo "             init_qwen3vl_models, which hardcodes attn_implementation=flash_attention_2." >&2
    }
  fi
fi

# Rollout dependencies. Not in Psi-0's pyproject -- they belong to the simulator -- but
# they resolve against its pins without moving torch or numpy (Psi-0 is already on
# numpy 1.26, which is what the simulator wants), so one environment serves both training
# and rollout and there is no RTC server to manage.
#
# Installed with `uv pip`, NOT added to the lock, which has one consequence worth knowing:
# a later bare `uv sync` PRUNES packages the lockfile does not list, so it would remove
# these (and flash-attn). Re-run this script afterwards, or pass `uv sync --inexact`.
#
# behavior_humanoid and bhddl are deliberately NOT installed: slurm/sbatch_rollout.sh puts them
# on PYTHONPATH from BH_REPO_ROOT, because `pip install -e` would need to write an
# .egg-info into a checkout we may not own.
if ! "${PSI0_PYTHON}" -c "import mujoco, onnxruntime" >/dev/null 2>&1; then
  echo "[setup_psi0] installing rollout dependencies (mujoco, onnxruntime-gpu)"
  uv pip install --python "${PSI0_PYTHON}" \
    mujoco==3.11.0 onnxruntime-gpu==1.23.2 \
    opencv-python scipy imageio imageio-ffmpeg future dora-rs || {
    echo "[setup_psi0] WARNING: rollout dependencies failed; training still works," >&2
    echo "             but slurm/sbatch_rollout.sh with POLICY_BACKEND=psi0 will not." >&2
  }
fi

# scripts/train.py line 4 is `assert load_dotenv()`: without .env it dies before parsing
# a single flag. CUDA_LAUNCH_BLOCKING is deliberately omitted -- .env.sample sets it true,
# which serializes every kernel launch.
if [[ ! -f "${PSI0_ROOT}/.env" ]]; then
  echo "[setup_psi0] writing .env (PSI_HOME=${PSI0_HOME})"
  mkdir -p "${PSI0_HOME}/cache" "${PSI0_HOME}/data"
  cat > "${PSI0_ROOT}/.env" <<ENVEOF
PSI_HOME=${PSI0_HOME}
DATA_HOME=${PSI0_HOME}/data
HF_HOME=${PSI0_HOME}/cache/huggingface
TORCH_HOME=${PSI0_HOME}/cache
UV_CACHE_DIR=${PSI0_HOME}/cache
HF_LEROBOT_HOME=${PSI0_HOME}/data/lerobot
OMP_NUM_THREADS=8
TOKENIZERS_PARALLELISM=false
DEEPSPEED_LOG_LEVEL=warning
TF_CPP_MIN_LOG_LEVEL=3
AV_LOG_LEVEL=quiet
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
ENVEOF
else
  echo "[setup_psi0] .env already present"
fi

if [[ "${SKIP_WEIGHTS}" != "1" ]]; then
  if [[ ! -d "${PSI0_CHECKPOINT_ROOT}/${VLM_CKPT}" ]]; then
    echo "[setup_psi0] downloading weights (~5.8 GB) to ${PSI0_CHECKPOINT_ROOT}"
    mkdir -p "${PSI0_CHECKPOINT_ROOT}"
    HF_HOME="${PSI0_HOME}/cache/huggingface" "${PSI0_ROOT}/.venv/bin/hf" download USC-PSI-Lab/psi-model \
      --include "${VLM_CKPT}/*" "${HEADER_CKPT}/*" \
      --local-dir "${PSI0_CHECKPOINT_ROOT}"
  else
    echo "[setup_psi0] weights already present"
  fi
fi

echo "[setup_psi0] caching the Qwen3-VL config and processor for offline rollouts"
HF_HOME="${PSI0_HOME}/cache/huggingface" "${PSI0_ROOT}/.venv/bin/hf" download \
  Qwen/Qwen3-VL-2B-Instruct --exclude "*.safetensors" "*.bin" "*.pt" "*.pth" >/dev/null || {
  echo "[setup_psi0] WARNING: could not cache Qwen/Qwen3-VL-2B-Instruct; psi0 rollouts" >&2
  echo "             (which run with HF_HUB_OFFLINE=1) will fail until it is cached." >&2
}

echo
echo "[setup_psi0] verifying"
"${PSI0_PYTHON}" - <<'PYEOF'
import importlib.metadata as md
import psi  # noqa: F401
from psi.data.lerobot.compat import LEROBOT_LAYOUT
print("  psi imports OK, LEROBOT_LAYOUT =", LEROBOT_LAYOUT)
for name in ("torch", "transformers", "datasets", "lerobot", "tyro", "pydantic", "numpy", "diffusers"):
    try:
        print(f"  {name:14s} {md.version(name)}")
    except Exception:
        print(f"  {name:14s} MISSING")
PYEOF

cat <<SUMEOF

[setup_psi0] done. PSI0_ROOT=${PSI0_ROOT}

Train on a downloaded LeRobot v3.0 task in bh_policy.

    bhp-train --policy psi0 --dataset ./behavior-humanoid/Office/make_coffee --output-dir ./runs/coffee-psi0/train
SUMEOF
