#!/usr/bin/env bash
# Prepare an isolated XR-1 checkout and portable weight/processor bundle.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches"
XR1_ROOT="${XR1_ROOT:-$(dirname "${REPO_ROOT}")/Xiaomi-Robotics-1}"
XR1_COMMIT=0dd7aef8dc87296246aae812a1f59ccb708e5546
# XR1_HOME (weights, processor bundle, caches): explicit, else DATA_ROOT/xr1_home on the
# shared storage, else checkout-local for a machine without one.
if [[ -z "${XR1_HOME:-}" ]]; then
  if [[ -n "${DATA_ROOT:-}" && -d "${DATA_ROOT}" ]]; then
    XR1_HOME="${DATA_ROOT}/xr1_home"
  else
    XR1_HOME="${REPO_ROOT}/checkpoints/xr1"
  fi
fi
export XR1_HOME
mkdir -p "${XR1_HOME}/cache"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${XR1_HOME}/cache/uv}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-${XR1_HOME}/cache/pip}"
command -v uv >/dev/null || { echo 'Install uv before running setup_env.sh' >&2; exit 1; }
if [[ ! -d "${XR1_ROOT}/.git" ]]; then
  git clone https://github.com/XiaomiRobotics/Xiaomi-Robotics-1.git "${XR1_ROOT}"
fi
if ! git -C "${XR1_ROOT}" cat-file -e "${XR1_COMMIT}^{commit}"; then
  git -C "${XR1_ROOT}" fetch origin "${XR1_COMMIT}"
fi
if [[ "$(git -C "${XR1_ROOT}" rev-parse HEAD)" != "${XR1_COMMIT}" ]]; then
  [[ -z "$(git -C "${XR1_ROOT}" status --porcelain)" ]] || { echo 'XR1 checkout has local changes; refusing to change revision' >&2; exit 1; }
  git -C "${XR1_ROOT}" checkout --detach "${XR1_COMMIT}"
fi
for patch in "${PATCH_DIR}"/*.patch; do
  if git -C "${XR1_ROOT}" apply --reverse --check "${patch}" 2>/dev/null; then
    echo "Already applied: ${patch}"
  else
    git -C "${XR1_ROOT}" apply --check "${patch}"
    git -C "${XR1_ROOT}" apply "${patch}"
  fi
done
XR1_PYTHON="${XR1_PYTHON:-${XR1_ROOT}/.venv/bin/python}"
if [[ ! -x "${XR1_PYTHON}" ]]; then
  uv venv --python "${XR1_BASE_PYTHON:-3.11}" "$(dirname "$(dirname "${XR1_PYTHON}")")"
fi
uv pip install --python "${XR1_PYTHON}" -e "${XR1_ROOT}/xr1"
uv pip install --python "${XR1_PYTHON}" flash-attn==2.8.3 --no-build-isolation
uv pip install --python "${XR1_PYTHON}" av msgpack pyzmq decord
# XR1 uses Python 3.11. Its trainer and server import the adapters via
# PYTHONPATH, leaving the Python 3.12 Policy package in bh_policy.
if [[ -f "${XR1_HOME}/assets.json" ]]; then
  PYTHONPATH="${REPO_ROOT}/src" "${XR1_PYTHON}" -m behavior_humanoid_policy.policy.xr1.download_assets --home "${XR1_HOME}" --verify-only
else
  PYTHONPATH="${REPO_ROOT}/src" "${XR1_PYTHON}" -m behavior_humanoid_policy.policy.xr1.download_assets --home "${XR1_HOME}"
fi
"${XR1_PYTHON}" -c 'import torch, deepspeed, flash_attn; from mibot.models.VLA.XR1 import xr1; import inspect; assert "state_dim" in inspect.signature(xr1).parameters; print("XR1 imports OK", torch.__version__)'
# Training's optimizer, FusedAdam, is a CUDA op DeepSpeed compiles on first use, which needs
# nvcc on the training node. Compile and step it once here when this node has a GPU.
if "${XR1_PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  "${XR1_PYTHON}" -c 'import torch; from deepspeed.ops.adam import FusedAdam; p = torch.nn.Parameter(torch.ones(8, device="cuda")); opt = FusedAdam([p], lr=1e-4); p.sum().backward(); opt.step(); print("XR1 FusedAdam OK")'
else
  echo "No GPU here: FusedAdam is compiled by the first training job, which needs nvcc (CUDA_HOME)."
fi
printf '%s\n' "${XR1_COMMIT}" > "${XR1_ROOT}/.bhp-xr1-pin"
echo "Ready: XR1_ROOT=${XR1_ROOT} XR1_PYTHON=${XR1_PYTHON} XR1_HOME=${XR1_HOME}"
