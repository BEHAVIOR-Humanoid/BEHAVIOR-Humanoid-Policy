#!/usr/bin/env bash
# Build DreamZero in an isolated checkout-local environment without touching .venv.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREAMZERO_REPO="${DREAMZERO_REPO:-https://github.com/physical-superintelligence-lab/Psi0.git}"
DREAMZERO_COMMIT="${DREAMZERO_COMMIT:-617f4c9be20fd222e25367c71834e7fce1919673}"
source "${REPO_ROOT}/scripts/psi_env_common.sh"
bhp_check_psi_env dreamzero
[[ "${DREAMZERO_ROOT}" == /* ]] || DREAMZERO_ROOT="$PWD/$DREAMZERO_ROOT"
[[ "${DREAMZERO_HOME}" == /* ]] || DREAMZERO_HOME="$PWD/$DREAMZERO_HOME"
DZ_PYTHON="${DREAMZERO_ROOT}/.venv-dreamzero/bin/python"
unset UV_PROJECT_ENVIRONMENT UV_PYTHON
DREAMZERO_BASE_PYTHON="$(bhp_python311 "$DREAMZERO_ROOT/.venv-dreamzero" "${DREAMZERO_BASE_PYTHON:-}")"

PATCH_DIR="${HERE}/patches"
CONFIG_SRC="${HERE}/configs/g1_bh.yaml"
CONFIG_DST="${DREAMZERO_ROOT}/src/dreamzero/groot/vla/configs/data/dreamzero/g1_bh.yaml"

# Torch's CUDA wheels alone are several GB. Never let uv/pip stage them under a small
# home-directory cache: extraction can exceed the user's quota before installation.
export HF_HOME="${DREAMZERO_HOME}/cache"
export HF_HUB_CACHE="${HF_HOME}/hub"
export PSI_HOME="${DREAMZERO_HOME}"
export XDG_CACHE_HOME="${DREAMZERO_HOME}/cache"
mkdir -p "${DREAMZERO_HOME}/cache/uv" "${DREAMZERO_HOME}/cache/pip"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${DREAMZERO_HOME}/cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${DREAMZERO_HOME}/cache/pip}"

if [[ ! -e "${DREAMZERO_ROOT}/.git" ]]; then
  git clone "${DREAMZERO_REPO}" "${DREAMZERO_ROOT}"
  git -C "${DREAMZERO_ROOT}" checkout --detach "${DREAMZERO_COMMIT}"
elif [[ "$(git -C "${DREAMZERO_ROOT}" rev-parse HEAD)" != "${DREAMZERO_COMMIT}" ]]; then
  echo "ERROR: expected ${DREAMZERO_COMMIT} at ${DREAMZERO_ROOT}. Choose a separate DREAMZERO_ROOT." >&2
  exit 1
fi
cd "${DREAMZERO_ROOT}"
for patch in "${PATCH_DIR}"/*.patch; do
  if git apply --reverse --check "${patch}" 2>/dev/null; then
    echo "[setup_dreamzero] already applied: $(basename "${patch}")"
  elif git apply --check "${patch}" 2>/dev/null; then
    git apply "${patch}"
  else
    echo "ERROR: $(basename "${patch}") neither applies nor is already applied." >&2
    exit 1
  fi
done
install -D -m 0644 "${CONFIG_SRC}" "${CONFIG_DST}"
printf '%s\n' "${DREAMZERO_COMMIT}" > "${DREAMZERO_ROOT}/.bhp-dreamzero-pin"

if [[ ! -x "${DZ_PYTHON}" ]]; then
  uv venv "${DREAMZERO_ROOT}/.venv-dreamzero" --python "${DREAMZERO_BASE_PYTHON}"
fi
GIT_LFS_SKIP_SMUDGE=1 uv pip install --python "${DZ_PYTHON}" -e "${DREAMZERO_ROOT}" \
  -r "${DREAMZERO_ROOT}/baselines/dreamzero/requirements-dreamzero.txt" \
  -c "${HERE}/constraints.txt" accelerate==1.14.0 deepspeed==0.17.6 msgpack pyzmq
if ! "${DZ_PYTHON}" -c 'import flash_attn; raise SystemExit(flash_attn.__version__.split("+")[0] != "2.8.3")' 2>/dev/null; then
  flash_attn=flash-attn==2.8.3
  if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    abi="$("${DZ_PYTHON}" -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')"
    flash_attn="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abi${abi}-cp311-cp311-linux_x86_64.whl"
  fi
  uv pip install --python "${DZ_PYTHON}" --no-build-isolation "${flash_attn}"
fi

if [[ ! -e "${DREAMZERO_ROOT}/.env" ]]; then
  printf 'PSI_HOME=%s\nHF_HOME=%s/cache\nXDG_CACHE_HOME=%s/cache\nTOKENIZERS_PARALLELISM=false\n' \
    "${DREAMZERO_HOME}" "${DREAMZERO_HOME}" "${DREAMZERO_HOME}" > "${DREAMZERO_ROOT}/.env"
else
  echo "[setup_dreamzero] preserving existing ${DREAMZERO_ROOT}/.env"
fi
if [[ "${SKIP_WEIGHTS:-0}" != 1 ]]; then
  checkpoints="${DREAMZERO_HOME}/cache/checkpoints"
  mkdir -p "${checkpoints}"
  hf="${DREAMZERO_ROOT}/.venv-dreamzero/bin/hf"
  "${hf}" download GEAR-Dreams/DreamZero-AgiBot --local-dir "${checkpoints}/DreamZero-AgiBot"
  "${hf}" download google/umt5-xxl \
    special_tokens_map.json spiece.model tokenizer.json tokenizer_config.json config.json \
    --local-dir "${checkpoints}/umt5-xxl"
fi
"${DZ_PYTHON}" -c 'import torch, deepspeed, flash_attn, dreamzero.groot; print("DreamZero OK", torch.__version__, deepspeed.__version__)'
echo "[setup_dreamzero] done: DREAMZERO_ROOT=${DREAMZERO_ROOT} DREAMZERO_PYTHON=${DZ_PYTHON}"
