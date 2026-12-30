#!/usr/bin/env bash
set -euo pipefail
unset VIRTUAL_ENV PYTHONHOME

cd "$(dirname "${BASH_SOURCE[0]}")/.."
policy_dir=src/behavior_humanoid_policy/policy
ENV_NAME="${ENV_NAME:-bh_policy}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
policy=""
dry_run=0

usage() {
  echo "Usage: scripts/setup_env.sh [--policy NAME] [--dry-run]"
  echo "Install the shared launcher and optionally one policy's training dependencies."
  printf 'Policies:'
  for recipe in "$policy_dir"/*/train.yaml; do
    folder=${recipe%/*}
    printf ' %s' "${folder##*/}"
  done
  printf '\n'
  echo "Use --dry-run to preview without conda, downloads or file changes."
}

fail() { echo "setup_env.sh: $*" >&2; exit 2; }

while (( $# )); do
  case "$1" in
    --policy)
      [[ -z "$policy" && -n "${2:-}" ]] || fail "specify one --policy NAME"
      policy=$2
      [[ "$policy" =~ ^[a-z0-9_]+$ && -f "$policy_dir/$policy/train.yaml" ]] ||
        fail "unknown policy '$policy' (see --help)"
      shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option '$1' (see --help)" ;;
  esac
done

run() {
  if (( dry_run )); then echo "$*"; else "$@"; fi
}

activate_env() {
  local name=$1 version=$2
  if (( dry_run )); then
    echo "Create or reuse conda env $name (python=$version)"
  elif [[ "$name" == base || "$name" == root ]]; then
    fail "set ENV_NAME to a dedicated conda environment instead of '$name'"
  elif ! conda env list | awk '{print $1}' | grep -Fx -- "$name" >/dev/null; then
    conda create -y -n "$name" "python=$version" pip
  fi
  run conda activate "$name"
  (( dry_run )) && return 0

  local python
  python=$(command -v python || true)
  [[ "${CONDA_PREFIX:-}" == */"$name" && "${CONDA_DEFAULT_ENV:-}" != base &&
     "$python" == "$CONDA_PREFIX/bin/python" ]] ||
    fail "conda activate $name selected CONDA_PREFIX=${CONDA_PREFIX:-unset}, python=${python:-missing}. Check PATH and retry."
  if ! python -m pip --version >/dev/null 2>&1; then
    conda install -y -n "$name" pip
  fi
}

REPO_ROOT="$PWD"
source "$REPO_ROOT/scripts/psi_env_common.sh"

install=.
installer="$policy_dir/$policy/setup_env.sh"
gr00t_env=${GR00T_CONDA_ENV:-gr00t}
case "$policy" in
  ""|act|diffusion) installer="" ;;
  pi05) installer=""; install='.[pi05]' ;;
  gr00t)
    echo "GR00T uses conda env $gr00t_env (python=3.10). Prepare backbone access separately." ;;
  xr1)
    if [[ -z "${XR1_HOME:-}" ]]; then
      XR1_HOME="$PWD/checkpoints/xr1"
      if [[ -d "${DATA_ROOT:-}" ]]; then XR1_HOME="$DATA_ROOT/xr1_home"; fi
    fi
    export XR1_HOME
    echo "XR1 will verify or download the 9.52 GiB weights and processor bundle in $XR1_HOME." ;;
  psi0|dreamzero)
    bhp_check_psi_env "$policy" preflight
    if [[ "$policy" == psi0 ]]; then
      echo "Psi0 uses $PSI0_ROOT/.venv (uv, Python 3.11), PSI0_HOME=$PSI0_HOME"
      if [[ "${SKIP_WEIGHTS:-0}" != 1 ]]; then
        echo "Psi0 downloads about 5.8 GB of weights to ${PSI0_CHECKPOINT_ROOT:-$PWD/checkpoints} if missing."
      fi
    else
      echo "DreamZero uses $DREAMZERO_ROOT/.venv-dreamzero (uv, Python 3.11), DREAMZERO_HOME=$DREAMZERO_HOME"
      if [[ "${SKIP_WEIGHTS:-0}" != 1 ]]; then
        echo "DreamZero downloads the DreamZero-AgiBot weights and the UMT5 tokenizer."
      fi
    fi ;;
esac
[[ -z "$installer" || -f "$installer" ]] || fail "missing $installer"
if [[ "$policy" == gr00t && "$ENV_NAME" == "$gr00t_env" ]]; then
  fail "use separate conda envs for the launcher and GR00T"
fi

if (( ! dry_run )); then
  if [[ -z "${CONDA_SH:-}" ]]; then
    command -v conda >/dev/null || fail "conda is required but was not found on PATH"
    CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
  fi
  export CONDA_SH
  # shellcheck source=/dev/null
  source "$CONDA_SH"
fi

activate_env "$ENV_NAME" "$PYTHON_VERSION"
run python -m pip install --upgrade pip
run python -m pip install -e "$install"
if (( ! dry_run )); then
  python -m pip show lerobot
  lerobot-train --help >/dev/null
  bhp-dataset --help >/dev/null
  bhp-train --help >/dev/null
  bhp-infer --help >/dev/null
fi

if [[ "$policy" == pi05 ]]; then
  if (( dry_run )); then
    echo "Check the Transformers version required by lerobot[pi]."
  else
    python -c 'from behavior_humanoid_policy.policy.pi05.train_adapter import check_transformers_fork; check_transformers_fork()'
  fi
  if [[ "${SKIP_WEIGHTS:-0}" != 1 ]]; then
    echo "Preparing the default pi0.5 base requires Hugging Face access to google/paligemma-3b-pt-224."
    run python -m behavior_humanoid_policy.policy.pi05.prepare_base --no-clobber
  fi
elif [[ "$policy" == psi0 || "$policy" == dreamzero ]]; then
  run python -m pip install 'uv>=0.9'
elif [[ "$policy" == xr1 ]] && ! command -v uv >/dev/null; then
  run python -m pip install uv
fi
if [[ -n "$installer" ]]; then
  run bash "$installer"
fi

echo "To use the launcher:"
printf 'conda activate %q\n' "$ENV_NAME"
if [[ "$policy" == xr1 ]]; then
  printf 'export XR1_HOME=%q\n' "$XR1_HOME"
fi
