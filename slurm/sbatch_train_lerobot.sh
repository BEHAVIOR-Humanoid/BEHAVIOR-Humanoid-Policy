#!/usr/bin/env bash
# The submitter sets the partition, account and GPU type. The lines below are
# generic defaults for a hand-run sbatch: one GPU of any type.
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=lerobot_diffusion
# Create logs/ before submission or pass writable --output and --error paths to sbatch.
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=100G
#SBATCH --mail-type=START,END,FAIL
# Pass --mail-user=you@example.edu on the sbatch command line if you want mail.

set -euo pipefail

BHP_REPO_ROOT="${BHP_REPO_ROOT:-${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}}"
[[ "${BHP_REPO_ROOT##*/}" == slurm ]] && BHP_REPO_ROOT="${BHP_REPO_ROOT%/*}"
if [[ ! -f "${BHP_REPO_ROOT}/scripts/cluster_common.sh" ]]; then
  echo "error: ${BHP_REPO_ROOT}/scripts/cluster_common.sh not found." >&2
  echo "       Set REPO_ROOT to this repo's checkout (sbatch runs the script from a spool" >&2
  echo "       directory, so it cannot find itself)." >&2
  exit 2
fi
# shellcheck source=scripts/cluster_common.sh
source "${BHP_REPO_ROOT}/scripts/cluster_common.sh"
bhp_status_begin train

# Before accepting the output, only write status outside it. In particular, a
# setup failure must not create the directory LeRobot expects to be absent.
OUTPUT_ACCEPTED=0
bhp_train_exit() {
  local rc="$1" output status
  if [[ -n "${OUTPUT_DIR:-}" && ( "${OUTPUT_ACCEPTED}" == 0 || -L "${OUTPUT_DIR}" ||
        ( "$rc" != 0 && ! -e "${OUTPUT_DIR}" ) ) ]]; then
    BHP_STATUS_TARGET=""
    if [[ -n "${BHP_STATUS_DIR:-}" ]] &&
       output="$(bhp_resolve_dir "${OUTPUT_DIR}")" && status="$(bhp_resolve_dir "${BHP_STATUS_DIR}")" &&
       [[ "${status%/}/status.json/" != "${output%/}/"* &&
          ! -d "${status}/status.json" && ! -L "${status}/status.json" ]]; then
      BHP_STATUS_TARGET="${status}"
    elif [[ ! -e "${OUTPUT_DIR}" && ! -L "${OUTPUT_DIR}" && -d "${OUTPUT_DIR%/*}" ]]; then
      BHP_STATUS_TARGET="$(mktemp -d "${OUTPUT_DIR}.failed.XXXXXXXX")" || BHP_STATUS_TARGET=""
      [[ -z "${BHP_STATUS_TARGET}" ]] || echo "Failure status: ${BHP_STATUS_TARGET}/status.json" >&2
    fi
  fi
  bhp_write_status "$rc"
}
trap 'bhp_train_exit $?' EXIT

REPO_ROOT="${BHP_REPO_ROOT}"
CONDA_ENV="${CONDA_ENV:-bh_policy}"

if [[ ! -d "${REPO_ROOT}/src/behavior_humanoid_policy" ]]; then
  bhp_die "REPO_ROOT=${REPO_ROOT} is not a Behavior-humanoid-policy checkout (no src/behavior_humanoid_policy)"
fi

# DATA_ROOT is the shared storage holding the converted datasets, the policy homes and the
# caches. Export DATA_ROOT before submission.
bhp_require_data_root

# For a direct submission, set DATASET_DIR or select a converted task with TASK and SCENE.
# pi0.5:
#   POLICY_TYPE=pi05 TASK=pick_grocery_from_left_shelf_to_cart sbatch -J lerobot_pi05 $0
# needs two one-time prerequisites in the ${CONDA_ENV} env, both checked by the
# recipe's preflight before lerobot-train launches:
#   1. LeRobot's transformers pin:     pip install 'lerobot[pi]==<installed lerobot version>'
#      (LeRobot 0.4 needed its fork instead: pip install -e '<lerobot checkout>[pi]')
#   2. the baked base checkpoint:      HF_TOKEN=... python -m behavior_humanoid_policy.policy.pi05.prepare_base
#      (the default action_init's; EXTRA_ARGS="--action_init new_expert|pretrained" trains
#      from another, baked with --action-init <value>)
# HF_TOKEN must be exported to reach sbatch (the default --export=ALL carries it).
TASK="${TASK:-}"
POLICY_TYPE="${POLICY_TYPE:-diffusion}"
if [[ -n "${DATASET_REPO_ID:-}" || -n "${DATASET_REVISION:-}" ]]; then
  bhp_die "Training no longer accepts DATASET_REPO_ID or DATASET_REVISION. Download the data and set DATASET_DIR."
fi
if [[ -z "${TASK}" && -z "${DATASET_DIR:-}" ]]; then
  bhp_die "Set DATASET_DIR to a local dataset or select a converted task with TASK."
fi
RUN_NAME="${TASK:-$(basename "${DATASET_DIR}")}"

# SLURM_JOB_ID is unset off-cluster, and the old literal 'manual' fallback made two
# consecutive manual runs write into the same directory.
RUN_STAMP="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
if [[ -z "${OUTPUT_DIR:-}" ]]; then
  OUTPUT_DIR="${REPO_ROOT}/outputs_lw/train/${RUN_NAME}-${POLICY_TYPE}-${RUN_STAMP}"
  if [[ -z "${SLURM_JOB_ID:-}" && -e "${OUTPUT_DIR}" ]]; then
    OUTPUT_DIR+="-$$"
  fi
fi
[[ "${OUTPUT_DIR}" == /* ]] || OUTPUT_DIR="${PWD}/${OUTPUT_DIR}"
# A trailing slash follows symlinks and makes parent creation touch the output itself.
while [[ "${OUTPUT_DIR}" != / && "${OUTPUT_DIR}" == */ ]]; do OUTPUT_DIR="${OUTPUT_DIR%/}"; done
if [[ -L "${OUTPUT_DIR}" || ( -e "${OUTPUT_DIR}" && ! -d "${OUTPUT_DIR}" ) ]]; then
  bhp_die "refusing unsafe output path: ${OUTPUT_DIR}"
fi

mkdir -p "${OUTPUT_DIR%/*}"
bhp_status_str out_dir "${OUTPUT_DIR}"
bhp_status_str policy_type "${POLICY_TYPE}"
bhp_status_str_or_null task "${TASK}"
bhp_status_raw final_checkpoint null
bhp_status_raw final_step null

# Ψ₀ runs out of its OWN checkout and interpreter (python 3.11 + torch 2.7 + a forked
# lerobot, none of which can coexist with bh_policy). CONDA_ENV stays bh_policy: that is
# where train.py itself runs, and it merely SPAWNS the Ψ₀ interpreter.
if [[ "${POLICY_TYPE}" == "xr1" ]]; then
  export XR1_ROOT="${XR1_ROOT:-$(dirname "${REPO_ROOT}")/Xiaomi-Robotics-1}"
  export XR1_PYTHON="${XR1_PYTHON:-${XR1_ROOT}/.venv/bin/python}"
  export XR1_HOME="${XR1_HOME:-${DATA_ROOT}/xr1_home}"
  CACHE_ROOT="${CACHE_ROOT:-${XR1_HOME}/cache}"
  if [[ "${BHP_DRY_RUN:-0}" != "1" ]]; then
    source "${BHP_REPO_ROOT}/src/behavior_humanoid_policy/policy/xr1/training_runtime.sh"
  fi
fi
if [[ "${POLICY_TYPE}" == "psi0" ]]; then
  export PSI0_ROOT="${PSI0_ROOT:-$(dirname "${REPO_ROOT}")/Psi0}"
  # Beside pi0.5's baked checkpoint, under the repo's gitignored checkpoints/.
  export PSI0_CHECKPOINT_ROOT="${PSI0_CHECKPOINT_ROOT:-${REPO_ROOT}/checkpoints}"
  export PSI0_NPROC_PER_NODE="${PSI0_NPROC_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
  [[ "${PSI0_NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || PSI0_NPROC_PER_NODE=1
  export PSI0_NPROC_PER_NODE
  # ~6.3 GB of weights, a ~600 MB arrow cache and ~10 GB per checkpoint: keep all of it on
  # the bulk storage under DATA_ROOT, not on a quota-limited home.
  CACHE_ROOT="${CACHE_ROOT:-${PSI0_HOME:-${DATA_ROOT}/psi0_home}/cache}"
fi

# GR00T likewise runs from its OWN checkout and interpreter (python 3.10 + torch 2.7.1
# cu128 + flash-attn). CONDA_ENV stays bh_policy for the same reason as Psi-0: that is
# where train.py runs, and it merely SPAWNS the GR00T interpreter.
if [[ "${POLICY_TYPE}" == "gr00t" ]]; then
  export GR00T_ROOT="${GR00T_ROOT:-$(dirname "${REPO_ROOT}")/Isaac-GR00T}"
  # ~7 GB of base model plus the gated backbone, and HF caches them under HF_HOME: keep
  # all of it on the bulk storage under DATA_ROOT, not on a quota-limited home.
  CACHE_ROOT="${CACHE_ROOT:-${DATA_ROOT}/gr00t_home/cache}"
fi

if [[ "${POLICY_TYPE}" == "dreamzero" ]]; then
  export DREAMZERO_ROOT="${DREAMZERO_ROOT:-$(dirname "${REPO_ROOT}")/Psi0-DreamZero}"
  export DREAMZERO_PYTHON="${DREAMZERO_PYTHON:-${DREAMZERO_ROOT}/.venv-dreamzero/bin/python}"
  export DREAMZERO_HOME="${DREAMZERO_HOME:-${DATA_ROOT}/dreamzero_home}"
  export DREAMZERO_NPROC_PER_NODE="${DREAMZERO_NPROC_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
  [[ "${DREAMZERO_NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || DREAMZERO_NPROC_PER_NODE=4
  CACHE_ROOT="${CACHE_ROOT:-${DREAMZERO_HOME}/cache}"
fi

bhp_setup_home
bhp_setup_caches
bhp_activate_env "${CONDA_ENV}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
TRAINER="$(python -c 'import sys
from behavior_humanoid_policy.policy import training_config_type
print(training_config_type(sys.argv[1]).TRAINER)' "${POLICY_TYPE}")"
if [[ "${TRAINER}" == lerobot && ( -e "${OUTPUT_DIR}" || -L "${OUTPUT_DIR}" ) ]]; then
  bhp_die "refusing to clear existing output ${OUTPUT_DIR}. Choose a fresh directory."
fi
OUTPUT_ACCEPTED=1
bhp_status_target "${OUTPUT_DIR}"

DATASET_DIR="$(python -c 'import sys
from pathlib import Path
from behavior_humanoid_policy.data.schema import task_roots
from behavior_humanoid_policy.paths import dataset_dir
from behavior_humanoid_policy.policy import dataset_format

path, data, policy, task = sys.argv[1:]
root = Path(path) if path else dataset_dir(Path(data), dataset_format(policy), task)
try:
    if not task_roots(root):
        raise SystemExit(f"Dataset is not finalized: missing {root}/meta/info.json or task directories")
except ValueError as error:
    raise SystemExit(str(error))
print(root)' "${DATASET_DIR:-}" "${DATA_ROOT}" "${POLICY_TYPE}" "${SCENE:-Supermarket_wrist}/${TASK}")"
bhp_status_str_or_null dataset_dir "${DATASET_DIR:-}"

# The default gr00t backbone (nvidia/Cosmos-Reason2-2B) is a GATED repo, so the job needs a
# token: an exported HF_TOKEN, or the file `hf auth login` writes. Checked here, after
# bhp_setup_caches, because that is what decides HF_TOKEN_PATH -- the job's HOME, not the
# shared HF_HOME cache. Without either, training fails after downloading the 3B base model.
if [[ "${POLICY_TYPE}" == "gr00t" && "${HF_HUB_OFFLINE:-0}" != 1 ]]; then
  if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" && ! -r "${HF_TOKEN_PATH:-}" ]]; then
    echo "WARNING: no HuggingFace token: HF_TOKEN is unset and ${HF_TOKEN_PATH} is missing." >&2
    echo "         GR00T_BACKBONE_MODEL_NAME defaults to nvidia/Cosmos-Reason2-2B, which is" >&2
    echo "         gated; without access this fails after downloading the 3B base model." >&2
    echo "         Log in once on the cluster: HF_TOKEN_PATH=${HF_TOKEN_PATH} hf auth login" >&2
    echo "         or set GR00T_BACKBONE_MODEL_NAME to an ungated Qwen3-VL." >&2
  fi
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if [[ -d "${OUTPUT_DIR}" ]]; then
  echo "${POLICY_TYPE} output exists; preserving checkpoints: ${OUTPUT_DIR}"
fi

CMD=(python -m behavior_humanoid_policy.train
     --dataset "${DATASET_DIR}" --policy "${POLICY_TYPE}" --output-dir "${OUTPUT_DIR}")
if [[ "${1:-}" == --bhp-train ]]; then
  shift
  CMD+=(${BHP_RUN_NAME:+"--job-name=${BHP_RUN_NAME}"} "$@")
else
  cd "${REPO_ROOT}/src"
  bhp_load_extra_argv
  CMD+=(--device cuda ${BHP_RUN_NAME:+--job-name "${BHP_RUN_NAME}"}
        --)
  if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # Legacy EXTRA_ARGS is a trusted, word-split string.
    # shellcheck disable=SC2206
    CMD+=(${EXTRA_ARGS})
  fi
  CMD+=(${BHP_EXTRA_ARGV_LIST[@]+"${BHP_EXTRA_ARGV_LIST[@]}"})
fi

echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<none, not under sbatch>}"
echo "BHP_JOB=${BHP_JOB:-<none>}"
echo "GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"
echo "TASK=${TASK:-<unset, DATASET_DIR given directly>}"
echo "DATASET_DIR=${DATASET_DIR}"
echo "POLICY_TYPE=${POLICY_TYPE}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "BHP_RUN_NAME=${BHP_RUN_NAME:-<unset, wandb names the run after the output dir>}"
echo "CONDA_ENV=${CONDA_ENV}"
echo "BHP_STATE_NOISE=${BHP_STATE_NOISE:-0.05} (normalized training-state std)"
# Psi-0 runs from its own checkout and interpreter, so the log has to say which.
if [[ "${POLICY_TYPE}" == "psi0" ]]; then
  echo "PSI0_ROOT=${PSI0_ROOT}"
  echo "PSI0_CHECKPOINT_ROOT=${PSI0_CHECKPOINT_ROOT}"
  echo "PSI0_NPROC_PER_NODE=${PSI0_NPROC_PER_NODE}"
fi
# GR00T's three environment-only knobs are not on the command line, so the log is the only
# record of what a run actually trained with. The backbone in particular is baked into the
# checkpoint's processor_config.json and must still resolve at inference.
if [[ "${POLICY_TYPE}" == "gr00t" ]]; then
  echo "GR00T_ROOT=${GR00T_ROOT}"
  echo "GR00T_BACKBONE_MODEL_NAME=${GR00T_BACKBONE_MODEL_NAME:-<unset, recipe default>}"
  echo "G1_SONIC_ACTION_HORIZON=${G1_SONIC_ACTION_HORIZON:-<unset, recipe default 40>}"
  echo "GR00T_STATE_NOISE=${GR00T_STATE_NOISE:-${BHP_STATE_NOISE:-0.05}}"
fi
if [[ "${POLICY_TYPE}" == "dreamzero" ]]; then
  echo "DREAMZERO_ROOT=${DREAMZERO_ROOT}"
  echo "DREAMZERO_PYTHON=${DREAMZERO_PYTHON}"
  echo "DREAMZERO_HOME=${DREAMZERO_HOME}"
  echo "DREAMZERO_NPROC_PER_NODE=${DREAMZERO_NPROC_PER_NODE}"
  echo "DREAMZERO_ACTION_STEPS=${DREAMZERO_ACTION_STEPS:-16}"
  echo "DREAMZERO_STATE_NOISE=${BHP_STATE_NOISE:-0.05}"
fi
echo "COMMAND=$(bhp_print_command "${CMD[@]}")"

# Tee into a run-local log so the sentinel check below reads a path we control
# rather than guessing the SBATCH --output filename. pipefail is on, so python's
# exit code still propagates through the pipe.
RUN_LOG="${OUTPUT_DIR%/*}/$(basename "${OUTPUT_DIR}").log"

if bhp_is_dry_run; then
  echo "BHP_DRY_RUN=1: validated everything above, nothing was run."
  exit 0
fi

if [[ -L "${RUN_LOG}" ]]; then
  OUTPUT_ACCEPTED=0
  bhp_die "refusing to write through log symlink: ${RUN_LOG}"
fi
"${CMD[@]}" 2>&1 | tee "${RUN_LOG}"

# LeRobot's pi0.5 loader swallows a failed weight download and trains a randomly
# initialized 3.6B model instead, exiting 0 -- so set -e never fires. The recipe's
# preflight cannot see this (it happens inside lerobot-train), hence a log check.
if [[ "${POLICY_TYPE}" == "pi05" ]]; then
  if grep -q "Returning model without loading pretrained weights" "${RUN_LOG}"; then
    echo "FATAL: pi0.5 trained from RANDOM weights -- the checkpoint download failed." >&2
    echo "       Discard ${OUTPUT_DIR} and re-run python -m behavior_humanoid_policy.policy.pi05.prepare_base." >&2
    exit 1
  fi
  if ! grep -q "All keys loaded successfully!" "${RUN_LOG}"; then
    echo "WARNING: did not see 'All keys loaded successfully!' in ${RUN_LOG}." >&2
    echo "         Expected when pretrained_path is a bare hub id; unexpected for a baked" >&2
    echo "         checkpoint. Check for 'size mismatch for' lines before trusting this run." >&2
  fi
fi

# Ψ₀ re-initializes the action head whenever its shape differs from the pretrained
# header's (ours is 50x80, the header is 30x36), loading only the transformer blocks.
# That line is EXPECTED; its ABSENCE would mean the dims silently matched and the recipe
# is not training what we think it is.
if [[ "${POLICY_TYPE}" == "psi0" ]]; then
  if ! grep -q "action header size mismatch" "${RUN_LOG}"; then
    echo "WARNING: did not see 'action header size mismatch' in ${RUN_LOG}." >&2
    echo "         Expected for action-dim 80 / chunk 50 against the pad36 header." >&2
    echo "         Check --model.action-dim and --model.action-chunk-size." >&2
  fi
fi

if [[ "${TRAINER}" == lerobot ]]; then
  FINAL_CHECKPOINT="$(bhp_resolve_final_checkpoint "${OUTPUT_DIR}")"
  FINAL_STEP="${FINAL_CHECKPOINT##*/}"
else
  # The first field contains only digits or is empty. Paths can contain spaces and colons.
  FINAL="$(python -c 'import sys
from pathlib import Path
from behavior_humanoid_policy.train import final_checkpoint
step, path = final_checkpoint(sys.argv[1], Path(sys.argv[2]))
print(f"{step}:{path}")' "${POLICY_TYPE}" "${OUTPUT_DIR}")" || bhp_die "${POLICY_TYPE} checkpoint discovery failed"
  FINAL_STEP="${FINAL%%:*}"
  FINAL_CHECKPOINT="${FINAL#*:}"
fi
if [[ -n "${FINAL_CHECKPOINT}" ]]; then
  bhp_status_str final_checkpoint "${FINAL_CHECKPOINT}"
  if [[ "${FINAL_STEP}" =~ ^[0-9]+$ ]]; then
    bhp_status_str final_step "${FINAL_STEP}"
  fi
  echo "FINAL_CHECKPOINT=${FINAL_CHECKPOINT}"
else
  echo "FINAL_CHECKPOINT=<none found under ${OUTPUT_DIR}/checkpoints>" >&2
fi

echo "Training finished: ${OUTPUT_DIR}"
