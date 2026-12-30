#!/usr/bin/env bash
# The submitter sets the partition and account. The defaults below apply to manual jobs.
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=bhp_prefetch
# Create logs/ before submission or pass writable --output and --error paths to sbatch.
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=32G

# Cache a single LeRobot dataset and use the printed SNAPSHOT_PATH as a local --dataset.
#
#   DATASET_REPO_ID=org/name sbatch slurm/sbatch_prefetch_dataset.sh
#
# Required env:  DATASET_REPO_ID   (alias: HF_REPO_ID)
#                DATASET_TASK=Scene/task for the public BEHAVIOR-Humanoid repo
# Optional env:  DATASET_REVISION (default: main, alias: HF_REVISION) CONDA_ENV(bh_policy) CONDA_SH
#                EXTRA_MODEL_REPOS HF_TOKEN OUT_DIR BHP_DRY_RUN BHP_STATUS_DIR BHP_JOB
#                CACHE_ROOT CLUSTER_HOME
#
# CPU only, no --gres: this is network and disk.
#
# Each Scene/task directory in BEHAVIOR-Humanoid is a separate LeRobot root.
#
# EXTRA_MODEL_REPOS (comma- or space-separated) additionally warms model repos --
# google/paligemma-3b-pt-224 for pi0.5, whose gated tokenizer is otherwise fetched at
# training time, after the 14 GB checkpoint has already loaded.
#
# Idempotent: a second run finds the dataset in the cache and is a cheap no-op.

set -euo pipefail

BHP_REPO_ROOT="${BHP_REPO_ROOT:-${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}}"
[[ "${BHP_REPO_ROOT##*/}" == slurm ]] && BHP_REPO_ROOT="${BHP_REPO_ROOT%/*}"
if [[ ! -f "${BHP_REPO_ROOT}/scripts/cluster_common.sh" ]]; then
  echo "error: ${BHP_REPO_ROOT}/scripts/cluster_common.sh not found." >&2
  echo "       Set BHP_REPO_ROOT to this repo's checkout." >&2
  exit 2
fi
# shellcheck source=scripts/cluster_common.sh
source "${BHP_REPO_ROOT}/scripts/cluster_common.sh"
bhp_status_begin prefetch

DATASET_REPO_ID="${DATASET_REPO_ID:-${HF_REPO_ID:-}}"
DATASET_REVISION="${DATASET_REVISION:-${HF_REVISION:-main}}"
DATASET_TASK="${DATASET_TASK:-}"
CONDA_ENV="${CONDA_ENV:-bh_policy}"

bhp_require DATASET_REPO_ID "DATASET_REPO_ID=org/name (the LeRobot dataset on the Hub)"
if [[ ! "${DATASET_REPO_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  bhp_die "DATASET_REPO_ID='${DATASET_REPO_ID}' is not a valid <owner>/<name> repo id"
fi

if [[ "${DATASET_REPO_ID,,}" == "stanford-behavior-humanoid/behavior-humanoid" ]]; then
  bhp_require DATASET_TASK "DATASET_TASK=Scene/task (for example, Warehouse/catch_falling_box_from_shelf)"
fi
if [[ -n "${DATASET_TASK}" && ! "${DATASET_TASK}" =~ ^[A-Za-z]+/[a-z0-9_]+$ ]]; then
  bhp_die "DATASET_TASK must be a Scene/task folder"
fi

SLUG="${DATASET_REPO_ID//\//__}"
if [[ -n "${DATASET_TASK}" ]]; then
  SLUG+="__${DATASET_TASK//\//__}"
fi
OUT_DIR="${OUT_DIR:-${BHP_REPO_ROOT}/logs/prefetch/${SLUG}}"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
bhp_status_target "${OUT_DIR}"
bhp_status_str dataset_repo_id "${DATASET_REPO_ID}"
bhp_status_str dataset_revision "${DATASET_REVISION}"
bhp_status_str_or_null dataset_task "${DATASET_TASK}"
bhp_status_raw snapshot_path null

bhp_setup_home
bhp_setup_caches
bhp_activate_env "${CONDA_ENV}"

export PYTHONUNBUFFERED=1
# This is the one job whose whole purpose is to hit the network; an inherited
# HF_HUB_OFFLINE=1 from --export=ALL would make it a silent no-op.
export HF_HUB_OFFLINE=0

RUN_LOG="${OUT_DIR}/prefetch.log"
{
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<none, not under sbatch>}"
  echo "BHP_JOB=${BHP_JOB:-<none>}"
  echo "CONDA_ENV=${CONDA_ENV}"
  echo "DATASET_REPO_ID=${DATASET_REPO_ID}"
  echo "DATASET_REVISION=${DATASET_REVISION}"
  echo "DATASET_TASK=${DATASET_TASK:-<repo root>}"
  echo "EXTRA_MODEL_REPOS=${EXTRA_MODEL_REPOS:-<none>}"
  echo "HF_HOME=${HF_HOME}"
  echo "OUT_DIR=${OUT_DIR}"
} | tee "${RUN_LOG}"

if bhp_is_dry_run; then
  echo "BHP_DRY_RUN=1: validated everything above, nothing was downloaded." | tee -a "${RUN_LOG}"
  exit 0
fi

export BHP_DATASET_REPO_ID="${DATASET_REPO_ID}"
export BHP_DATASET_REVISION="${DATASET_REVISION}"
export BHP_DATASET_TASK="${DATASET_TASK}"
export BHP_EXTRA_MODEL_REPOS="${EXTRA_MODEL_REPOS:-}"

python - <<'PYEOF' 2>&1 | tee -a "${RUN_LOG}"
import json
import os
from pathlib import Path
import re
import sys

from huggingface_hub import snapshot_download

repo_id = os.environ["BHP_DATASET_REPO_ID"]
revision = os.environ["BHP_DATASET_REVISION"]
task = os.environ["BHP_DATASET_TASK"]
if task:
    snapshot = Path(snapshot_download(repo_id, repo_type="dataset", revision=revision, allow_patterns=f"{task}/*"))
    root = snapshot / task
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError(f"Expected a LeRobot v3.0 task at {root}")
    resolved = snapshot.name
else:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, revision=revision)
    root, info, resolved = dataset.root, dataset.meta.info, dataset.revision

print(f"SNAPSHOT_PATH={root}")
print(f"RESOLVED_REVISION={resolved}")
print(f"TOTAL_EPISODES={info['total_episodes']}")
print(f"TOTAL_FRAMES={info['total_frames']}")
print(f"FPS={info['fps']}")
for key, feature in sorted(info["features"].items()):
    print(f"FEATURE={key} shape={tuple(feature.get('shape', ()))}")

extra = [r for r in re.split(r"[,\s]+", os.environ.get("BHP_EXTRA_MODEL_REPOS", "")) if r]
if extra:
    for model_repo in extra:
        try:
            path = snapshot_download(model_repo)
        except Exception as exc:  # noqa: BLE001 - the message is the whole point
            print(
                f"FATAL: could not prefetch model repo {model_repo}: "
                f"{type(exc).__name__}: {exc}\n"
                f"       google/paligemma-3b-pt-224 is GATED: request access at "
                f"https://huggingface.co/{model_repo} and export HF_TOKEN before "
                f"submitting.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        print(f"MODEL_SNAPSHOT_PATH={model_repo} {path}")
PYEOF

SNAPSHOT_PATH="$(sed -n 's/^SNAPSHOT_PATH=//p' "${RUN_LOG}" | tail -1)"
if [[ -n "${SNAPSHOT_PATH}" ]]; then
  bhp_status_str snapshot_path "${SNAPSHOT_PATH}"
fi
RESOLVED_REVISION="$(sed -n 's/^RESOLVED_REVISION=//p' "${RUN_LOG}" | tail -1)"
if [[ -n "${RESOLVED_REVISION}" ]]; then
  bhp_status_str resolved_revision "${RESOLVED_REVISION}"
fi

echo "Prefetch finished: ${DATASET_REPO_ID} -> ${SNAPSHOT_PATH:-<unknown path>}"
