#!/usr/bin/env bash
# The submitter sets the partition, account and GPU type. The lines below are
# generic defaults for a hand-run sbatch. Request a GPU with RT cores for Isaac.
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=bhp_rollout
# Create logs/ before submission or pass writable --output and --error paths to sbatch.
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=3-00:00:00
#SBATCH --mem=128G
# Pass --mail-type=END,FAIL --mail-user=... to sbatch.

# See docs/rollout.md for settings. Slurm spools this file outside the checkout.
set -euo pipefail
umask 0002
BHP_REPO_ROOT="${BHP_REPO_ROOT:-${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}}"
[[ "${BHP_REPO_ROOT##*/}" == slurm ]] && BHP_REPO_ROOT="${BHP_REPO_ROOT%/*}"
if [[ ! -f "${BHP_REPO_ROOT}/scripts/cluster_common.sh" ]]; then
  echo "error: ${BHP_REPO_ROOT}/scripts/cluster_common.sh not found." >&2
  echo "       Set BHP_REPO_ROOT to this repo's checkout (sbatch runs from a spool dir," >&2
  echo "       so the script cannot find itself)." >&2
  exit 2
fi
export BHP_REPO_ROOT
if ! command -v python3 >/dev/null; then
  echo "error: sbatch_rollout.sh requires python3 on PATH" >&2
  # Python cannot start the job. Only its independent status sink may be written.
  [[ -n "${BHP_STATUS_DIR:-}" ]] || exit 2
  while (( $# )); do
    case "$1" in
      --dry-run|--help|-h) exit 2 ;;
      --no-dry-run) BHP_DRY_RUN=0 ;;
      --) break ;;
      --out) OUT_DIR="${2:-}" ;;
      --out=*) OUT_DIR="${1#*=}" ;;
    esac
    shift
  done
  PATH=/usr/bin:/bin
  # shellcheck source=scripts/cluster_common.sh
  source "$BHP_REPO_ROOT/scripts/cluster_common.sh"
  target="${BHP_STATUS_DIR}/status.json"
  [[ "$target" == /* ]] || target="$PWD/$target"
  while [[ -n "$target" ]]; do
    [[ ! -L "$target" && ( "$target" != */.. || -d "$target" ) ]] || exit 2
    target="${target%/*}"
  done
  BHP_STATUS_DIR="$(bhp_resolve_dir "$BHP_STATUS_DIR")" || exit 2
  if [[ -n "${OUT_DIR:-}" ]]; then
    out="$(bhp_resolve_dir "$OUT_DIR")" || exit 2
    [[ "${BHP_STATUS_DIR%/}/status.json/" != "${out%/}/"* ]] || exit 2
  fi
  tmp="$BHP_STATUS_DIR/.status.json.$$"
  [[ ! -d "$BHP_STATUS_DIR/status.json" && ! -e "$tmp" && ! -L "$tmp" ]] || exit 2
  bhp_status_begin rollout
  exit 2
fi
# Keep the launcher's source path out of the renderer environment.
exec python3 -c '
import sys
sys.path.insert(0, sys.argv.pop(1))
from behavior_humanoid_policy.infer import main
raise SystemExit(main(slurm=True))
' "${BHP_REPO_ROOT}/src" "$@"
