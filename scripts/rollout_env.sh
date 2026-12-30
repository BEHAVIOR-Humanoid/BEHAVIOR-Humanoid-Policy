#!/usr/bin/env bash
# Return the environment after any isolated-job setup, with one NUL before env -0.
set -euo pipefail
source "${BHP_REPO_ROOT}/scripts/cluster_common.sh"
bhp_setup_home
if [[ "$1" == preview ]]; then
  bhp_cache_env
else
  bhp_setup_caches
fi
if [[ -z "${EVAL_PYTHON:-}" ]]; then
  CONDA_SH="$(bhp_resolve_conda_sh)"
  export CONDA_SH
  bhp_activate_env "${EVAL_CONDA_ENV}"
fi
printf '\0'
exec env -0
