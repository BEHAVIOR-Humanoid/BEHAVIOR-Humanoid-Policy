#!/usr/bin/env bash
# Run diagnostics/evaluation with private scratch and caches inside a Slurm job.
set -euo pipefail
: "${SLURM_JOB_ID:?Requires a Slurm allocation}"
: "${BHP_RUN_ROOT:?Set a unique output directory}"
export BHP_ISOLATED_RUNTIME=1
output_umask="$(umask)"
umask 077
ulimit -c 0
mkdir -p "${BHP_RUN_ROOT}"
export TMPDIR
TMPDIR="$(mktemp -d /dev/shm/bhp-${UID}-${SLURM_JOB_ID}.XXXXXX)"
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
export XDG_CACHE_HOME="${BHP_RUN_ROOT}/cache"
export TORCHINDUCTOR_CACHE_DIR="${XDG_CACHE_HOME}/inductor"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/extensions"
export ISAAC_HOME="${BHP_RUN_ROOT}/isaac-home"
export BHP_ISAAC_PORTABLE_ROOT="${ISAAC_HOME}"
export BHP_ISAAC_USER_CONFIG="${ISAAC_HOME}/user.config.json"
export DREAMZERO_SOCKET="${TMPDIR}/dz.sock"
export DREAMZERO_DIST_FILE="${TMPDIR}/dz-dist"
export BH_ISAAC_GPU="${BH_ISAAC_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}"
mkdir -p "${XDG_CACHE_HOME}" "${ISAAC_HOME}"
echo "Private scratch: ${TMPDIR}; renderer CUDA device: ${BH_ISAAC_GPU}"
df -h "${TMPDIR}" "${BHP_RUN_ROOT}"

umask "${output_umask}"
exec "$@"
