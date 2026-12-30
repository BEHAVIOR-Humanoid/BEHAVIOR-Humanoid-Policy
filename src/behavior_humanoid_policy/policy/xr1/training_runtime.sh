#!/usr/bin/env bash
# Sourced before any training Python starts. Never derive socket paths from OUTPUT_DIR.
: "${OUTPUT_DIR:?XR1 runtime requires OUTPUT_DIR}"
export TMPDIR
TMPDIR="$(mktemp -d /dev/shm/bhp-xr1-${UID}.XXXXXX)" || return 1
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
# Compiled extensions can be large; keep them off the RAM-backed socket directory
# and out of shared caches. Each launch gets its own cache, including requeues.
# YAPF/mmengine write permission-sensitive grammar caches under XDG_CACHE_HOME.
# A shared XR1_HOME cache can contain files owned by the other cluster account.
export XDG_CACHE_HOME="${OUTPUT_DIR}/runtime/${TMPDIR##*/}/cache"
export TORCH_EXTENSIONS_DIR="${OUTPUT_DIR}/runtime/${TMPDIR##*/}/extensions"
export TRITON_CACHE_DIR="${OUTPUT_DIR}/runtime/${TMPDIR##*/}/triton"
export TORCHINDUCTOR_CACHE_DIR="${OUTPUT_DIR}/runtime/${TMPDIR##*/}/inductor"
(umask 077; mkdir -p "${XDG_CACHE_HOME}" "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}") || return 1
echo "XR1 private TMPDIR=${TMPDIR}; compiler cache=${TORCH_EXTENSIONS_DIR}; XDG cache=${XDG_CACHE_HOME}"
