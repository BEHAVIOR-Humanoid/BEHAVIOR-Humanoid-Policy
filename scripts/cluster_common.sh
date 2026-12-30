# shellcheck shell=bash
# Shared boilerplate for every cluster-side script in this repo (the sbatch_*.sh set).
#
# Sourced, never executed:
#
#     BHP_REPO_ROOT="${BHP_REPO_ROOT:-${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}}"
#     source "${BHP_REPO_ROOT}/scripts/cluster_common.sh"
#     bhp_status_begin rollout          # installs the EXIT trap, first thing
#
# What lives here and why:
#
#   * conda resolution.
#     CONDA_SH -> $CONDA_BASE -> `conda info --base` -> the usual per-user prefixes.
#   * cache redirection.  Home directories are often small; the caches go under DATA_ROOT.
#   * DATA_ROOT.  The shared storage for datasets, model homes and caches. It has no
#     default. Export it before submitting a job.
#
# Every path here is env-overridable (CONDA_SH, CLUSTER_HOME, CACHE_ROOT, DATA_ROOT), so
# the scripts also run on a laptop with BHP_DRY_RUN=1. None falls back to a cluster's paths.

bhp_die() {
  echo "error: $*" >&2
  exit 2
}

# bhp_require VAR "how to set it"
bhp_require() {
  local name="$1"
  local hint="${2:-}"
  local value="${!name:-}"
  if [[ -z "${value}" ]]; then
    echo "error: ${name} is required but unset." >&2
    if [[ -n "${hint}" ]]; then
      echo "       ${hint}" >&2
    fi
    exit 2
  fi
}

# bhp_require_data_root -- DATA_ROOT must be set; no script guesses a cluster path for it.
bhp_require_data_root() {
  bhp_require DATA_ROOT "Set DATA_ROOT to the shared data root (datasets, model homes, caches)."
}

bhp_resolve_dir() {
  readlink -m -- "$1" 2>/dev/null || (CDPATH= cd -P -- "$1" && pwd -P)
}

# status.json
BHP_KIND=""
BHP_STATUS_TARGET=""
BHP_STATUS_STARTED_AT=""

bhp_now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

bhp_json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\t'/\\t}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\n'/\\n}"
  printf '%s' "${s}"
}

# bhp_status_str KEY VALUE     -- record a JSON string field
bhp_status_str() {
  [[ -n "$BHP_KIND" ]] || return 0
  bhp_status_raw "$1" "\"$(bhp_json_escape "$2")\""
}

# bhp_status_raw KEY LITERAL   -- record a pre-formed JSON literal (number, null, bool)
bhp_status_raw() {
  [[ "$1" =~ ^[a-z_][a-z_0-9]*$ ]] || bhp_die "invalid status field: $1"
  printf -v "bhp_field_$1" '%s' "$2"
  BHP_STATUS_KEYS+=("$1")
}

# bhp_status_str_or_null KEY VALUE -- string when non-empty, JSON null otherwise
bhp_status_str_or_null() {
  if [[ -n "${2:-}" ]]; then
    bhp_status_str "$1" "$2"
  else
    bhp_status_raw "$1" null
  fi
}

# BHP_STATUS_DIR overrides the default status.json directory for every job.
bhp_status_target() {
  BHP_STATUS_TARGET="${BHP_STATUS_DIR:-$1}"
  bhp_status_str_or_null out_dir "$1"
}

# Installs the EXIT trap. Call immediately after sourcing, before any validation: a job
# that dies on a missing env var should still leave a sentinel if a status dir is known.
bhp_status_begin() {
  BHP_STATUS_KEYS=()
  BHP_KIND="$1"
  BHP_STATUS_STARTED_AT="$(bhp_now)"
  BHP_STATUS_TARGET="${BHP_STATUS_DIR:-}"
  bhp_status_str kind "${BHP_KIND}"
  bhp_status_str_or_null slurm_job_id "${SLURM_JOB_ID:-}"
  bhp_status_str_or_null slurm_array_task_id "${SLURM_ARRAY_TASK_ID:-}"
  bhp_status_str_or_null bhp_job "${BHP_JOB:-}"
  bhp_status_str host "$(hostname -s 2>/dev/null || echo unknown)"
  bhp_status_str started_at "${BHP_STATUS_STARTED_AT}"
  bhp_status_raw dry_run "$(if [[ "${BHP_DRY_RUN:-0}" == "1" ]]; then echo true; else echo false; fi)"
  bhp_status_raw out_dir null
  trap 'bhp_write_status $?' EXIT
}

# The EXIT trap. Deliberately pure bash: it must work when the failure was "conda is
# missing", i.e. when there is no python to format JSON with.
bhp_write_status() {
  local code="${1:-0}"
  trap - EXIT
  set +e
  if [[ -z "${BHP_STATUS_TARGET}" ]]; then
    echo "warning: no status directory resolved; status.json not written" >&2
    exit "${code}"
  fi
  mkdir -p "${BHP_STATUS_TARGET}" 2>/dev/null
  if [[ ! -d "${BHP_STATUS_TARGET}" ]]; then
    echo "warning: cannot create ${BHP_STATUS_TARGET}; status.json not written" >&2
    exit "${code}"
  fi

  bhp_status_raw exit_code "${code}"
  bhp_status_str finished_at "$(bhp_now)"

  local ordered=(kind bhp_job slurm_job_id slurm_array_task_id host exit_code
                 dry_run started_at finished_at out_dir)
  local key field body='  "schema": 1'
  for key in "${ordered[@]}" $(printf '%s\n' "${BHP_STATUS_KEYS[@]}" | LC_ALL=C sort -u); do
    field="bhp_field_$key"
    if [[ -n "${!field+set}" ]]; then
      body+=$',\n  "'"$key"'": '"${!field}"
      unset "$field"
    fi
  done

  local final="${BHP_STATUS_TARGET}/status.json"
  local tmp="${BHP_STATUS_TARGET}/.status.json.$$"
  { printf '{\n%s\n}\n' "${body}" > "${tmp}"; } 2>/dev/null && mv -f "${tmp}" "${final}" 2>/dev/null
  if [[ ! -f "${final}" ]]; then
    rm -f "${tmp}" 2>/dev/null
    echo "warning: failed to write ${final}" >&2
  fi
  exit "${code}"
}

# Prints the conda.sh to source, or dies naming every place it looked.
bhp_resolve_conda_sh() {
  if [[ -n "${CONDA_SH:-}" ]]; then
    if [[ ! -f "${CONDA_SH}" ]]; then
      bhp_die "CONDA_SH=${CONDA_SH} does not exist. Point it at <conda prefix>/etc/profile.d/conda.sh"
    fi
    printf '%s' "${CONDA_SH}"
    return 0
  fi

  local base=""
  if [[ -n "${CONDA_BASE:-}" ]]; then
    base="${CONDA_BASE}"
  elif command -v conda >/dev/null 2>&1; then
    base="$(conda info --base 2>/dev/null)" || base=""
  fi

  local candidates=()
  if [[ -n "${base}" ]]; then
    candidates+=("${base}/etc/profile.d/conda.sh")
  fi
  local user="${USER:-$(id -un 2>/dev/null || echo unknown)}"
  candidates+=(
    "${HOME:-/nonexistent}/miniforge3/etc/profile.d/conda.sh"
    "${HOME:-/nonexistent}/miniconda3/etc/profile.d/conda.sh"
    "${HOME:-/nonexistent}/anaconda3/etc/profile.d/conda.sh"
  )

  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}" ]]; then
      printf '%s' "${candidate}"
      return 0
    fi
  done

  echo "error: could not locate conda.sh. Looked at:" >&2
  printf '         %s\n' "${candidates[@]}" >&2
  echo "       Set CONDA_SH=<conda prefix>/etc/profile.d/conda.sh (or CONDA_BASE=<prefix>)." >&2
  exit 2
}

# bhp_activate_env ENV_NAME
bhp_activate_env() {
  local env_name="$1"
  local conda_sh
  conda_sh="$(bhp_resolve_conda_sh)"
  bhp_status_str conda_sh "${conda_sh}"
  bhp_status_str conda_env "${env_name}"
  # shellcheck disable=SC1090
  source "${conda_sh}"
  if ! conda activate "${env_name}"; then
    echo "error: conda env '${env_name}' could not be activated (conda.sh=${conda_sh})." >&2
    echo "       Build it with scripts/setup_eval_env.sh (eval) or scripts/setup_env.sh (training)," >&2
    echo "       or set CONDA_ENV/EVAL_CONDA_ENV to the env you want." >&2
    exit 2
  fi
}

# Point HOME at CLUSTER_HOME when it is set and exists, so tools that write under HOME
# (credentials, ~/.cache, ~/.config) use the intended per-user home inside the job. Unset,
# HOME is left alone.
bhp_setup_home() {
  if [[ -n "${CLUSTER_HOME:-}" && -d "${CLUSTER_HOME}" ]]; then
    export HOME="${CLUSTER_HOME}"
  fi
}

# Identical redirection for every job, so they all share one warm cache.
bhp_cache_env() {
  local user="${USER:-$(id -un 2>/dev/null || echo unknown)}"
  # Bulk storage (DATA_ROOT), not a home or repo filesystem. These caches are large and
  # unbounded -- the HF dataset cache, torch hub weights, and wandb's artifact staging,
  # which can copy every upload into the home directory.
  [[ -n "${CACHE_ROOT:-}" ]] || bhp_require_data_root
  local cache_root="${CACHE_ROOT:-${DATA_ROOT}/cache/${user}}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${cache_root}}"
  export TORCH_HOME="${TORCH_HOME:-${cache_root}/torch}"
  export HF_HOME="${HF_HOME:-${cache_root}/huggingface}"
  export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${cache_root}/wandb}"
  # WANDB_DATA_DIR is where wandb STAGES artifacts: every checkpoint logged with
  # `wandb.Artifact.add_file` is copied here before upload, so with save_freq 10000 a
  # 1-3 GB copy lands here every checkpoint.
  export WANDB_DATA_DIR="${WANDB_DATA_DIR:-${cache_root}/wandb-data}"
  # Run directories (wandb/run-*/), separate from both caches above.
  export WANDB_DIR="${WANDB_DIR:-${cache_root}/wandb-run}"
  # The Hub token is a CREDENTIAL, not cache, so it must not follow HF_HOME. huggingface_hub
  # defaults to $HF_HOME/token, and HF_HOME points at bulk storage -- for gr00t, the shared
  # $DATA_ROOT/gr00t_home/cache. Left at that default, a job cannot see the token `hf auth
  # login` saved for its own user, and a teammate's token file in the shared cache fails
  # the job outright with PermissionError. Pin it beside HOME instead (the per-user home
  # bhp_setup_home has already chosen). Passing a token on the sbatch command line
  # would expose it in ps and the job record.
  # An exported HF_TOKEN still wins, and a missing file simply means anonymous access.
  export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
}

bhp_setup_caches() {
  bhp_cache_env
  mkdir -p \
    "${XDG_CACHE_HOME}" \
    "${TORCH_HOME}" \
    "${HF_HOME}" \
    "${WANDB_CACHE_DIR}" \
    "${WANDB_DATA_DIR}" \
    "${WANDB_DIR}"
  bhp_status_str hf_home "${HF_HOME}"
}

bhp_is_dry_run() { [[ "${BHP_DRY_RUN:-0}" == "1" ]]; }

# Print an argv the way a human would paste it back into a shell.
bhp_print_command() {
  local arg out=""
  for arg in "$@"; do
    if [[ "${arg}" =~ ^[A-Za-z0-9_./:=+-]+$ ]]; then
      out+="${arg} "
    else
      out+="'${arg//\'/\'\\\'\'}' "
    fi
  done
  echo "${out% }"
}

# BHP_EXTRA_ARGV is a JSON array of argv tokens.
# Unlike the bare EXTRA_ARGS string it is neither word-split nor glob-expanded here.
# Result lands in the caller's BHP_EXTRA_ARGV_LIST array.
BHP_EXTRA_ARGV_LIST=()
bhp_load_extra_argv() {
  BHP_EXTRA_ARGV_LIST=()
  local raw="${BHP_EXTRA_ARGV:-}"
  if [[ -z "${raw}" || "${raw}" == "[]" ]]; then
    return 0
  fi
  local python_bin=""
  if command -v python >/dev/null 2>&1; then
    python_bin=python
  elif command -v python3 >/dev/null 2>&1; then
    python_bin=python3
  else
    bhp_die "BHP_EXTRA_ARGV is set but no python is available to parse it"
  fi
  # Via a temp file, not a process substitution: command substitution drops NUL bytes and
  # `mapfile < <(...)` reports mapfile's status, not python's, so a parse error would pass
  # silently as an empty argv.
  local tmp
  tmp="$(mktemp "${TMPDIR:-/tmp}/bhp_argv.XXXXXX")" || bhp_die "cannot create a temp file for BHP_EXTRA_ARGV"
  if ! "${python_bin}" -c 'import json, os, sys
tokens = json.loads(os.environ["BHP_EXTRA_ARGV"])
if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
    raise SystemExit("BHP_EXTRA_ARGV must be a JSON array of strings")
for token in tokens:
    sys.stdout.write(token + "\0")' > "${tmp}"; then
    rm -f "${tmp}"
    bhp_die "BHP_EXTRA_ARGV is not a JSON array of strings: ${raw}"
  fi
  mapfile -t -d '' BHP_EXTRA_ARGV_LIST < "${tmp}"
  rm -f "${tmp}"
}

# Prefer checkpoints/last (LeRobot's own symlink), else the numerically largest step dir.
# Prints the empty string when there is no usable checkpoint.
bhp_resolve_final_checkpoint() {
  local ckpt_root="$1/checkpoints"
  local resolved="" name best="" entry
  if [[ -f "${ckpt_root}/last/pretrained_model/config.json" ]]; then
    resolved="$(readlink -f "${ckpt_root}/last" 2>/dev/null)" || resolved=""
  fi
  if [[ -z "${resolved}" && -d "${ckpt_root}" ]]; then
    for entry in "${ckpt_root}"/*; do
      if [[ ! -d "${entry}" ]]; then continue; fi
      name="$(basename "${entry}")"
      if [[ ! "${name}" =~ ^[0-9]{4,}$ ]]; then continue; fi
      if [[ -z "${best}" ]] || (( 10#${name} > 10#${best} )); then
        best="${name}"
      fi
    done
    if [[ -n "${best}" ]]; then
      resolved="${ckpt_root}/${best}"
    fi
  fi
  printf '%s' "${resolved}"
}
