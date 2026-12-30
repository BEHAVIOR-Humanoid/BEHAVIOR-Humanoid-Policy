bhp_check_psi_env() {
  PSI0_ROOT="${PSI0_ROOT:-${REPO_ROOT%/*}/Psi0}"
  DREAMZERO_ROOT="${DREAMZERO_ROOT:-${REPO_ROOT%/*}/Psi0-DreamZero}"
  PSI0_HOME="${PSI0_HOME:-${DATA_ROOT:+$DATA_ROOT/psi0_home}}"
  DREAMZERO_HOME="${DREAMZERO_HOME:-${DATA_ROOT:+$DATA_ROOT/dreamzero_home}}"
  PSI0_HOME="${PSI0_HOME:-$REPO_ROOT/checkpoints/psi0}"
  DREAMZERO_HOME="${DREAMZERO_HOME:-$REPO_ROOT/checkpoints/dreamzero}"

  local venv other_venv base
  if [[ "$1" == psi0 ]]; then
    venv="$PSI0_ROOT/.venv" other_venv="$DREAMZERO_ROOT/.venv-dreamzero" base="${UV_PYTHON:-}"
    if [[ -e "$PSI0_ROOT/.bhp-dreamzero-pin" || -d "$PSI0_ROOT/.venv-dreamzero" ]]; then
      echo "Use separate Psi0 and DreamZero checkouts" >&2
      return 2
    fi
  else
    venv="$DREAMZERO_ROOT/.venv-dreamzero" other_venv="$PSI0_ROOT/.venv" base="${DREAMZERO_BASE_PYTHON:-}"
    if [[ -d "$DREAMZERO_ROOT/.venv" ]]; then
      echo "Use separate Psi0 and DreamZero checkouts" >&2
      return 2
    fi
  fi
  if [[ ( -e "$venv" || -L "$venv" ) && ( ! -f "$venv/bin/python" || ! -x "$venv/bin/python" ) ]]; then
    echo "Broken $venv/bin/python. Restore its base Python or choose a new checkout." >&2
    return 2
  fi
  if [[ "${2:-}" == preflight ]] && ! command -v python3 >/dev/null; then
    return 0
  fi
  python3 -B - "$PSI0_ROOT" "$DREAMZERO_ROOT" "$PSI0_HOME" "$DREAMZERO_HOME" "$venv" "$other_venv" "$base" <<'PY'
import os
import sys

psi, dz, home, dz_home, venv, other, base = sys.argv[1:]
real = os.path.realpath
def reject(message):
    print(message, file=sys.stderr)
    sys.exit(2)

if real(psi) == real(dz) or real(venv) == real(other):
    reject("PSI0_ROOT and DREAMZERO_ROOT must use separate checkouts and virtual environments")
if real(home) == real(dz_home):
    reject("PSI0_HOME and DREAMZERO_HOME must be separate")
for path in (base, venv + "/bin/python"):
    if not path:
        continue
    for resolved in (os.path.abspath(path), real(path)):
        if resolved.startswith(real(other) + "/"):
            reject("Do not use the virtual environment of the other policy: " + path)
PY
}

bhp_python311() {
  local python="$1/bin/python"
  if [[ ! -x "$python" ]]; then
    python="$2"
    if [[ -z "$python" ]]; then
      uv python install --no-bin 3.11 >&2 || return
      python="$(uv python find --managed-python --system --no-project 3.11)" || return
    fi
  fi
  if ! "$python" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 11))'; then
    echo "Expected Python 3.11 at $python" >&2
    return 2
  fi
  printf '%s\n' "$python"
}
