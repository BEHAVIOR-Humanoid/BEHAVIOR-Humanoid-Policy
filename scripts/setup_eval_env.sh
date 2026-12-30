#!/usr/bin/env bash
# Add rollout dependencies to the training environment.
#
#     scripts/setup_eval_env.sh --bh-repo "$BH_REPO_ROOT"
#
# Run scripts/setup_env.sh first. Keep the full bh environment for Isaac.
# GR00T and Psi0 already use their own training environments for evaluation.
#
#   --name NAME        target environment (default $EVAL_CONDA_ENV or bh_policy)
#   --bh-repo DIR      Behavior-Humanoid checkout (default $BH_REPO_ROOT or a sibling)
#   --python VERSION   Python for a separate environment (default 3.12)
#   --lerobot VERSION  LeRobot for a separate environment (default 0.5.1)
#   --force            delete and recreate a separate environment, e.g. --name bh_eval
#   --check-only       check the installed dependencies without installing anything
#   --dry-run          preview the commands without making changes

set -euo pipefail
unset VIRTUAL_ENV PYTHONHOME

TRAIN_ENV="${ENV_NAME:-bh_policy}"
ENV_NAME="${EVAL_CONDA_ENV:-bh_policy}"
BH_REPO="${BH_REPO_ROOT:-}"
PYTHON_VERSION="3.12"
LEROBOT_VERSION="0.5.1"
FORCE=0
DRY_RUN=0
CHECK_ONLY=0
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)      ENV_NAME="${2:?--name needs a value}"; shift 2 ;;
    --bh-repo)   BH_REPO="${2:?--bh-repo needs a value}"; shift 2 ;;
    --python)    PYTHON_VERSION="${2:?--python needs a value}"; shift 2 ;;
    --lerobot)   LEROBOT_VERSION="${2:?--lerobot needs a value}"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    # Read the full header so new flags appear in --help.
    -h|--help)   awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *)           echo "unknown flag: $1 (try --help)" >&2; exit 2 ;;
  esac
done

die() { echo "error: $*" >&2; exit 2; }
run() { if ((DRY_RUN)); then printf '  + %s\n' "$*"; else "$@"; fi; }

case "${ENV_NAME}" in
  base|root|bh|bh_render|"${ISAAC_CONDA_ENV:-bh}"|"${BH_CONDA_ENV:-bh}"|gr00t|"${GR00T_CONDA_ENV:-gr00t}")
    die "Use bh_policy or a dedicated evaluator environment instead of ${ENV_NAME}." ;;
esac
SHARED=0
if [[ "${ENV_NAME}" == bh_policy || "${ENV_NAME}" == "${TRAIN_ENV}" ]]; then
  SHARED=1
  (( ! FORCE )) || die "--force cannot remove the training environment ${ENV_NAME}. Choose --name bh_eval for a separate environment."
fi
(( ! FORCE || ! CHECK_ONLY )) || die "--check-only and --force cannot be combined"

if [[ -z "${BH_REPO}" ]]; then
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  # Probe both checkout spellings on case-sensitive filesystems.
  for parent in "$(dirname "${REPO_ROOT}")" "${HOME}" "${HOME}/repos"; do
    for name in Behavior-Humanoid Behavior-humanoid; do
      if [[ -d "${parent}/${name}" ]]; then BH_REPO="${parent}/${name}"; break 2; fi
    done
  done
fi
if (( DRY_RUN )); then
  echo "Target environment: ${ENV_NAME}"
  if (( ! SHARED && ! CHECK_ONLY )); then
    (( ! FORCE )) || run conda env remove -y -n "${ENV_NAME}"
    echo "If missing, create a separate environment:"
    run conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
  fi
else
  [[ -n "${BH_REPO}" ]] || die "Pass --bh-repo DIR or set BH_REPO_ROOT to the Behavior-Humanoid checkout."
  BH_REPO="$(cd "${BH_REPO}" && pwd)"
  [[ -f "${BH_REPO}/behavior_humanoid/rollout/policy_eval_sync.py" ]] ||
    die "No behavior_humanoid/rollout/policy_eval_sync.py under ${BH_REPO}."
  [[ -d "${BH_REPO}/bhddl/bhddl" ]] || die "Run git -C '${BH_REPO}' submodule update --init -- bhddl"
  [[ -f "${BH_REPO}/constraints.txt" ]] || die "Missing ${BH_REPO}/constraints.txt"
  source "$(dirname "${BASH_SOURCE[0]}")/cluster_common.sh"
  CONDA_SH="$(bhp_resolve_conda_sh)"
  source "${CONDA_SH}"
  if conda env list | awk '{print $1}' | grep -Fx -- "${ENV_NAME}" >/dev/null; then
    if (( FORCE )); then
      conda env remove -y -n "${ENV_NAME}"
      conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
    fi
  elif (( SHARED )); then
    die "Training environment ${ENV_NAME} is missing. Run scripts/setup_env.sh first."
  elif (( CHECK_ONLY )); then
    die "--check-only requires an existing ${ENV_NAME} environment"
  else
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
  fi
fi

run conda activate "${ENV_NAME}"
if (( ! DRY_RUN )); then
  [[ "${CONDA_PREFIX:-}" == */"${ENV_NAME}" && "$(command -v python)" == "$CONDA_PREFIX/bin/python" ]] ||
    die "conda activate ${ENV_NAME} did not select its Python. Check PATH."
fi

pin_from_constraints() {
  local line=""
  if [[ -f "${BH_REPO}/constraints.txt" ]]; then
    line="$(grep -im1 "^$1==" "${BH_REPO}/constraints.txt" || true)"
  fi
  echo "${line:-$2}"
}

MUJOCO="$(pin_from_constraints mujoco mujoco==3.11.0)"
ORT="$(pin_from_constraints onnxruntime-gpu 'onnxruntime-gpu<1.27')"
if (( ! CHECK_ONLY )); then
  PIP=(python -m pip install)
  if (( SHARED )); then
    echo "Keep the installed training package versions in ${ENV_NAME}"
    if (( ! DRY_RUN )); then
      TRAIN_PINS="$(mktemp "${TMPDIR:-/tmp}/bhp_constraints.XXXXXX")"
      PIP+=(-c "$TRAIN_PINS")
      trap 'rm -f -- "$TRAIN_PINS"' EXIT
      python - > "$TRAIN_PINS" <<'PYEOF'
from importlib.metadata import PackageNotFoundError, version

for name in ("lerobot", "torch", "torchvision", "torchcodec", "numpy", "transformers"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        if name in ("lerobot", "torch", "numpy"):
            raise SystemExit(f"Missing {name}. Run scripts/setup_env.sh first.")
PYEOF
    fi
  else
    run python -m pip install --extra-index-url "${TORCH_INDEX_URL}" torch torchvision "lerobot==${LEROBOT_VERSION}"
  fi
  run "${PIP[@]}" "$MUJOCO" "$ORT" \
      networkx future opencv-python scipy imageio imageio-ffmpeg av pyarrow msgpack pyzmq
fi

echo "Check rollout dependencies in ${ENV_NAME}"
if (( DRY_RUN )); then exit 0; fi
PYTHONPATH="${BH_REPO}/bhddl:${BH_REPO}${PYTHONPATH:+:$PYTHONPATH}" BH_ROOT="${BH_REPO}" \
  python - "$MUJOCO" "$ORT" "lerobot==${LEROBOT_VERSION}" "numpy>=2,<2.3" <<'PYEOF'
import importlib
from importlib import metadata, util
import sys

print(f"  python            {sys.version.split()[0]}")

report, missing = {}, []
for name in ("numpy", "torch", "mujoco", "onnxruntime", "lerobot", "bhddl",
             "behavior_humanoid.rollout.policy_eval_sync", "huggingface_hub", "transformers", "cv2", "av",
             "imageio", "PIL", "msgpack", "zmq"):
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - reporting the failure IS the job
        missing.append((name, f"{type(exc).__name__}: {exc}"))
        continue
    report[name] = getattr(module, "__version__", "<no __version__>")
for name, version in report.items():
    print(f"  {name:<17} {version}")
for name, error in missing:
    print(f"  {name:<17} MISSING  ({error})")

required = ("numpy", "torch", "mujoco", "lerobot", "onnxruntime", "bhddl",
            "behavior_humanoid.rollout.policy_eval_sync", "msgpack", "zmq")
absent = [name for name, _ in missing if name in required]
if absent:
    print(f"\n  FAIL: these are required and did not import: {', '.join(absent)}")
    raise SystemExit(1)

import onnxruntime as ort
import torch
from packaging.requirements import Requirement

problems = []
for spec in sys.argv[1:]:
    request = Requirement(spec)
    try:
        installed = metadata.version(request.name)
    except metadata.PackageNotFoundError:
        problems.append(f"Missing {request.name}")
    else:
        if installed not in request.specifier:
            problems.append(f"Expected {request}, found {installed}")

if util.find_spec("torchcodec"):
    try:
        from torchcodec.decoders import VideoDecoder
    except Exception as exc:
        problems.append(f"torchcodec cannot load against torch {torch.__version__}: {exc}")

providers = ort.get_available_providers()
if "CUDAExecutionProvider" not in providers:
    problems.append(
        f"onnxruntime has no CUDA execution provider (got {providers}); SONIC would run on "
        f"CPU at a few Hz. Install onnxruntime-gpu<1.27 -- from 1.27 PyPI ships CUDA 13 "
        f"builds that cannot initialise on a 12.x driver."
    )

print(f"\n  onnxruntime providers  {providers}")
print(f"  torch cuda build       {torch.version.cuda}")
print(f"  torch.cuda.is_available()  {torch.cuda.is_available()}  "
      f"(False is expected on a login node)")
if "cv2" in report:
    cv2 = importlib.import_module("cv2")
    kind = "GUI" if hasattr(cv2, "imshow") else "headless"
    print(f"  cv2                    {kind} build "
          f"(headless is fine for rollouts; only the teleop viewers need the GUI one)")

if problems:
    print("\n  FAIL:")
    for problem in problems:
        print(f"    - {problem}")
    raise SystemExit(1)
print("\n  ok: numpy 2.x · mujoco · lerobot · onnxruntime CUDA EP")
PYEOF

echo "[setup_eval_env] done: $ENV_NAME"
if (( ! SHARED )); then
  echo "Set EVAL_CONDA_ENV=$ENV_NAME for rollouts that use this separate evaluator."
fi
echo "Run bhp-infer --dry-run with your rollout options."
