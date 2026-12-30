#!/usr/bin/env bash
# Optional standalone renderer.
# Set ISAAC_CONDA_ENV=bh_render to use this installation.
#
# Env:
#   ENV_NAME(bh_render)  CONDA_SH  ISAACLAB_DIR  ISAAC_HOME  PIP_CACHE_DIR
set -euo pipefail

if (( $# )); then
  echo "This installer takes no arguments. Run it without flags only to build a separate renderer." >&2
  exit 2
fi
ENV_NAME="${ENV_NAME:-bh_render}"
case "$ENV_NAME" in
  base|root|bh|"${BH_CONDA_ENV:-bh}"|bh_policy|gr00t|"${GR00T_CONDA_ENV:-gr00t}")
    echo "Use the existing bh renderer or choose a separate ENV_NAME such as bh_render." >&2
    exit 2 ;;
esac
ISAACSIM_VER="${ISAACSIM_VER:-5.1.0.0}"
ISAACLAB_TAG="${ISAACLAB_TAG:-v2.3.2}"   # the tag isaaclab 0.54.2 ships from
CONDA_SH="${CONDA_SH:-${HOME}/miniforge3/etc/profile.d/conda.sh}"
ISAACLAB_DIR="${ISAACLAB_DIR:-${HOME}/repos/IsaacLab}"

[[ -f "${CONDA_SH}" ]] || { echo "error: no conda.sh at ${CONDA_SH}; set CONDA_SH" >&2; exit 2; }
# shellcheck disable=SC1090
source "${CONDA_SH}"

echo "=== [1/5] create ${ENV_NAME} (python 3.11) ==="
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "env ${ENV_NAME} already exists, reusing"
else
  # `pip` explicitly: miniforge does not seed it into a bare python env, and the failure
  # otherwise lands two steps later as "No module named pip".
  conda create -y -n "${ENV_NAME}" python=3.11 pip
fi
conda activate "${ENV_NAME}"
# Guard: a failed `conda activate` is silent, and everything below would then install into
# whatever interpreter happens to be first on PATH.
case "$(which python)" in
  *"/envs/${ENV_NAME}/bin/python") ;;
  *) echo "FATAL: conda activate did not take; refusing to install into $(which python)" >&2; exit 1 ;;
esac
echo "interpreter: $(which python) ($(python -V 2>&1))"

echo "=== [2/5] build tooling ==="
# setuptools<81 is load-bearing. isaacsim pulls `flatdict`, whose sdist has no
# pyproject.toml and whose legacy setup.py does `import pkg_resources` -- removed in
# setuptools 81. A bare env has no setuptools at all and `--upgrade setuptools` fetches
# 81+, so both obvious spellings fail identically, ~18 GB into the download.
python -m pip install --upgrade pip
python -m pip install "setuptools<81" wheel

echo "=== [3/5] isaacsim ${ISAACSIM_VER} (~23 GB, slow) ==="
python -m pip install "isaacsim[all,extscache]==${ISAACSIM_VER}" --extra-index-url https://pypi.nvidia.com

echo "=== [4/5] IsaacLab ${ISAACLAB_TAG} ==="
mkdir -p "$(dirname "${ISAACLAB_DIR}")"
if [[ ! -d "${ISAACLAB_DIR}/.git" ]]; then
  git clone --depth 1 --branch "${ISAACLAB_TAG}" https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
fi
git -C "${ISAACLAB_DIR}" log -1 --format="IsaacLab at %H %d"
# --no-build-isolation so flatdict builds against the setuptools pinned above rather than
# a fresh 81+ that pip would install into an isolated build env.
python -m pip install --no-build-isolation "flatdict==4.0.1"
python -m pip install -e "${ISAACLAB_DIR}/source/isaaclab"
python -m pip install -e "${ISAACLAB_DIR}/source/isaaclab_assets"

echo "=== [5/5] dora + pyarrow + orjson ==="
# Not because we run dora. behavior_humanoid/nodes/isaac_renderer.py does
# `import pyarrow as pa` / `from dora import Node` at MODULE level for its dora main(), so
# importing the IsaacRenderer class at all needs both installed.
python -m pip install "dora-rs==0.5.0" "pyarrow==24.0.0" orjson

echo "=== versions ==="
python -m pip list 2>/dev/null | grep -iE "^(isaacsim|isaaclab|numpy|torch|dora-rs|pyarrow) " || true

echo "=== import check ==="
python -c "
import pyarrow, numpy, orjson
print('pyarrow', pyarrow.__version__, '| numpy', numpy.__version__)
import importlib.metadata as m
print('isaacsim', m.version('isaacsim'), '| isaaclab', m.version('isaaclab'))
"
cat <<'NOTE'

Done. Two things the rollout needs beyond this env:

  * The simulator's USD assets. Isaac draws vendor USD exports, not the MJCF meshes
    MuJoCo uses, so a checkout that only ever ran MuJoCo is missing assets/g1/*.usd and
    the prebuilt object USDs. Sync them from a teleop-capable checkout:
        rsync -a --ignore-existing <src>/assets/ <dst>/assets/
    --ignore-existing so nothing MuJoCo already reads is overwritten.

  * A writable HOME. Kit writes tens of GB to ~/.nvidia-omniverse and ~/.local/share/ov;
    slurm/sbatch_rollout.sh repoints HOME to the cache root's parent
    (ISAAC_HOME overrides it), since a small or quota-limited home cannot hold them.
NOTE
