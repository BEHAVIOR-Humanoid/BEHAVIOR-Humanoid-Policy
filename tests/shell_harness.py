"""Shared fixtures for tests that run the shell entry points without a cluster.

The shell scripts are exercised by actually running them with a stubbed ``python``/``conda``
on PATH: asserting on a script's text would pass just as happily against a script that no
longer works.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _write(path: Path, text: str, *, executable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)
    return path


class ClusterHarness:
    """A fake cluster: stub ``python``/``conda``, a fake sibling repo, a fake checkpoint.

    ``python -c ...`` is delegated to the real interpreter (the scripts use it to parse
    metrics.json and BHP_EXTRA_ARGV); ``python -m ...`` records its argv and exits 0,
    standing in for training and rollout.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin = root / "bin"
        self.args_file = root / "python_args.txt"
        self.metrics_dir = ""
        (root / "home").mkdir(exist_ok=True)
        _write(self.bin / "nvidia-smi", '#!/bin/bash\ntouch "$HOME/gpu-query"\n', executable=True)

        # A sandboxed copy of the repo, so a script that falls back to its default
        # OUTPUT_DIR writes into the temp dir instead of the working tree.
        self.repo = root / "repo"
        self.repo.mkdir()
        shutil.copytree(REPO_ROOT / "scripts", self.repo / "scripts",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(REPO_ROOT / 'src' / 'behavior_humanoid_policy',
                        self.repo / 'src' / 'behavior_humanoid_policy',
                        ignore=shutil.ignore_patterns('__pycache__'))

        _write(
            self.bin / "python",
            f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-c" && "${{2:-}}" == *mujoco* && "${{STUB_EGL_FAIL:-0}}" == "1" ]]; then
  echo "EGLError: EGL_BAD_PARAMETER" >&2
  exit 1
fi
if [[ "${{1:-}}" == "-c" || "${{1:-}}" == "-" ]]; then exec {sys.executable} "$@"; fi
if [[ -n "${{STUB_EVAL_ENV_FILE:-}}" ]]; then printf '%s\\n' "${{PYTHONPATH:-}}" >> "${{STUB_EVAL_ENV_FILE}}"; fi
printf '%s\\n' "$@" >> "${{STUB_ARGS_FILE:-/dev/null}}"
if [[ -n "${{STUB_METRICS_DIR:-}}" ]]; then
  mkdir -p "${{STUB_METRICS_DIR}}"
  # As the evaluator: config.bhddl_problem is its --bhddl-problem (0 without one).
  problem=0; previous=""
  for arg in "$@"; do [[ "${{previous}}" == "--bhddl-problem" ]] && problem="${{arg}}"; previous="${{arg}}"; done
  printf '%s' '{{"schema_version": 2, "aggregate": {{"episodes": 20, "success_rate": 0.4}}, "config": {{"bhddl_problem": '"${{problem}}"'}}}}' \\
    > "${{STUB_METRICS_DIR}}/metrics.json"
  if [[ "${{STUB_BROKEN_METRICS:-0}}" == "1" ]]; then echo '{{not json' > "${{STUB_METRICS_DIR}}/metrics.json"; fi
fi
exit "${{STUB_PYTHON_RC:-0}}"
""",
            executable=True,
        )
        # conda.sh defines `conda` as a shell function, exactly as the real one does.
        _write(
            root / "conda.sh",
            'conda() {\n'
            '  case "${1:-}" in\n'
            '    activate) export CONDA_PREFIX="' + str(root / "env") + '"; return 0 ;;\n'
            "    *) return 0 ;;\n"
            "  esac\n"
            "}\n",
        )

        # A Behavior-humanoid checkout, as far as slurm/sbatch_rollout.sh's preflight can tell.
        self.bh_repo = root / "Behavior-humanoid"
        _write(self.bh_repo / "behavior_humanoid" / "rollout" / "policy_eval_sync.py", "")
        _write(self.bh_repo / "assets" / "ckpts" / "sonic" / "model_decoder.onnx", "")
        (self.bh_repo / "bhddl" / "bhddl").mkdir(parents=True, exist_ok=True)

        # A LeRobot checkpoint directory (the nested pretrained_model layout).
        self.checkpoint = root / "run" / "checkpoints" / "100000"
        for name in (
            "config.json",
            "model.safetensors",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        ):
            _write(self.checkpoint / "pretrained_model" / name, "{}")

    def env(self, **extra: str) -> dict[str, str]:
        base = {
            "PATH": f"{self.bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(self.root / "home"),
            "USER": "testuser",
            "LANG": "C",
            # Keep caches and the fallback home inside the temporary directory.
            "CACHE_ROOT": str(self.root / "cache"),
            "CLUSTER_HOME": str(self.root / "no-such-home"),
            # Required by the cluster scripts, which have no default for it.
            "DATA_ROOT": str(self.root / "data"),
            "BHP_REPO_ROOT": str(self.repo),
            "CONDA_SH": str(self.root / "conda.sh"),
            "STUB_ARGS_FILE": str(self.args_file),
        }
        base.update(extra)
        return base

    def run(self, script: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(REPO_ROOT / script)],
            env=self.env(**env),
            capture_output=True,
            text=True,
            timeout=120,
        )

    def recorded_argv(self) -> list[str]:
        if not self.args_file.is_file():
            return []
        return self.args_file.read_text(encoding="utf-8").splitlines()


class HarnessTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name).resolve()
        self.harness = ClusterHarness(self.tmp)

    def status(self, directory: Path) -> dict:
        path = directory / "status.json"
        self.assertTrue(path.is_file(), f"no status.json under {directory}")
        return json.loads(path.read_text(encoding="utf-8"))

    def rollout_env(self, out_dir: Path, **extra: str) -> dict[str, str]:
        env = {
            "ISAAC_PYTHON": str(self.harness.bin / "python"),
            "BH_REPO_ROOT": str(self.harness.bh_repo),
            "CHECKPOINT": str(self.harness.checkpoint),
            "ACTIVITY": "pick_grocery_from_left_shelf_to_cart",
            "OUT_DIR": str(out_dir),
            "STUB_METRICS_DIR": str(out_dir),
        }
        env.update(extra)
        return env
