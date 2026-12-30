"""Job-private Isaac paths need no GPU or installed simulator to validate."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "isaac_render_server", Path(__file__).resolve().parents[1] / "scripts/isaac_render_server.py"
)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

parallel_spec = importlib.util.spec_from_file_location(
    "parallel_rollout", Path(__file__).resolve().parents[1] / "scripts/parallel_rollout.py"
)
parallel = importlib.util.module_from_spec(parallel_spec)
parallel_spec.loader.exec_module(parallel)


class WorkerIsolationTest(unittest.TestCase):
    def test_worker_processes_use_distinct_writable_runtime_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / 'scratch'
            runtime = root / 'runtime'
            scratch.mkdir()
            runtime.mkdir()
            with patch.dict(os.environ, BHP_ISOLATED_RUNTIME='1',
                            TMPDIR=str(scratch), BHP_RUN_ROOT=str(runtime),
                            HF_TOKEN_PATH='/private/token'):
                envs = [parallel.worker_environment(i) for i in (0, 10)]
            for env in envs:
                result = subprocess.run([sys.executable, '-c',
                    'import os,pathlib,tempfile,json; '
                    'p=pathlib.Path(tempfile.gettempdir())/"isaaclab"/"logs"; '
                    'p.mkdir(parents=True); (p/"same-name.log").write_text("ok"); '
                    'pathlib.Path(os.environ["BHP_ISAAC_USER_CONFIG"]).write_text("{}"); '
                    'print(json.dumps(str(p)))'], env=env, capture_output=True,
                    text=True, check=True)
                self.assertEqual(Path(json.loads(result.stdout)),
                                 Path(env['TMPDIR']) / 'isaaclab/logs')
                self.assertEqual(env['HF_TOKEN_PATH'], '/private/token')
                self.assertEqual(Path(env['ISAAC_HOME']).stat().st_mode & 0o777, 0o700)
            for key in ('TMPDIR', 'XDG_CACHE_HOME', 'BHP_ISAAC_USER_CONFIG',
                        'BHP_ISAAC_PORTABLE_ROOT'):
                self.assertNotEqual(envs[0][key], envs[1][key])


class IsolatedKitArgsTest(unittest.TestCase):
    def test_unconfigured_jobs_unchanged(self):
        self.assertEqual(server._isolated_kit_args({"ISAAC_HOME": "/legacy/home"}), [])

    def test_private_paths(self):
        self.assertEqual(server._isolated_kit_args({
            "BHP_ISAAC_USER_CONFIG": "/job/user.config.json",
            "BHP_ISAAC_PORTABLE_ROOT": "/job/isaac",
        }), ["--/app/userConfigPath=/job/user.config.json", "--portable-root", "/job/isaac"])

    def test_older_isolated_wrapper_gets_private_portable_root(self):
        self.assertEqual(server._isolated_kit_args({
            "BHP_ISOLATED_RUNTIME": "1", "ISAAC_HOME": "/job/isaac",
        }), ["--portable-root", "/job/isaac"])


class IsolatedJobTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = Path(__file__).resolve().parents[1]
        self.runtime = self.root / "runtime"
        mktemp = self.root / "mktemp"
        mktemp.write_text('#!/bin/bash\nexec /usr/bin/mktemp -d "$HOME/scratch.XXXXXX"\n')
        mktemp.chmod(0o700)

    def run_job(self, *command):
        env = dict(SLURM_JOB_ID="unit-test", CUDA_VISIBLE_DEVICES="3,5",
                   BHP_REPO_ROOT=str(self.repo), BHP_RUN_ROOT=str(self.runtime),
                   HOME=str(self.root), CACHE_ROOT=str(self.root / "shared"),
                   EVAL_PYTHON=sys.executable, PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        wrapper = self.repo / "scripts/rollout_isolated_job.sh"
        return subprocess.run(["bash", wrapper, *command], env=env, umask=0o027,
                              capture_output=True, timeout=10)

    def test_rollout_env_uses_private_runtime_and_scratch(self):
        result = self.run_job("bash", self.repo / "scripts/rollout_env.sh", "run")
        self.assertEqual(result.returncode, 0, result.stderr)
        _, exported = result.stdout.split(b"\0", 1)
        env = dict(os.fsdecode(item).split("=", 1) for item in exported.split(b"\0") if item)
        self.assertEqual(env["BHP_ISOLATED_RUNTIME"], "1")
        self.assertEqual(env["BH_ISAAC_GPU"], "3")
        self.assertEqual(env["XDG_CACHE_HOME"], str(self.runtime / "cache"))
        self.assertEqual(env["ISAAC_HOME"], str(self.runtime / "isaac-home"))
        scratch = Path(env["TMPDIR"])
        self.assertEqual(scratch.parent, self.root)
        for path in (scratch, self.runtime, self.runtime / "cache", self.runtime / "isaac-home"):
            self.assertEqual(path.stat().st_mode & 0o777, 0o700, path)
        self.assertTrue((self.root / "shared/huggingface").is_dir())

    def test_command_keeps_arguments_output_permissions_and_exit_status(self):
        output = self.root / "trial video.mp4"
        result = self.run_job("bash", "-c", 'printf "%s" "$2" > "$1"; exit 37',
                              "test", output, "two words")
        self.assertEqual(result.returncode, 37, result.stderr)
        self.assertEqual(output.read_text(), "two words")
        self.assertEqual(output.stat().st_mode & 0o777, 0o640)
