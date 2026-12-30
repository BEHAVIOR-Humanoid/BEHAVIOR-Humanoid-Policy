"""CPU-only regression for training sockets under arbitrarily long run paths."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TrainingRuntimeTest(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK), "requires writable /dev/shm")
    def test_long_output_and_inherited_tmp_do_not_break_real_unix_socket(self):
        script = Path(__file__).resolve().parents[1] / "src/behavior_humanoid_policy/policy/xr1/training_runtime.sh"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / ("long-run-" * 20) / "train"
            env = dict(os.environ, OUTPUT_DIR=str(output), TMPDIR=str(output / "tmp"),
                       XDG_CACHE_HOME=str(Path(directory) / "other-account-cache"))
            probe = (
                'import json, os; from multiprocessing.connection import Listener; '
                'listener = Listener(family="AF_UNIX"); '
                'print(json.dumps(dict(address=listener.address, tmp=os.environ["TMPDIR"], '
                'extensions=os.environ["TORCH_EXTENSIONS_DIR"], '
                'xdg=os.environ["XDG_CACHE_HOME"]))); listener.close()'
            )
            temps = []
            for _ in range(2):
                result = subprocess.run(
                    ["bash", "-c", 'set -euo pipefail; source "$1"; exec "$2" -c "$3"',
                     "test", str(script), sys.executable, probe],
                    env=env, capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                data = json.loads(result.stdout.splitlines()[-1])
                scratch = Path(data["tmp"])
                self.addCleanup(scratch.rmdir)  # Only our empty, uniquely created test directory.
                self.assertLess(len(data["address"].encode()), 108)
                self.assertEqual(scratch.stat().st_mode & 0o777, 0o700)
                self.assertTrue(Path(data["extensions"]).is_relative_to(output))
                cache = Path(data["xdg"])
                self.assertTrue(cache.is_relative_to(output))
                self.assertNotEqual(str(cache), env["XDG_CACHE_HOME"])
                self.assertEqual(cache.stat().st_mode & 0o777, 0o700)
                self.assertEqual(cache.parent, Path(data["extensions"]).parent)
                temps.append(scratch)
            self.assertNotEqual(*temps)

    def test_launcher_sources_runtime_before_python_and_skips_dry_run(self):
        launcher = (Path(__file__).resolve().parents[1] / "slurm/sbatch_train_lerobot.sh").read_text()
        self.assertIn('if [[ "${BHP_DRY_RUN:-0}" != "1" ]]; then\n    source "${BHP_REPO_ROOT}/src/behavior_humanoid_policy/policy/xr1/training_runtime.sh"', launcher)
        self.assertLess(launcher.index("src/behavior_humanoid_policy/policy/xr1/training_runtime.sh"), launcher.index("bhp_load_extra_argv"))
