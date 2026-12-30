"""The shell entry points parse, fail fast on bad input and keep the Hub token private.

Nothing here needs a cluster, a GPU or the network: the scripts run against the stubbed
``python``/``conda`` from ``shell_harness``.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from shell_harness import REPO_ROOT, HarnessTestCase

#: Run directly or submitted with sbatch.
ENTRY_SCRIPTS = (
    "slurm/sbatch_train_lerobot.sh",
    "slurm/sbatch_rollout.sh",
    "slurm/sbatch_prefetch_dataset.sh",
    "scripts/setup_eval_env.sh",
)
#: Sourced only: it inherits the shell options of the entry script that sources it.
LIBRARY_SCRIPT = "scripts/cluster_common.sh"


def _bash(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", *args], env=env, capture_output=True, text=True, timeout=60)


class ShellHygieneTest(unittest.TestCase):
    def test_every_shell_script_parses(self) -> None:
        scripts = sorted(p for folder in ("slurm", "scripts") for p in (REPO_ROOT / folder).glob("*.sh"))
        self.assertGreaterEqual(len(scripts), len(ENTRY_SCRIPTS) + 1)
        for script in scripts:
            with self.subTest(script=script.name):
                result = _bash("-n", str(script))
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_only_entry_scripts_set_strict_mode(self) -> None:
        for name in ENTRY_SCRIPTS:
            with self.subTest(script=name):
                self.assertIn("set -euo pipefail", (REPO_ROOT / name).read_text(encoding="utf-8"))
        self.assertNotIn("set -euo pipefail", (REPO_ROOT / LIBRARY_SCRIPT).read_text(encoding="utf-8"))


class InputValidationTest(HarnessTestCase):
    def test_training_requires_a_data_root(self) -> None:
        result = self.harness.run("slurm/sbatch_train_lerobot.sh", POLICY_TYPE="act", TASK="t",
                                  DATA_ROOT="", BHP_DRY_RUN="1")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("DATA_ROOT is required", result.stderr)

    def test_training_job_accepts_a_download_root(self) -> None:
        root = self.tmp / "public data"
        meta = root / "Office/coffee/meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text('{"codebase_version":"v3.0","total_frames":24}')
        env = self.harness.env(POLICY_TYPE="act", DATASET_DIR=str(root))
        script = REPO_ROOT / "slurm/sbatch_train_lerobot.sh"
        result = _bash(str(script), "--bhp-train", "--", "--epochs", "2", env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = self.harness.recorded_argv()
        self.assertEqual(argv[argv.index("--dataset") + 1], str(root))
        self.assertEqual(argv[argv.index("--") + 1:], ["--epochs", "2"])

    def test_prefetch_rejects_a_path_traversal_repo_id(self) -> None:
        result = self.harness.run("slurm/sbatch_prefetch_dataset.sh", DATASET_REPO_ID="../evil",
                                  BHP_DRY_RUN="1")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("repo id", result.stderr)

    def test_prefetch_dry_run_accepts_a_valid_repo_id(self) -> None:
        out_dir = self.tmp / "prefetch"
        result = self.harness.run("slurm/sbatch_prefetch_dataset.sh", DATASET_REPO_ID="org/name",
                                  OUT_DIR=str(out_dir), BHP_DRY_RUN="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("DATASET_REPO_ID=org/name", result.stdout)
        self.assertEqual(self.status(out_dir)["kind"], "prefetch")

    def test_public_prefetch_requires_a_single_task_folder(self) -> None:
        for task in ("", "Warehouse/*", "../task"):
            with self.subTest(task=task):
                result = self.harness.run(
                    "slurm/sbatch_prefetch_dataset.sh", BHP_DRY_RUN="1",
                    DATASET_REPO_ID="Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid", DATASET_TASK=task,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("DATASET_TASK", result.stderr)

    def test_public_prefetch_returns_the_selected_lerobot_root(self) -> None:
        repo = "Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid"
        task = "Warehouse/catch_falling_box_from_shelf"
        snapshot = self.tmp / "snapshot"
        meta = snapshot / task / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(
            '{"codebase_version":"v3.0","total_episodes":200,"total_frames":156543,"fps":50,"features":{}}'
        )
        (self.tmp / "huggingface_hub.py").write_text(
            "def snapshot_download(repo_id, *, repo_type, revision, allow_patterns):\n"
            f"    assert (repo_id, repo_type, allow_patterns) == ({repo!r}, 'dataset', '{task}/*')\n"
            "    print('requested=' + revision)\n"
            f"    return {str(snapshot)!r}\n"
        )
        for revision in ("", "specific-commit"):
            with self.subTest(revision=revision):
                out = self.tmp / (revision or "default")
                result = self.harness.run(
                    "slurm/sbatch_prefetch_dataset.sh", OUT_DIR=str(out), PYTHONPATH=str(self.tmp),
                    DATASET_REPO_ID=repo, DATASET_TASK=task, DATASET_REVISION=revision,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("requested=" + (revision or "main"), result.stdout)
                self.assertEqual(self.status(out)["snapshot_path"], str(snapshot / task))

    def test_eval_env_setup_has_help_and_rejects_unknown_flags(self) -> None:
        script = str(REPO_ROOT / "scripts/setup_eval_env.sh")
        result = _bash(script, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--force", result.stdout)
        result = _bash(script, "--nope")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown flag", result.stderr)


class TokenPathTest(unittest.TestCase):
    def test_the_hub_token_stays_beside_home_not_in_the_shared_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": f"{tmp}/home",
                   "USER": "testuser", "CACHE_ROOT": f"{tmp}/shared-cache"}
            result = _bash("-c", f'source "{REPO_ROOT / LIBRARY_SCRIPT}"; bhp_setup_caches; '
                                 'printf "%s\\n%s\\n" "$HF_HOME" "$HF_TOKEN_PATH"', env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            hf_home, token_path = result.stdout.splitlines()
            self.assertEqual(token_path, f"{tmp}/home/.cache/huggingface/token")
            self.assertFalse(token_path.startswith(hf_home))


if __name__ == "__main__":
    unittest.main()
