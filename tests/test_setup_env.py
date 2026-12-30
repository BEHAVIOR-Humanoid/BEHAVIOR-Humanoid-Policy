from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from behavior_humanoid_policy.policy import TRAINING_CONFIGS  # noqa: E402


class SetupTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name).resolve()
        self.repo = self.work / "source checkout"
        self.entry = self.repo / "scripts/setup_env.sh"
        self.entry.parent.mkdir(parents=True)
        shutil.copy(ROOT / "scripts/setup_env.sh", self.entry)
        common = ROOT / "scripts/psi_env_common.sh"
        shutil.copy(common, self.entry.parent)
        self.log = self.work / "calls"
        self.log.touch()
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self.env = {
            "HOME": str(self.work),
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "TRACE": str(self.log),
            "BASE": str(self.work),
            "DATA_ROOT": str(self.work / "data"),
            "DREAMZERO_ROOT": str(self.work / "Psi0-DreamZero"),
            "DREAMZERO_HOME": str(self.work / "model cache"),
        }
        for recipe in ROOT.glob("src/behavior_humanoid_policy/policy/*/train.yaml"):
            target = self.repo / recipe.parent.relative_to(ROOT)
            target.mkdir(parents=True)
            shutil.copy(recipe, target)
            if recipe.with_name("setup_env.sh").is_file():
                (target / "setup_env.sh").write_text(
                    'echo "$PWD $0 $CONDA_PREFIX ${UV_PYTHON:-} ${DREAMZERO_BASE_PYTHON:-} ${XR1_HOME:-}" >> "$TRACE"\n'
                    'echo "${UV_PROJECT_ENVIRONMENT:-} ${VIRTUAL_ENV:-} ${PYTHONHOME:-}" >> "$TRACE"\n'
                    'exit "${INSTALL_EXIT:-0}"\n'
                )
        self.fake("conda", 'echo "conda $*" >> "$TRACE"\necho "$BASE"')
        hook = self.work / "etc/profile.d/conda.sh"
        hook.parent.mkdir(parents=True)
        hook.write_text("""
conda() {
    echo "conda $*" >> "$TRACE"
    case "$1" in
        env) printf '%s\\n' "${EXISTING:-}" ;;
        activate)
            [[ -z "${SKIP_ACTIVATION:-}" ]] || return 0
            local prefix="${CONDA_ENVS_PATH:-$BASE/envs}/$2"
            if [[ -n "${CONDA_PREFIX:-}" ]]; then
                local old="$CONDA_PREFIX/bin"
                export PATH="${PATH/"$old"/$prefix/bin}"
            else
                export PATH="$prefix/bin:$PATH"
            fi
            export CONDA_PREFIX="$prefix" ;;
        install) touch "$BASE/has-pip" ;;
        create)
            mkdir -p "$BASE/envs/$4/bin"
            ln -sf "$BASE/bin/python" "$BASE/envs/$4/bin/python" ;;
        *) return 42 ;;
    esac
}
""")
        for command in ("lerobot-train", "bhp-dataset", "bhp-train", "bhp-infer", "python"):
            self.fake(command, 'echo "${0##*/} $* in $CONDA_PREFIX" >> "$TRACE"')

    def fake(self, name, script):
        path = self.bin / name
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o755)

    def existing_env(self, name):
        prefix = self.work / "custom envs" / name
        (prefix / "bin").mkdir(parents=True)
        shutil.copy(self.bin / "python", prefix / "bin")
        return {"EXISTING": f"{name}  *  {prefix}", "CONDA_ENVS_PATH": str(prefix.parent)}

    def invoke(self, *args, rc=0, **env):
        self.log.write_text("")
        result = subprocess.run(
            ["bash", str(self.entry), *args], cwd=self.work, env={**self.env, **env},
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, rc, (result.stdout, result.stderr))
        return result.stdout, self.log.read_text()

    def test_help_and_previews_need_no_conda(self):
        help_text, calls = self.invoke("--help")
        self.assertFalse(calls)
        self.assertEqual(set(help_text.split("Policies:")[1].splitlines()[0].split()), set(TRAINING_CONFIGS))
        hints = {
            "pi05": (".[pi05]", "Transformers"),
            "gr00t": ("python=3.10",),
            "psi0": ("PSI0_HOME", "5.8 GB", "uv", "3.11"),
            "dreamzero": ("DREAMZERO_HOME", "DreamZero-AgiBot", "UMT5", "uv", "3.11"),
            "xr1": ("9.52 GiB", "export XR1_HOME="),
        }
        for name in TRAINING_CONFIGS:
            with self.subTest(name=name):
                preview, calls = self.invoke(
                    "--dry-run", "--policy", name, DATA_ROOT="", DREAMZERO_ROOT="", DREAMZERO_HOME=""
                )
                self.assertFalse(calls)
                self.assertIn("bh_policy", preview)
                self.assertEqual(f"/{name}/setup_env.sh" in preview, TRAINING_CONFIGS[name].TRAINER != "lerobot")
                for hint in hints.get(name, ()):
                    self.assertIn(hint, preview)
        preview, _ = self.invoke("--policy", "psi0", "--dry-run", SKIP_WEIGHTS="1")
        self.assertNotIn("5.8 GB", preview)

    def test_pi05_adds_pi_to_the_pinned_lerobot(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertTrue(any(dep.startswith("lerobot==") for dep in project["dependencies"]))
        self.assertIn("lerobot[pi]", project["optional-dependencies"]["pi05"])

    def test_pi05_prepares_weights_once_per_invocation_unless_skipped(self):
        for options in ({}, {"SKIP_WEIGHTS": "1"}):
            with self.subTest(options=options):
                preview, _ = self.invoke("--policy", "pi05", "--dry-run", **options)
                _, calls = self.invoke("--policy", "pi05", **options)
                for log in (preview, calls):
                    self.assertEqual(log.count("pi05.prepare_base --no-clobber"), int(not options))
                    self.assertNotIn("--force", log)

    def test_only_selected_policy_is_installed(self):
        for name, recipe in TRAINING_CONFIGS.items():
            with self.subTest(name=name):
                _, calls = self.invoke("--policy", name)
                self.assertIn("conda create -y -n bh_policy python=3.12 pip", calls)
                extra = ".[pi05]" if name == "pi05" else "."
                self.assertIn(f"pip install -e {extra} in {self.work}/envs/bh_policy", calls)
                self.assertIn("bhp-dataset --help", calls)
                self.assertIn("bhp-train --help", calls)
                self.assertIn("bhp-infer --help", calls)
                self.assertEqual("check_transformers_fork" in calls, name == "pi05")
                self.assertEqual("pip install uv" in calls, name in ("xr1", "psi0", "dreamzero"))
                self.assertEqual(calls.count("/setup_env.sh"), int(recipe.TRAINER != "lerobot"))
                if recipe.TRAINER != "lerobot":
                    self.assertIn(f"{self.repo} src/behavior_humanoid_policy/policy/{name}/setup_env.sh", calls)
                if name in ("psi0", "dreamzero"):
                    self.assertEqual(calls.count("conda create"), 1)
                    self.assertEqual(calls.count("conda activate"), 1)

    def test_base_only_and_environment_reuse(self):
        _, calls = self.invoke(ENV_NAME="myenv", **self.existing_env("myenv"))
        self.assertNotIn("conda create", calls)
        self.assertIn("conda activate myenv", calls)
        self.assertIn(f"pip install -e . in {self.work}/custom envs/myenv", calls)
        self.assertNotIn("/setup_env.sh", calls)
        hook = self.work / "etc/profile.d/conda.sh"
        _, calls = self.invoke(ENV_NAME="custom", PYTHON_VERSION="3.13", CONDA_SH=str(hook))
        self.assertIn("conda create -y -n custom python=3.13", calls)
        self.assertNotIn("conda info", calls)
        self.fake("uv", "exit 1")
        _, calls = self.invoke("--policy", "xr1")
        self.assertNotIn("pip install uv", calls)

    def test_xr1_prints_the_installed_asset_path_for_direct_training(self):
        data = Path(self.env["DATA_ROOT"])
        data.mkdir()
        for overrides, home in [
            ({}, data / "xr1_home"),
            ({"DATA_ROOT": ""}, self.repo / "checkpoints/xr1"),
            ({"XR1_HOME": "/custom/cache path"}, Path("/custom/cache path")),
        ]:
            output, calls = self.invoke("--policy", "xr1", **overrides)
            export = next(line for line in output.splitlines() if line.startswith("export XR1_HOME="))
            self.assertEqual(shlex.split(export), ["export", f"XR1_HOME={home}"])
            self.assertIn(str(home), calls)

    def use_policy_installer(self, name):
        setup = Path("src/behavior_humanoid_policy/policy") / name / "setup_env.sh"
        shutil.copy(ROOT / setup, self.repo / setup)
        root = self.work / ("Psi0" if name == "psi0" else "Psi0-DreamZero")
        (root / ".git").mkdir(parents=True)
        self.fake("git", 'echo "$DREAMZERO_COMMIT"')
        self.env["DREAMZERO_COMMIT"] = "test"
        self.fake("uv", """
echo "uv $* ${UV_PYTHON:-} ${UV_PROJECT_ENVIRONMENT:-}" >> "$TRACE"
case "$1 $2" in
    "python install") exit 0 ;;
    "python find") echo "$BASE/bin/managed-python" ;;
    *) exit 17 ;;
esac
""")
        self.fake("managed-python", '[[ "$2" == *version_info* ]]')
        self.fake("install", "exit 0")
        return root / (".venv" if name == "psi0" else ".venv-dreamzero") / "bin/python"

    def test_psi_setup_without_system_python(self):
        for command in ("bash", "dirname", "awk", "grep", "mkdir", "ln"):
            (self.bin / command).symlink_to(shutil.which(command))
        bin_dir = self.work / "envs/bh_policy/bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "python3").symlink_to(sys.executable)
        (bin_dir / "basename").symlink_to(shutil.which("basename"))
        for name in ("psi0", "dreamzero"):
            with self.subTest(name=name):
                self.use_policy_installer(name)
                env = dict(PATH=str(self.bin))
                output, calls = self.invoke("--policy", name, "--dry-run", **env)
                self.assertIn("Python 3.11", output)
                self.assertFalse(calls)
                _, calls = self.invoke("--policy", name, rc=17, **env)
                self.assertIn("uv python install", calls)
                _, calls = self.invoke("--policy", name, rc=2, PSI0_HOME=self.env["DREAMZERO_HOME"], **env)
                self.assertNotIn("uv python install", calls)

    def test_managed_python_override_and_reuse(self):
        for name, var in (("dreamzero", "DREAMZERO_BASE_PYTHON"), ("psi0", "UV_PYTHON")):
            with self.subTest(policy=name):
                python = self.use_policy_installer(name)
                env = dict(DATA_ROOT="", DREAMZERO_HOME="", UV_PROJECT_ENVIRONMENT="/unrelated")
                output, calls = self.invoke("--policy", name, rc=17, **env)
                self.assertIn(str(self.repo / "checkpoints" / name), output)
                self.assertIn("uv python install", calls)
                self.assertIn(str(self.bin / "managed-python"), calls)
                self.assertNotIn("/unrelated", calls)
                self.assertEqual(calls.count("conda create"), 1)
                self.fake("wrong-python", "exit 1")
                self.invoke("--policy", name, rc=2, **{var: str(self.bin / "wrong-python")})
                self.fake("custom", '[[ "$2" == *version_info* ]]')
                _, calls = self.invoke("--policy", name, rc=17, **{var: str(self.bin / "custom")})
                self.assertNotIn("uv python install", calls)
                self.assertIn(str(self.bin / "custom"), calls)
                python.parent.mkdir(parents=True)
                python.symlink_to(self.bin / "custom")
                _, calls = self.invoke("--policy", name, rc=17)
                self.assertNotIn("uv python install", calls)
                self.assertIn(str(python), calls)
                python.unlink()
                self.assertFalse(self.invoke("--policy", name, rc=2)[1])

    def test_invalid_inputs_fail_before_installing(self):
        for args in [
            ("--policy",), ("--policy", "llm"), ("--all",),
            ("--policy", "../policy/act"), ("--policy", "act", "--policy", "xr1"),
        ]:
            with self.subTest(args=args):
                self.assertFalse(self.invoke(*args, rc=2)[1])
        self.assertFalse(self.invoke("--policy", "gr00t", GR00T_CONDA_ENV="bh_policy", rc=2)[1])

    def test_separate_psi_checkouts(self):
        root = self.work / "Psi0"
        for name in ("psi0", "dreamzero"):
            alias = self.repo / "../Psi0"
            self.assertFalse(self.invoke("--policy", name, DREAMZERO_ROOT=str(alias), rc=2)[1])
        root.mkdir()
        link = self.work / "alias"
        link.symlink_to(root)
        for name in ("psi0", "dreamzero"):
            self.assertFalse(self.invoke("--policy", name, DREAMZERO_ROOT=str(link), rc=2)[1])
        (root / ".bhp-dreamzero-pin").touch()
        self.assertFalse(self.invoke("--policy", "psi0", rc=2)[1])
        dz = Path(self.env["DREAMZERO_ROOT"])
        (dz / ".venv").mkdir(parents=True)
        self.assertFalse(self.invoke("--policy", "dreamzero", rc=2)[1])

    def test_dreamzero_default_checkout_and_cache(self):
        output, calls = self.invoke("--policy", "dreamzero", DREAMZERO_ROOT="", DREAMZERO_HOME="",
                                    SKIP_WEIGHTS="1")
        self.assertIn(str(self.work / "Psi0-DreamZero"), output)
        self.assertIn(str(self.work / "data/dreamzero_home"), output)
        self.assertNotIn("bh_psi0", calls)
        self.assertNotIn("downloads", output)

    def test_rejects_shared_environment_and_cache_before_install(self):
        for conflict in ({"DREAMZERO_BASE_PYTHON": str(self.work / "Psi0/.venv/bin/python")},
                         {"PSI0_HOME": self.env["DREAMZERO_HOME"]},
                         {"DREAMZERO_HOME": str(self.work / "data/psi0_home")}):
            with self.subTest(conflict):
                self.assertFalse(self.invoke("--policy", "dreamzero", rc=2, **conflict)[1])

    def test_base_python_cannot_shadow_the_activated_environment(self):
        active = self.work / "envs/bh"
        self.fake("python", 'echo "$0 $* with CONDA_PREFIX=$CONDA_PREFIX" >> "$TRACE"')
        _, calls = self.invoke(
            CONDA_PREFIX=str(active), PATH=f"{self.bin}:{self.work}/condabin:{active}/bin:/usr/bin:/bin", rc=2,
        )
        self.assertIn("conda activate bh_policy", calls)
        self.assertNotIn("/bin/python", calls)

    def test_stale_or_missing_activation_stops_before_pip(self):
        existing = self.existing_env("bh_policy")
        for env in ({}, {"CONDA_PREFIX": str(self.work)}):
            with self.subTest(env=env):
                _, calls = self.invoke(SKIP_ACTIVATION="1", rc=2, **existing, **env)
                self.assertIn("conda activate bh_policy", calls)
                self.assertNotIn("-m pip", calls)

    def test_rejects_base_as_launcher_environment(self):
        for name in ("base", "root"):
            with self.subTest(name=name):
                _, calls = self.invoke(ENV_NAME=name, rc=2)
                self.assertNotIn("conda create", calls)
                self.assertNotIn("-m pip", calls)

    def test_installer_does_not_inherit_virtualenv(self):
        venv = str(self.work / ".venv")
        active = self.work / "envs/bh"
        _, calls = self.invoke(
            "--policy", "gr00t", VIRTUAL_ENV=venv, PYTHONHOME=venv,
            CONDA_PREFIX=str(active), PATH=f"{active}/bin:{self.env['PATH']}",
        )
        self.assertIn("/gr00t/setup_env.sh", calls)
        self.assertNotIn(venv, calls)

    def test_existing_launcher_without_pip(self):
        self.fake("python", '[[ "$*" != "-m pip --version" || -e "$BASE/has-pip" ]]')
        existing = self.existing_env("bh_policy")
        _, calls = self.invoke("--policy", "act", **existing)
        self.assertIn("conda install -y -n bh_policy pip", calls)
        _, calls = self.invoke("--policy", "act", **existing)
        self.assertNotIn("conda install", calls)

    def rollout_setup(self):
        self.env["TMPDIR"] = str(self.work)
        self.entry = ROOT / "scripts/setup_eval_env.sh"
        self.env["BH_REPO_ROOT"] = str(self.repo)
        (self.repo / "behavior_humanoid/rollout").mkdir(parents=True)
        (self.repo / "behavior_humanoid/rollout/policy_eval_sync.py").touch()
        (self.repo / "bhddl/bhddl").mkdir(parents=True)
        (self.repo / "constraints.txt").write_text("mujoco==3.11.0\nonnxruntime-gpu==1.23.2\n")
        self.env.update(self.existing_env("bh_policy"))

    def test_rollout_setup_reuses_training_env_and_checks_without_installing(self):
        self.rollout_setup()
        output, calls = self.invoke("--dry-run", PATH="/usr/bin:/bin", BH_REPO_ROOT="")
        self.assertIn("bh_policy", output)
        self.assertNotIn("pip install", calls)
        output, calls = self.invoke()
        self.assertNotIn("EVAL_CONDA_ENV=bh_policy", output)
        self.assertIn("mujoco==3.11.0", calls)
        self.assertIn("onnxruntime-gpu==1.23.2", calls)
        self.assertIn(f"in {self.work}/custom envs/bh_policy", calls)
        self.assertNotIn("conda create", calls)
        installs = [line for line in calls.splitlines() if "pip install" in line]
        self.assertTrue(installs)
        for package in ("--upgrade pip", " torch", "lerobot==", " numpy"):
            self.assertFalse(any(package in line for line in installs))
        _, calls = self.invoke("--check-only")
        self.assertIn("python - ", calls)
        self.assertNotIn("pip install", calls)
        _, calls = self.invoke("--name", "bh_eval", "--force", EXISTING="bh_eval", CONDA_ENVS_PATH="")
        self.assertIn("conda env remove -y -n bh_eval", calls)
        self.assertIn("conda create -y -n bh_eval", calls)
        self.assertIn(f"in {self.work}/envs/bh_eval", calls)
        python = self.work / "custom envs/bh_policy/bin/python"
        python.write_text("#!/bin/bash\nexit 17\n")
        self.invoke("--check-only", rc=17)

    def test_setup_never_rebuilds_training_or_installs_renderer_into_bh(self):
        self.rollout_setup()
        for flags, env in (([], {}), (["--name", "bh_policy"], {}), ([], {"EVAL_CONDA_ENV": "bh_policy"}),
                           (["--name", "bh"], {}), (["--name", "base"], {}),
                           (["--name", "bh_render"], {}), (["--name", "rtx"], {"ISAAC_CONDA_ENV": "rtx"})):
            with self.subTest(flags=flags, env=env):
                _, calls = self.invoke("--force", *flags, rc=2, **env)
                self.assertNotIn("conda env remove", calls)
                self.assertNotIn("pip install", calls)
        self.entry = ROOT / "scripts/setup_isaac_render_env.sh"
        self.fake("git", "exit 0")
        self.env["CONDA_SH"] = str(self.work / "etc/profile.d/conda.sh")
        for env in ({"ENV_NAME": "bh"}, {"ENV_NAME": "teleop", "BH_CONDA_ENV": "teleop"},
                    {"ENV_NAME": "base"}, {"ENV_NAME": "gr00t"}):
            _, calls = self.invoke(rc=2, **env)
            self.assertFalse(calls)
        _, calls = self.invoke("--dry-run", rc=2)
        self.assertFalse(calls)
        _, calls = self.invoke(CONDA_ENVS_PATH="")
        self.assertIn("conda activate bh_render", calls)
        self.assertIn("orjson", calls)

    def test_failure_stops_setup(self):
        self.invoke("--policy", "gr00t", INSTALL_EXIT="37", rc=37)
        self.fake("python", "exit 17")
        _, calls = self.invoke("--policy", "psi0", rc=17)
        self.assertNotIn("/setup_env.sh", calls)


if __name__ == "__main__":
    unittest.main()
