"""Run both public launch paths. Replace only the scheduler and evaluator."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from shell_harness import HarnessTestCase, REPO_ROOT, _write


class InferTest(HarnessTestCase):
    def setUp(self):
        super().setUp()
        h = self.harness
        shutil.copytree(REPO_ROOT / "slurm", h.repo / "slurm")
        self.out = self.tmp / "my output"
        self.record = self.tmp / "invocation.json"
        self.command = [sys.executable, "-S", "-c",
                        "import sys; sys.path.insert(0, sys.argv.pop(1)); "
                        "from behavior_humanoid_policy.infer import main; sys.exit(main())",
                        str(h.repo / "src")]
        _write(h.bin / "sbatch", """#!/bin/bash
set -eu
touch "$HOME/submitted"
export SLURM_JOB_ID=123 SLURM_SUBMIT_DIR="$BHP_REPO_ROOT"
exec bash "$@"
""", executable=True)
        _write(h.bin / "eval", f"#!{sys.executable}\n" + """
import json, os, signal, sys
from pathlib import Path
if sys.argv[1] == "-c":
    sys.exit(0)
env = {k: os.environ.get(k) for k in ('MUJOCO_GL','BH_ROOT','BODY_CONTROL','PYTHONPATH',
       'BHP_CUSTOM_FACTORY','SONIC_DECODER','SONIC_DECODER_PATH','POLICY_BACKEND',
       'BHP_ROLLOUT_EMBODIMENT','HF_HUB_OFFLINE','HF_HOME','HF_TOKEN_PATH','BH_PHYSICS_SOLVER')}
path = Path(os.environ['RECORD'])
path.write_text(json.dumps(dict(argv=sys.argv[1:], env=env, cwd=os.getcwd())))
if os.getenv('WAIT'):
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(143))
    path.with_suffix('.pid').write_text(str(os.getpid()))
    signal.pause()
print('evaluation output')
sys.exit(int(os.environ.get('RC', 0)))
""", executable=True)
        self.env = h.env(EVAL_PYTHON=str(h.bin / "eval"), ISAAC_PYTHON=sys.executable, RECORD=str(self.record),
                         BH_REPO_ROOT=str(h.bh_repo), TMPDIR=str(self.tmp))
        self.run_args = ["--checkpoint", str(h.checkpoint), "--activity", "make_coffee", "--out", str(self.out)]
        self.args = [*self.run_args, "--n-tries", "1", "--seed", "7"]

    def invoke(self, args, *, batch=False, **extra):
        cmd = [self.harness.bin / "sbatch", self.harness.repo / "slurm/sbatch_rollout.sh"] if batch else self.command
        return subprocess.run([*cmd, *args], cwd=self.tmp, env={**self.env, **extra},
                              text=True, capture_output=True, timeout=15)

    def test_local_and_sbatch_use_the_same_evaluator(self):
        tokens = ["--camera", "x y", "*", "", "a'b", "$HOME", "two\nlines"]
        for name in ("act", "diffusion", "pi05"):
            with self.subTest(name=name):
                config = self.harness.checkpoint / "pretrained_model/config.json"
                config.write_text(json.dumps({"type": name}))
                args = ["--policy", name, *self.args, "--", *tokens]
                result = self.invoke(args, RC="37")
                self.assertEqual(result.returncode, 37, result.stderr)
                self.assertFalse((self.tmp / "home/submitted").exists())
                first = json.loads(self.record.read_text())
                argv = first["argv"]
                self.assertEqual(argv[0], str(self.harness.repo / "scripts/policy_eval_isaac.py"))
                self.assertEqual(argv[argv.index("--policy-shim") + 1], "behavior_humanoid_policy.rollout.lerobot_eval")
                self.assertEqual(self.status(self.out)["renderer"], "isaac")
                self.assertEqual(argv[-len(tokens):], tokens)
                self.assertEqual(first["cwd"], str(self.harness.bh_repo))
                self.assertEqual(first["env"]["BHP_ROLLOUT_EMBODIMENT"], "behavior_humanoid")
                self.assertIn(str(self.harness.repo / "src"), first["env"]["PYTHONPATH"].split(os.pathsep))
                self.assertIn("evaluation output", (self.out / "rollout.log").read_text())
                self.assertEqual(self.status(self.out)["exit_code"], 37)
                self.out.rename(self.tmp / f"cli-{name}")
                self.record.unlink()
                batch = self.invoke([], batch=True, RC="37", CHECKPOINT=str(self.harness.checkpoint),
                                    ACTIVITY="make_coffee", OUT_DIR=str(self.out), SEED="7", N_TRIES="1",
                                    BHP_ISOLATED_RUNTIME="1", POLICY_BACKEND="lerobot",
                                    BHP_EXTRA_ARGV=json.dumps(tokens))
                self.assertEqual(batch.returncode, 37, batch.stderr)
                self.assertTrue((self.tmp / "home/submitted").is_file())
                self.assertEqual(self.status(self.out)["slurm_job_id"], "123")
                self.assertEqual(self.status(self.out)["exit_code"], 37)
                self.assertEqual(json.loads(self.record.read_text()), first)
                self.out.rename(self.tmp / f"batch-{name}")
                (self.tmp / "home/submitted").unlink()
                self.record.unlink()

    def test_local_evaluator_uses_selected_simulator_and_user_cache(self):
        for name in ("DATA_ROOT", "CACHE_ROOT", "HF_HOME", "CLUSTER_HOME", "PYTHONPATH"):
            self.env.pop(name, None)
        cache = self.tmp / "user cache"
        result = self.invoke(["--policy", "act", *self.args], XDG_CACHE_HOME=str(cache))
        self.assertEqual(result.returncode, 0, result.stderr)
        env = json.loads(self.record.read_text())["env"]
        self.assertEqual(Path(env["HF_HOME"]), cache / "huggingface")
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[:3],
                         [str(self.harness.repo / "src"), str(self.harness.bh_repo),
                          str(self.harness.bh_repo / "bhddl")])

    def test_local_model_caches_without_shared_storage(self):
        from behavior_humanoid_policy.rollout.runtime import prepare_model

        for name in ("xr1", "psi0", "gr00t"):
            with self.subTest(name=name):
                env = dict(BHP_REPO_ROOT=str(self.harness.repo), HOME=str(self.tmp),
                           POLICY_BACKEND=name, XR1_PYTHON=sys.executable)
                prepare_model(env, slurm=False)
                if name in ("xr1", "psi0"):
                    home = self.harness.repo / "checkpoints" / name
                    if name == "xr1":
                        self.assertEqual(Path(env["XR1_HOME"]), home)
                    self.assertEqual(Path(env["CACHE_ROOT"]), home / "cache")
                else:
                    self.assertEqual(Path(env["CACHE_ROOT"]), self.tmp / ".cache")
                self.assertFalse(Path(env["CACHE_ROOT"]).exists())

    def test_preview_uses_bhddl_activity_without_side_effects(self):
        result = self.invoke(["--dry-run", "--policy", "act", *self.args])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--bhddl-activity make_coffee", result.stdout)
        self.assertIn("--n-tries 1 --max-ticks 39000 --seed 7", result.stdout)
        for path in (self.out, self.record, self.tmp / "cache", self.tmp / "home/gpu-query",
                     self.tmp / "home/submitted"):
            self.assertFalse(path.exists(), path)

    def test_unmeasured_activity_needs_an_explicit_budget(self):
        args = ["--dry-run", "--policy", "act", *self.args]
        args[args.index("make_coffee")] = "unmeasured_task"
        result = self.invoke(args)
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("no measured max_ticks budget for activity 'unmeasured_task'", result.stderr)
        self.assertIn("--max-ticks", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("COMMAND=", result.stdout)
        result = self.invoke([*args, "--max-ticks", "2000"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--max-ticks 2000", result.stdout)

    def test_explicit_budget_overrides_the_measured_one(self):
        result = self.invoke(["--dry-run", "--policy", "act", *self.args, "--max-ticks", "7"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--n-tries 1 --max-ticks 7 --seed 7", result.stdout)

    def test_sonic_decoder_overrides_and_simulator_layouts(self):
        assets = self.harness.bh_repo / "assets"
        legacy = assets / "ckpts/sonic/model_decoder.onnx"
        current = assets / "SONIC_ckpts/model_decoder.onnx"
        override = _write(self.tmp / "custom decoder.onnx", "")
        args = ["--dry-run", "--policy", "act", *self.args]

        def check(expected, **env):
            result = self.invoke(args, **env)
            self.assertEqual(result.returncode, 0, result.stderr)
            cmd = shlex.split(result.stdout.split("COMMAND=")[1].splitlines()[0])
            self.assertEqual(cmd[cmd.index("--decoder") + 1], str(expected.resolve()))

        check(legacy)
        _write(current, "")
        check(current)
        check(override, SONIC_DECODER_PATH=str(override))
        check(legacy, SONIC_DECODER=str(legacy), SONIC_DECODER_PATH=str(override))
        result = self.invoke(args, SONIC_DECODER=str(self.tmp / "missing.onnx"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing.onnx", result.stderr)

    def test_conflicts_and_invalid_tokens_never_reach_the_evaluator(self):
        for args, env in [
            ([], {}), (["--policy", "act", "--controller", "mypkg:load"], {}),
            (["--policy", "unknown"], {"POLICY_BACKEND": "lerobot"}),
            (["--policy", "act", "--policy", "pi05"], {}),
            (["--policy", "act", "--seed=5"], {}),
            (["--policy", "act"], {"BODY_CONTROL": "joint"}),
            (["--policy", "act"], {"ROLLOUT_EMBODIMENT": "unknown"}),
            (["--policy", "act"], {"BHP_ROLLOUT_EMBODIMENT": "unknown"}),
            (["--policy", "act"], {"BHP_EXTRA_ARGV": '["--bhddl-activity", "other"]'}),
            (["--policy", "act"], {"BHP_EXTRA_ARGV": '["--bddl-activity", "other"]'}),
            (["--policy", "lerobot"], {"EXTRA_ARGS": "--out=/tmp/other"}),
            (["--policy", "lerobot"], {"BHP_EXTRA_ARGV": '[1]'}),
            (["--policy", "act"], {"BHP_REPO_ROOT": str(self.tmp)}),
            *[ (["--policy", "act", "--", arg], {}) for arg in
               ("--controller=m:load", "--checkp", "--policy-device=cpu", "--policy-shim=x", "--seed=2", "--no-video", "--wrist", "--no-wrist",
                "--no-resume", "--no-dry-run", "--bhddl-problem=1", "--renderer=isaac") ],
        ]:
            with self.subTest(args=args, env=env):
                result = self.invoke([*self.args, *args], **env)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(self.record.exists())
                self.assertFalse(self.out.exists())

    def test_public_flags_and_removed_spellings(self):
        help_result = self.invoke(["--help"])
        self.assertEqual(help_result.returncode, 0)
        common, advanced = help_result.stdout.split("Common:")[1].split("Advanced:")
        self.assertEqual(set(re.findall(r"--([a-z][a-z-]+)", common)), {
            "policy", "controller", "checkpoint", "activity", "out", "n-tries",
        })
        self.assertEqual(set(re.findall(r"--([a-z][a-z-]+)", advanced)), {
            "config", "seed", "max-ticks", "workers", "device", "bhddl-problem", "video", "no-video",
            "resume", "no-resume", "dry-run", "no-dry-run",
        })
        retired = ("backend", "embodiment", "action-steps", "inference-steps", "body-control",
                   "render-backend", "video-fps", "wrist", "no-wrist", "bh-repo-root", "repo-root",
                   "eval-python", "isaac-python", "decoder", "policy-device", "denoising-steps")
        for flag in retired:
            with self.subTest(flag=flag):
                result = self.invoke(["--policy", "act", *self.args, "--dry-run", "--" + flag, "old"])
                self.assertEqual(result.returncode, 2)
                self.assertIn("unrecognized arguments: --" + flag, result.stderr)

    def test_custom_factory_is_forwarded_only_by_explicit_choice(self):
        factory = "missing.package:load"
        checkpoint = self.tmp / "user checkpoint"
        _write(checkpoint / "dataset_fps.json", '{"fps": 25}')
        args = ["--checkpoint", str(checkpoint), *self.args[2:]]
        for selector, space in (("--policy", "sonic"), ("--controller", "joint")):
            if space == "joint":
                (checkpoint / "dataset_fps.json").unlink()
                (self.harness.bh_repo / "assets/ckpts/sonic/model_decoder.onnx").unlink()
                self.env.update(SONIC_DECODER="stale", SONIC_DECODER_PATH="stale")
            for batch in (False, True):
                with self.subTest(selector=selector, batch=batch):
                    tail = ["--sonic-device", "cpu"] if space == "sonic" else ["--eyes", "both"]
                    command = [selector, factory, *args, "--", *tail]
                    preview = self.invoke(["--dry-run", *command], batch=batch)
                    self.assertEqual(preview.returncode, 0, preview.stderr)
                    self.assertIn("BHP_CUSTOM_FACTORY=" + factory, preview.stdout)
                    self.assertFalse(self.record.exists())
                    self.assertFalse(self.out.exists())
                    result = self.invoke(command, batch=batch, BHP_ISOLATED_RUNTIME="1",
                                         BHP_CUSTOM_FACTORY="old:load", BHP_ROLLOUT_WRIST="0")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    launch = json.loads(self.record.read_text())
                    env, argv = launch["env"], launch["argv"]
                    self.assertEqual(env["BHP_CUSTOM_FACTORY"], factory)
                    self.assertEqual(env["POLICY_BACKEND"], "custom")
                    self.assertEqual(env["BODY_CONTROL"], space)
                    self.assertEqual(argv[argv.index("--policy-shim") + 1], "behavior_humanoid_policy.rollout.custom_eval")
                    self.assertIn("--wrist", argv)
                    self.assertEqual("--decoder" in argv, space == "sonic")
                    self.assertEqual(argv[-2:], tail)
                    if space == "joint":
                        self.assertIsNone(env["SONIC_DECODER"])
                        self.assertIsNone(env["SONIC_DECODER_PATH"])
                    self.record.unlink()
                    self.out.rename(self.tmp / f"launch-{space}-{batch}")

    def test_custom_factory_never_comes_from_the_environment(self):
        for batch in (False, True):
            for flags, settings in (
                ([], {"POLICY_BACKEND": "custom", "BHP_CUSTOM_FACTORY": "x:load"}),
                (["--policy", "act"], {"BODY_CONTROL": "joint", "BHP_CUSTOM_FACTORY": "x:load"}),
                (["--policy", "pkg..name:load"], {}), (["--controller", "not.a.factory"], {}),
                (["--controller", "pkg:load", "--", "--sonic-device=cpu"], {}),
                (["--controller", "pkg:load"], {"EXTRA_ARGS": "--sonic-dev cpu"}),
                (["--controller", "pkg:load()"], {}), (["--controller", "pkg:load:more"], {}),
            ):
                with self.subTest(batch=batch, flags=flags):
                    result = self.invoke(["--dry-run", *self.args, *flags], batch=batch, **settings)
                    self.assertEqual(result.returncode, 2, result.stdout)
                    self.assertNotIn("COMMAND=", result.stdout)
            result = self.invoke(["--policy", "act", *self.args], batch=batch, POLICY_BACKEND="custom",
                                 BHP_CUSTOM_FACTORY="x:load", BHP_ISOLATED_RUNTIME="1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsNone(json.loads(self.record.read_text())["env"]["BHP_CUSTOM_FACTORY"])
            self.out.rename(self.tmp / f"builtin-{batch}")

    def test_explicit_policy_must_match_lerobot_config(self):
        config = self.harness.checkpoint / "pretrained_model/config.json"
        config.write_text('{"type":"diffusion"}')
        result = self.invoke(["--policy", "act", *self.args])
        self.assertEqual(result.returncode, 2)
        self.assertIn("conflicts with checkpoint type", result.stderr)
        self.assertFalse(self.record.exists())
        result = self.invoke(["--policy", "lerobot", *self.args, "--dry-run"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("lerobot_eval", result.stdout)

    def test_dreamzero_never_removes_an_existing_runtime_file(self):
        checkpoint = self.tmp / "model"
        for name in ("config.json", "experiment_cfg/conf.yaml", "experiment_cfg/metadata.json", "model.safetensors"):
            _write(checkpoint / name, "{}")
        existing = self.tmp / "keep"
        existing.write_text("unrelated")
        self.env["DREAMZERO_SERVER_DEVICE"] = "cuda:1"
        for key in ("DREAMZERO_SOCKET", "DREAMZERO_DIST_FILE"):
            with self.subTest(key=key):
                result = self.invoke(["--policy", "dreamzero", "--checkpoint", str(checkpoint), *self.args[2:],
                                      "--dry-run"],
                                     DREAMZERO_PYTHON=sys.executable,
                                     **{key: str(existing)})
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("unused socket", result.stderr)
                self.assertEqual(existing.read_text(), "unrelated")
                self.assertFalse(self.record.exists())

    def test_remote_joint_resume_checks_warmup_before_launch(self):
        factory = "behavior_humanoid_policy.serving.remote:load"
        args = ["--controller", factory, *self.args[2:], "--resume", "--dry-run"]
        _write(self.out / "metrics.json", "{}")
        for version, saved, ticks, expected in (
            (1, 100, "0", 2), (1, None, "0", 2), (1, 0, "0", 0),
            (1, 100, "", 2), (2, 7, "1", 2), (2, 7, "07", 0), (2, 100, "", 0),
        ):
            with self.subTest(version=version, saved=saved, ticks=ticks):
                custom = dict(factory=factory, space="joint", version=version, hz=50,
                              cameras=["left", "wrist_left", "wrist_right"])
                provenance = dict(checkpoint=str(self.out), body_control="joint", custom=custom)
                if saved is not None:
                    provenance["settle_ticks"] = saved
                _write(self.out / "trials/trial_0000/trial.json", json.dumps({"provenance": provenance}))
                result = self.invoke(args, BHP_SETTLE_TICKS=ticks)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertFalse(self.record.exists())

    def test_parallel_resume_preflight_precedes_writes(self):
        _write(self.out / "metrics.json", "{}")
        _write(self.out / "status.json", "{}")
        _write(self.out / "rollout.log", "original")
        for changed in ({"checkpoint": "old"}, {"body_control": "joint"}, {},
                        {"checkpoint": str(self.harness.checkpoint / "pretrained_model"),
                         "args": {"checkpoint": "old"}}):
            with self.subTest(changed=changed):
                trial = self.out / "workers/0000/trials/trial_0000/trial.json"
                _write(trial, json.dumps({"provenance": changed}))
                result = self.invoke(["--policy", "lerobot", *self.run_args, "--n-tries", "2",
                                      "--workers", "2", "--resume"])
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("new OUT_DIR", result.stderr)
                self.assertEqual((self.out / "rollout.log").read_text(), "original")
                self.assertEqual((self.out / "status.json").read_text(), "{}")
                self.assertFalse((self.out / "resume_requested.json").exists())
                self.assertFalse(self.record.exists())

    def test_sigterm_stops_evaluator_and_records_exit_code(self):
        process = subprocess.Popen([*self.command, "--policy", "act", *self.args],
                                   cwd=self.tmp, env=dict(self.env, WAIT="1"),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            pid = self.record.with_suffix(".pid")
            deadline = time.monotonic() + 10
            while not pid.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.025)
            process.terminate()
            output, _ = process.communicate(timeout=10)
            self.assertTrue(pid.is_file(), output)
            self.assertEqual(process.returncode, 128 + signal.SIGTERM, output)
            self.assertEqual(self.status(self.out)["exit_code"], process.returncode)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid.read_text()), 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_group_signals_reach_the_evaluator(self):
        for sig in (signal.SIGHUP, signal.SIGKILL):
            with self.subTest(sig=sig):
                pidfile = self.record.with_suffix(".pid")
                pidfile.unlink(missing_ok=True)
                process = subprocess.Popen([*self.command, "--policy", "act", *self.args],
                                           cwd=self.tmp, env=dict(self.env, WAIT="1"),
                                           stdout=subprocess.DEVNULL, start_new_session=True)
                try:
                    deadline = time.monotonic() + 10
                    while not pidfile.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.025)
                    self.assertEqual(os.getpgid(int(pidfile.read_text())), process.pid)
                    os.killpg(process.pid, sig)
                    code = process.wait(timeout=10)
                    if sig == signal.SIGKILL:
                        self.assertEqual(code, -sig)
                    else:
                        self.assertEqual(code, 128 + sig)
                        self.assertEqual(self.status(self.out)["exit_code"], code)
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)

    def test_wrist_selection_reaches_the_isaac_parser(self):
        # Run the real Isaac parser and stop at its first render sizing decision.
        parser = _write(self.tmp / "probe", f"#!{sys.executable}\n" + """
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import policy_eval_isaac as isaac
def inspect(wrist, *args):
    Path(os.environ['RECORD']).write_text(str(wrist))
    sys.exit(0)
isaac.ego_resolution = inspect
isaac.main(sys.argv[2:])
""", executable=True)
        config = self.harness.checkpoint / "pretrained_model/config.json"
        self.command.remove("-S")
        _write(self.harness.bin / "python3", f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n', executable=True)
        wrist_on = _write(self.tmp / "on.yaml", "wrist: true")
        wrist_off = _write(self.tmp / "off.yaml", "wrist: false")
        for batch in (False, True):
            for camera, flags, env, enabled in (
                ("wrist_left", [], {}, True), ("left", [], {}, False),
                ("wrist_left", [], {"BHP_ROLLOUT_WRIST": "0"}, False),
                ("left", [], {"BHP_ROLLOUT_WRIST": "1"}, True),
                ("left", ["--config", str(wrist_on)], {"BHP_ROLLOUT_WRIST": "0"}, True),
                ("wrist_left", ["--config", str(wrist_off)], {"BHP_ROLLOUT_WRIST": "1"}, False),
            ):
                with self.subTest(batch=batch, camera=camera, flags=flags, env=env):
                    config.write_text(json.dumps({"input_features": {"observation.images." + camera: {}}}))
                    self.record.unlink(missing_ok=True)
                    result = self.invoke(["--policy", "act", *self.run_args, *flags], batch=batch,
                                         EVAL_PYTHON=str(parser), ISAAC_PYTHON=sys.executable, BHP_ISOLATED_RUNTIME="1",
                                         OPENBLAS_NUM_THREADS="1", **env)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(self.record.read_text(), str(enabled))

    def test_command_options_override_inherited_defaults(self):
        for flags in (["--policy", "act"], ["--policy", "lerobot"]):
            result = self.invoke([*flags, *self.args, "--bhddl-problem", "0", "--dry-run"],
                                 BHDDL_PROBLEM="1", POLICY_BACKEND="gr00t")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("lerobot_eval", result.stdout)
            self.assertNotIn("--bhddl-problem", result.stdout)
        result = self.invoke(["--policy", "act", *self.args, "--no-resume", "--no-dry-run"],
                             RESUME="1", BHP_DRY_RUN="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.record.is_file())

    def test_gpu_detection_counts_devices_without_enabling_parallel_trials(self):
        _write(self.harness.bin / "nvidia-smi", "#!/bin/bash\necho L40S\necho L40S\n", executable=True)
        result = self.invoke(["--policy", "act", *self.run_args, "--n-tries", "4"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GPU_COUNT=2\n", result.stdout)
        self.assertIn("ROLLOUT_WORKERS=1\n", result.stdout)
        self.assertTrue(json.loads(self.record.read_text())["argv"][0].endswith("/policy_eval_isaac.py"))

    def test_preview_ignores_stale_gpu_model_and_handles_missing_home(self):
        args = ["--policy", "act", *self.run_args, "--n-tries", "4", "--dry-run"]
        result = self.invoke(args, BHP_GPU_MODEL="NVIDIA L40S")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ROLLOUT_WORKERS=1\n", result.stdout)
        result = self.invoke([*args, "--workers", "3"], ROLLOUT_WORKERS="2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ROLLOUT_WORKERS=3\n", result.stdout)
        self.assertIn("parallel_rollout.py --workers 3", result.stdout)
        for key in ("HOME", "CLUSTER_HOME", "CACHE_ROOT", "DATA_ROOT"):
            self.env.pop(key, None)
        result = self.invoke(args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("HOME", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.out.exists())

    def test_early_failure_updates_only_separate_status(self):
        status = self.tmp / "reports"
        old = '{"exit_code":0,"success_rate":1}'
        _write(self.out / "status.json", old)
        args = ["--policy", "act", *self.args]
        for flags in (args, ["--policy", "act", *self.args[:4]]):
            for dry in (True, False):
                _write(status / "status.json", old)
                result = self.invoke([*flags, *(["--dry-run"] if dry else [])], BHP_STATUS_DIR=str(status),
                                     BH_REPO_ROOT=str(self.tmp / "absent"))
                self.assertEqual(result.returncode, 2)
                self.assertEqual(self.status(status)["exit_code"], 0 if dry else 2)
                self.assertEqual((self.out / "status.json").read_text(), old)
        for bad in ({"BHP_EXTRA_ARGV": "[1]"}, {"POLICY_HZ": "-1"}):
            with self.subTest(bad=bad):
                _write(status / "status.json", old)
                result = self.invoke(args, BHP_STATUS_DIR=str(status), batch=True, **bad)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(self.status(status)["exit_code"], 2)
                self.assertEqual(self.status(status)["slurm_job_id"], "123")
                self.assertEqual((self.out / "status.json").read_text(), old)
        link = self.tmp / "alias"
        link.symlink_to(self.out)
        (status / "status.json").unlink()
        (status / "status.json").symlink_to(self.out / "status.json")
        for target in (self.out, link, status, self.out / "nested"):
            result = self.invoke(args, BHP_STATUS_DIR=str(target), BH_REPO_ROOT=str(self.tmp / "absent"))
            self.assertEqual(result.returncode, 2)
            self.assertEqual((self.out / "status.json").read_text(), old)
            self.assertTrue((status / "status.json").is_symlink())
            self.assertFalse((self.out / "nested").exists())

    def test_missing_launcher_python_reports_only_to_a_separate_directory(self):
        # Run a spooled job with shell tools but no Python launcher.
        shell = self.tmp / "shell"
        shell.mkdir()
        for name in ("bash", "date", "hostname", "mkdir", "mv", "readlink", "sort"):
            (shell / name).symlink_to(shutil.which(name))
        spool = shutil.copy(self.harness.repo / "slurm/sbatch_rollout.sh", self.tmp / "spool")
        status = self.tmp / "reports"
        previous = '{"exit_code":0}'
        sentinel = _write(status / "status.json", previous)
        owned = _write(self.out / "status.json", previous)

        def run(target, *args):
            env = dict(self.env, PATH=str(shell), SLURM_JOB_ID="123", OUT_DIR=str(self.out),
                       BHP_STATUS_DIR=str(target), BHP_DRY_RUN="1")
            result = subprocess.run(["bash", spool, *args], cwd=self.tmp, env=env, text=True,
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stderr)

        run(status, "--dry-run")
        self.assertEqual(sentinel.read_text(), previous)
        run(status)
        self.assertEqual(self.status(status)["exit_code"], 2)
        self.assertEqual(self.status(status)["slurm_job_id"], "123")
        self.assertTrue(self.status(status)["dry_run"])
        link = self.tmp / "link"
        link.symlink_to(self.out)
        sentinel.unlink()
        sentinel.symlink_to(owned)
        for target in (status, self.out, self.out / "sub", link / "sub"):
            run(target)
        self.assertTrue(sentinel.is_symlink())
        self.assertEqual(owned.read_text(), previous)
        self.assertFalse((self.out / "sub").exists())

    def test_invalid_output_link_does_not_block_external_status(self):
        status = self.tmp / "reports"
        missing = self.tmp / "missing"
        for target in (self.out, missing):
            self.out.symlink_to(target)
            for batch in (False, True):
                with self.subTest(target=target, batch=batch):
                    _write(status / "status.json", '{"exit_code":0}')
                    result = self.invoke(["--policy", "act", *self.args], batch=batch, BHP_STATUS_DIR=str(status))
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(self.status(status)["exit_code"], result.returncode)
                    self.assertTrue(self.out.is_symlink())
                    self.assertFalse(missing.exists())
                    self.assertFalse(self.record.exists())
            self.out.unlink()
        target = self.out / ".." / "other"
        result = self.invoke(["--policy", "act", *self.args], BHP_STATUS_DIR=str(target), POLICY_HZ="-1")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.status(self.tmp / "other")["exit_code"], 2)
        self.assertFalse(self.out.exists())

    def test_resume_setup_failure_updates_only_an_accepted_run(self):
        previous = '{"exit_code":0}'
        status = _write(self.out / "status.json", previous)
        args = ["--policy", "act", *self.args, "--resume"]
        _write(self.out / "metrics.json", "{}")
        trial = self.out / "trials/trial_0000/trial.json"
        _write(trial, json.dumps({"provenance": {"checkpoint": str(self.harness.checkpoint / "pretrained_model")}}))
        failed = dict(EVAL_PYTHON=str(self.tmp / "missing"))
        for flags in (["--dry-run"], []):
            result = self.invoke([*args, *flags], **failed)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(self.status(self.out)["exit_code"], 0 if flags else 2)
        status.write_text(previous)
        parallel = ["--policy", "act", *self.run_args, "--n-tries", "2", "--resume"]
        for overrides in ({}, failed):
            result = self.invoke([*parallel, "--workers", "2"], **overrides)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(status.read_text(), previous)
        trial.write_text('{"provenance":{"checkpoint":"wrong"}}')
        for target in ("", str(self.out / "nested")):
            result = self.invoke(args, BHP_STATUS_DIR=target, **failed)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(status.read_text(), previous)
            self.assertFalse((self.out / "nested").exists())
        self.assertFalse(self.record.exists())

    def test_log_is_fresh_until_resume_and_does_not_follow_links(self):
        args = ["--policy", "act", *self.args]
        log = self.out / "rollout.log"
        result = self.invoke(args, batch=True, BHP_DRY_RUN="1")
        self.assertIn("no rollout started", log.read_text())
        result = self.invoke(args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("no rollout started", log.read_text())
        log.unlink()
        target = _write(self.tmp / "private", "keep")
        log.symlink_to(target)
        self.assertEqual(self.invoke(args).returncode, 2)
        self.assertEqual(target.read_text(), "keep")

    def test_rollout_reuses_training_and_renderer_environments(self):
        root = self.tmp / "custom conda"
        hook = _write(root / "etc/profile.d/conda.sh", """
conda() {
    export CONDA_PREFIX="$CONDA_BASE/envs/$2"
    export PATH="$CONDA_PREFIX/bin:$PATH"
}
""")
        self.env.update(CONDA_BASE=str(root), CONDA_SH=str(hook), EVAL_PYTHON="", ISAAC_PYTHON="")
        paths = {}
        for name in ("bh_policy", "bh", "bh_eval", "bh_render", "teleop"):
            paths[name] = root / "envs" / name / "bin/python"
            paths[name].parent.mkdir(parents=True)
            paths[name].symlink_to(sys.executable)

        def check(batch, evaluator, renderer, **variables):
            result = self.invoke(["--dry-run", "--policy", "act", *self.args], batch=batch, **variables)
            self.assertEqual(result.returncode, 0, result.stderr)
            cmd = shlex.split(result.stdout.split("COMMAND=")[1].splitlines()[0])
            self.assertEqual(cmd[0], str(evaluator))
            self.assertEqual(cmd[cmd.index("--isaac-python") + 1], str(renderer))

        for batch in (False, True):
            with self.subTest(batch=batch):
                default = paths["bh_policy"] if batch else sys.executable
                check(batch, default, paths["bh"])
                check(batch, default, paths["teleop"], BH_CONDA_ENV="teleop")
                isolated = dict(EVAL_CONDA_ENV="bh_eval", ISAAC_CONDA_ENV="bh_render", BH_CONDA_ENV="teleop")
                check(batch, paths["bh_eval"], paths["bh_render"], **isolated)
                check(batch, sys.executable, sys.executable, EVAL_PYTHON=sys.executable,
                      ISAAC_PYTHON=sys.executable, **isolated)
        for env in ({"CONDA_BASE": str(root)}, {"CONDA_SH": str(hook)}, {"CONDA_EXE": str(root / "bin/conda")}):
            with self.subTest(env=env):
                variables = dict(CONDA_BASE="", CONDA_SH="", EVAL_PYTHON=sys.executable) | env
                check(True, sys.executable, paths["bh"], **variables)
        self.assertFalse(self.out.exists())

    def test_rollout_uses_special_policy_python_on_both_launch_paths(self):
        root = self.tmp / "conda"
        interpreter = {"gr00t": root / "envs/gr00t/bin/python", "psi0": self.tmp / "Psi0/.venv/bin/python"}
        for path in interpreter.values():
            path.parent.mkdir(parents=True)
            path.symlink_to(sys.executable)
        self.env.update(EVAL_PYTHON="", CONDA_SH="", CONDA_EXE=str(root / "bin/conda"))
        checkpoint = self.tmp / "model"
        for file in ("config.json", "processor_config.json", "statistics.json", "embodiment_id.json",
                     "model.safetensors", "argv.txt", "run_config.json"):
            _write(checkpoint / file, "{}")
        (checkpoint / "checkpoints/ckpt_1").mkdir(parents=True)
        for name, python in interpreter.items():
            args = ["--dry-run", "--policy", name, "--checkpoint", str(checkpoint), *self.args[2:]]
            key = name.upper() + "_PYTHON"
            for batch in (False, True):
                with self.subTest(name=name, batch=batch):
                    for env, expected in (({}, python), ({key: sys.executable}, sys.executable),
                                          ({key: "missing", "EVAL_PYTHON": sys.executable}, sys.executable)):
                        result = self.invoke(args, batch=batch, **env)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertNotIn("CONDA_ENV=bh_eval", result.stdout)
                        cmd = shlex.split(result.stdout.split("COMMAND=")[1].splitlines()[0])
                        self.assertEqual(cmd[0], str(expected))
            python.unlink()
            result = self.invoke(args)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn(key, result.stderr)
            self.assertNotIn("COMMAND=", result.stdout)

    def test_psi0_requires_a_numeric_step(self):
        run = self.tmp / "run"
        for name in ("argv.txt", "run_config.json"):
            _write(run / name, "{}")
        for name in ("ckpt_", "ckpt_abc"):
            model = run / "checkpoints" / name
            model.mkdir(parents=True)
            result = self.invoke(["--policy", "psi0", "--checkpoint", str(model),
                                  *self.args[2:], "--dry-run"])
            self.assertEqual(result.returncode, 2)
            self.assertIn("ckpt_", result.stderr)

    def test_resume_keeps_checkpoint_alias_and_rejects_incomplete_identity(self):
        alias = self.tmp / "model alias"
        alias.symlink_to(self.harness.checkpoint)
        checkpoint = str(alias / "pretrained_model")
        record = self.out / "trials/trial_0000/trial.json"
        args = ["--policy", "act", "--checkpoint", str(alias), *self.args[2:], "--resume"]
        _write(self.out / "metrics.json", "{}")
        _write(record, '{"provenance":{}}')
        result = self.invoke(args)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.record.exists())
        _write(record, json.dumps({"provenance": {"checkpoint": checkpoint}}))
        result = self.invoke(args)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(self.record.read_text())["argv"]
        self.assertEqual(argv[argv.index("--checkpoint") + 1], checkpoint)
        self.assertEqual(json.loads((self.out / "resume_requested.json").read_text())["--checkpoint"], checkpoint)

        _write(self.out / "metrics.json", '{"config":{"checkpoint":"/different/model"}}')
        self.record.unlink()
        self.assertEqual(self.invoke(args).returncode, 2)
        self.assertFalse(self.record.exists())

    def test_interrupted_first_trial_needs_matching_provenance(self):
        args = ["--policy", "act", *self.args]
        trial = self.out / "trials/trial_0000/trial.json"
        trial.parent.mkdir(parents=True)
        for flags in ([], ["--resume"]):
            result = self.invoke([*args, *flags])
            self.assertEqual(result.returncode, 2)
            self.assertIn("new OUT_DIR", result.stderr)
            self.assertNotIn("or RESUME=1", result.stderr)
        provenance = dict(checkpoint=str(self.harness.checkpoint / "pretrained_model"), task="make_coffee",
                          trial_index=0, seed=7, args=dict(n_tries=1, seed=7), renderer="isaac", max_ticks=39000)
        for change in (dict(seed=8), dict(task="other"), dict(body_control="joint"),
                       dict(bhddl_problem=1), dict(renderer="mujoco"), {}):
            trial.write_text(json.dumps(dict(error="crash", provenance={**provenance, **change})))
            result = self.invoke([*args, "--resume"])
            self.assertEqual(result.returncode, 2 if change else 0, result.stderr)
            self.assertEqual(self.record.exists(), not change)

    def test_dreamzero_checks_base_before_output_and_ignores_old_ready_file(self):
        self.env["DREAMZERO_SERVER_DEVICE"] = "cuda:1"
        checkpoint = self.tmp / "model"
        for name in ("config.json", "experiment_cfg/metadata.json", "model.safetensors"):
            _write(checkpoint / name, "{}")
        conf = _write(checkpoint / "experiment_cfg/conf.yaml", "save_lora_only: true")
        args = ["--policy", "dreamzero", "--checkpoint", str(checkpoint), *self.args[2:]]
        with self.subTest("missing base"):
            result = self.invoke(args, DREAMZERO_PYTHON=sys.executable)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("DREAMZERO_BASE_PATH", result.stderr)
            self.assertFalse(self.out.exists())
        conf.write_text("{}")
        model = _write(self.tmp / "dz", f"#!{sys.executable}\n" + """
import sys, signal
from pathlib import Path
if sys.argv[1] == '-':
    sys.argv.pop(0)
    exec(sys.stdin.read())
else:
    Path(sys.argv[sys.argv.index('--ready-file')+1]).touch()
    signal.pause()
""", executable=True)
        with self.subTest("empty prompt"):
            result = self.invoke(args, DREAMZERO_PYTHON=str(model))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("dreamzero_prompt", self.status(self.out))
        stale = _write(self.out / "dreamzero-server.ready", "unrelated")
        for resume in (False, True):
            with self.subTest(resume=resume):
                if resume:
                    _write(self.out / "metrics.json", "{}")
                    (self.out / "trials").mkdir()
                    stale.rename(self.tmp / "keep")
                    stale.symlink_to(self.tmp / "keep")
                result = self.invoke(args, DREAMZERO_PYTHON=str(model), RESUME=str(int(resume)))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(stale.is_symlink(), resume)
                self.assertEqual(stale.read_text(), "unrelated")
