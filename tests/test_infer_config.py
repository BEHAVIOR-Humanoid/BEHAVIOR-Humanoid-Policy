from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from unittest.mock import patch

from behavior_humanoid_policy.policy import _inference
from shell_harness import HarnessTestCase, REPO_ROOT


class InferConfigTest(HarnessTestCase):
    def setUp(self):
        super().setUp()
        h = self.harness
        shutil.copytree(REPO_ROOT / "slurm", h.repo / "slurm")
        self.config = self.tmp / "rollout settings.yaml"
        self.out = self.tmp / "run output"
        self.env = h.env(BH_REPO_ROOT=str(h.bh_repo), EVAL_PYTHON=str(h.bin / "python"),
                         ISAAC_PYTHON=sys.executable, PYTHONPATH=str(h.repo / "src"),
                         BHP_STATUS_DIR=str(self.tmp / "reports"), PYTHONDONTWRITEBYTECODE="1")
        self.env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + self.env["PATH"]
        self.args = ["--policy", "act", "--checkpoint", str(h.checkpoint), "--activity", "make_coffee",
                     "--out", str(self.out), "--dry-run"]

    def invoke(self, *flags, script=None, **env):
        cmd = (["bash", str(self.harness.repo / "slurm" / script)] if script else
               [sys.executable, "-m", "behavior_humanoid_policy.infer"])
        result = subprocess.run([*cmd, *self.args, *flags], cwd=self.tmp, env={**self.env, **env},
                                text=True, capture_output=True, timeout=15)
        for path in (self.out, self.tmp / "reports", self.tmp / "cache", self.harness.args_file):
            self.assertFalse(path.exists(), path)
        return result

    def test_precedence_and_evaluator_tokens(self):
        self.config.write_text("renderer: isaac\nn_tries: 3\nseed: 7\nactivity: test_from_yaml\n"
                               "video: false\nvideo_fps: 29\nworkers: 2\ndevice: cuda:1\nrender_backend: osmesa\n")
        tokens = ["--camera", "two words", "$HOME", "*", "", "--config", "evaluator.yaml"]
        for script in (None, "sbatch_rollout.sh"):
            with self.subTest(script=script):
                result = self.invoke("--seed", "-2", "--config", str(self.config), "--device", "cpu",
                                     "--", *tokens, script=script, N_TRIES="1", VIDEO="1", VIDEO_FPS="17")
                self.assertEqual(result.returncode, 0, result.stderr)
                cmd = shlex.split(result.stdout.split("COMMAND=")[1].splitlines()[0])
                self.assertIn(str(self.harness.repo / "scripts/policy_eval_isaac.py"), cmd)
                self.assertEqual(cmd[cmd.index("--policy-shim") + 1], "behavior_humanoid_policy.rollout.lerobot_eval")
                self.assertIn("MUJOCO_GL=osmesa\n", result.stdout)
                for key, value in {"--n-tries": "3", "--seed": "-2", "--bhddl-activity": "make_coffee", "--workers": "2",
                                   "--device": "cpu", "--video-fps": "29", "--max-ticks": "39000"}.items():
                    self.assertEqual(cmd[cmd.index(key) + 1], value)
                self.assertNotIn("--policy-hz", cmd)
                self.assertNotIn("--renderer", cmd)
                self.assertIn("--no-video", cmd)
                self.assertEqual(cmd[-len(tokens):], tokens)

    def test_deployment_without_site_packages(self):
        code = """from behavior_humanoid_policy.policy import _inference
import json
print(json.dumps(_inference.deploy_defaults()))
"""
        result = subprocess.run([sys.executable, "-S", "-c", code], cwd=self.tmp,
                                env=self.env, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {
            "renderer": "isaac", "seed": 0, "n_tries": 20, "policies": {
                "pi05": {"action_steps": 25}, "gr00t": {"action_steps": 20},
                "psi0": {"inference_steps": 10}, "xr1": {"action_steps": 30},
                "dreamzero": {"action_steps": 16},
            },
        })

    def test_checkpoint_caps_default_but_not_explicit_action_steps(self):
        for name, settings in _inference.STEP_OPTIONS.items():
            for key, variable in settings.items():
                with self.subTest(name=name, key=key):
                    self.assertEqual(_inference.rollout_steps(name, 5, key=key, env={variable: "3"}), 3)
                    for invalid in ("0", "6", "2.5"):
                        with self.assertRaisesRegex(ValueError, variable):
                            _inference.rollout_steps(name, 5, key=key, env={variable: invalid})
        for name in ("pi05", "dreamzero", "gr00t", "xr1"):
            self.assertEqual(_inference.rollout_steps(name, 5, env={}), 5)
        self.assertEqual(_inference.rollout_steps("psi0", key="inference_steps", env={}), 10)

    def test_edited_deployment_and_invalid_fields(self):
        path = self.tmp / "deploy.yml"
        shared = "renderer: isaac\nseed: 0\nn_tries: 20\n"
        with patch.object(_inference, "files", return_value=self.tmp):
            path.write_text(shared + "policies: {pi05: {action_steps: 7}}")
            self.assertEqual(_inference.rollout_steps("pi05", 30, env={}), 7)
            path.write_text("renderer: mujoco\nseed: 0\nn_tries: 20\npolicies: {}")
            with self.assertRaises(ValueError):
                _inference.deploy_defaults()
            for yaml in ("policy_hz: 50", "policies: {pi05: {action_steps: false}}",
                         "policies: {pi05: {policy_hz: 50}}", "policies: {act: {inference_steps: 5}}",
                         "policies: {pi05: {action_steps: 2, action_steps: 3}}"):
                path.write_text(shared + yaml)
                with self.assertRaises(ValueError):
                    _inference.deploy_defaults()

    def test_step_options_and_task_in_local_and_slurm(self):
        config = ("policies: {pi05: {action_steps: 7, inference_steps: 4}}\n"
                  "activity: make_coffee\nseed: 7\nn_tries: 3\n")
        self.args[1] = "pi05"
        del self.args[4:6]
        (self.harness.checkpoint / "pretrained_model/config.json").write_text('{"type": "pi05"}')
        for script in (None, "sbatch_rollout.sh"):
            for overrides, action, denoise in (("", 7, 4), ("action_steps: 2\ninference_steps: 5", 2, 5)):
                with self.subTest(script=script, overrides=overrides):
                    self.config.write_text(config + overrides)
                    result = self.invoke("--config", str(self.config), script=script,
                                         PI05_N_ACTION_STEPS="9", PI05_INFERENCE_STEPS="12")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"PI05_N_ACTION_STEPS={action}\n", result.stdout)
                    self.assertIn(f"PI05_INFERENCE_STEPS={denoise}\n", result.stdout)
                    self.assertIn("ACTIVITY=make_coffee\n", result.stdout)
                    self.assertIn("RENDERER=isaac\n", result.stdout)
                    self.assertNotIn("--policy-hz", result.stdout)

    def test_hz_cannot_be_overridden(self):
        self.config.write_text("policy_hz: 25\n")
        for script in (None, "sbatch_rollout.sh"):
            for args, env in [
                (["--policy-hz", "25"], {}), (["--config", str(self.config)], {}),
                (["--", "--policy-hz=25"], {}), ([], {"POLICY_HZ": "50"}),
                ([], {"BHP_EXTRA_ARGV": '["--policy-hz", "25"]'}), ([], {"EXTRA_ARGS": "--policy-hz=25"}),
            ]:
                with self.subTest(script=script, flags=args, env=env):
                    result = self.invoke(*args, script=script, **env)
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertNotIn("COMMAND=", result.stdout)

    def test_steps_must_match_policy(self):
        for text in ("inference_steps: 1", "action_steps: 0", "action_steps: -3"):
            self.config.write_text(text)
            self.assertEqual(self.invoke("--config", str(self.config)).returncode, 2)
        self.config.write_text("action_steps: 7\n")
        result = self.invoke("--config", str(self.config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ACT_N_ACTION_STEPS=7", result.stdout)

    def test_omitted_wrist_and_explicit_boolean_overrides(self):
        self.config.write_text("video: true\n")
        result = self.invoke("--config", str(self.config), "--no-video", BHP_ROLLOUT_WRIST="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--wrist", result.stdout)
        self.assertIn("--no-video", result.stdout)
        self.config.write_text("wrist: false\n")
        result = self.invoke("--config", str(self.config), BHP_ROLLOUT_WRIST="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--wrist", result.stdout)

    def test_renderer_flags_and_incompatible_settings_are_rejected_before_launch(self):
        self.config.write_text("renderer: mujoco\n")
        for script in (None, "sbatch_rollout.sh"):
            for flags, env in ((["--renderer", "isaac"], {}), (["--renderer=mujoco"], {}),
                               ([], {"RENDERER": "mujoco"}), (["--config", str(self.config)], {})):
                with self.subTest(script=script, flags=flags, env=env):
                    result = self.invoke(*flags, script=script, **env)
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn("renderer", result.stderr.lower())
                    self.assertNotIn("COMMAND=", result.stdout)

    def test_custom_settings_cannot_change_the_selected_action_or_camera_contract(self):
        for selector, text in (("--controller", "body_control: sonic"), ("--controller", "wrist: false"),
                               ("--policy", "body_control: joint"), ("--policy", "wrist: false")):
            with self.subTest(selector=selector, setting=text):
                self.args[:2] = [selector, "example:load"]
                self.config.write_text(text)
                result = self.invoke("--config", str(self.config))
                self.assertEqual(result.returncode, 2)
                self.assertIn("custom", result.stderr)

    def test_only_reads_an_explicit_file(self):
        (self.tmp / "rollout.yaml").write_text("unknown_key: 1\n")
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.invoke("--config", str(self.config))
        self.assertEqual(result.returncode, 2)
        self.assertIn(str(self.config), result.stderr)

    def test_rejects_invalid_or_unsafe_settings(self):
        for text in (
            "[]", "seed: 1\nseed: 2", "n_try: 2", "n_tries: true", "seed: '1'", "video: 0",
            "wrist: null", "policy_hz: [50]", "renderer: unknown", "max_ticks: 0", "device: --help",
            "!!python/tuple [1]", "seed: [", "video: !!bool typo",
            "seed: !!int ''", "seed: !!timestamp nope",
            "embodiment: unknown", "render_backend: bad", "video_fps: 0", "body_control: joint",
            "controller: mypkg:load", "resume: true", "dry_run: false", "eval_python: python", "out: /tmp", "policy: act",
            "extra_args: --seed", "env: {HF_TOKEN: hidden}",
        ):
            with self.subTest(text=text):
                self.config.write_text(text)
                result = self.invoke("--config", str(self.config))
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertNotIn("Traceback", result.stderr)
