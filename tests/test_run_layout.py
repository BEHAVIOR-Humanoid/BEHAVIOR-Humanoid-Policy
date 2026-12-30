import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from behavior_humanoid_policy.checkpoint.run_layout import (
    check_resume_identity, check_rollout_dir, custom_identity, rollout_directory, rollout_root_name, run_directory)


class RunLayoutTests(unittest.TestCase):
    def test_custom_identity_defaults_to_50_hz_and_reads_rates_only_for_sonic(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            env = dict(BHP_CUSTOM_FACTORY="absent.module:build", BODY_CONTROL="joint")
            self.assertIsNone(custom_identity(ckpt, env))
            env["POLICY_BACKEND"] = "custom"
            joint = custom_identity(ckpt, env)
            self.assertEqual((joint["space"], joint["hz"]), ("joint", 50))
            env["BODY_CONTROL"] = "sonic"
            for handle in (None, ckpt / "new", ckpt):
                self.assertEqual(custom_identity(handle, env), {**joint, "space": "sonic"})
            rate = ckpt / "dataset_fps.json"
            for fps in (0, -1, 51, True, "10", None, float("nan"), float("inf")):
                with self.subTest(fps=fps), self.assertRaisesRegex(ValueError, "fps"):
                    rate.write_text(json.dumps({"fps": fps}))
                    custom_identity(ckpt, env)
            rate.write_text('{"fps": 12.5}')
            self.assertEqual(custom_identity(ckpt, env), {**joint, "space": "sonic", "hz": 12.5})

    def test_resume_checks_the_whole_custom_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            trial = out / "trials/trial_0000/trial.json"
            trial.parent.mkdir(parents=True)
            env = dict(POLICY_BACKEND="custom", BHP_CUSTOM_FACTORY="absent:build", BODY_CONTROL="joint")
            ident = custom_identity(out, env)
            trial.write_text(json.dumps({"provenance": {"checkpoint": tmp, "body_control": "joint",
                                                        "custom": ident}}))
            self.assertEqual(check_resume_identity(out, out, "joint", custom=ident), out)
            for field in ("factory", "space", "hz", "version", "cameras"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "custom"):
                    check_resume_identity(out, out, "joint", custom={**ident, field: None})
            with self.assertRaisesRegex(ValueError, "custom"):
                check_resume_identity(out, out, "joint")

    def test_resume_rejects_local_hold_only_for_remote_joint_warmup(self):
        remote = "behavior_humanoid_policy.serving.remote:load"
        out = Path("/run")
        trial = out / "trials/trial_0000/trial.json"
        for factory, space, ticks, compatible in (
            (remote, "joint", "", False),
            (remote, "joint", "1", False),
            (remote, "joint", "0", True),
            (remote, "sonic", "1", True),
            ("other.serving.remote:load", "joint", "1", True),
        ):
            with self.subTest(factory=factory, space=space, ticks=ticks):
                env = dict(POLICY_BACKEND="custom", BHP_CUSTOM_FACTORY=factory, BODY_CONTROL=space,
                           BHP_SETTLE_TICKS=ticks)
                old = {"factory": factory, "space": space, "version": 1, "hz": 50,
                       "cameras": ["left", "wrist_left", "wrist_right"]}
                trials = {trial: {"checkpoint": str(out), "body_control": space, "custom": old}}
                current = custom_identity(None, env)
                if compatible:
                    self.assertEqual(check_resume_identity(out, out, space, custom=current, trials=trials), out)
                else:
                    with self.assertRaises(ValueError):
                        check_resume_identity(out, out, space, custom=current, trials=trials)

    def test_standard_checkpoints_infer_run_id(self):
        for suffix in ('checkpoint-6000', 'checkpoints/006000/pretrained_model', 'checkpoints/ckpt_6000'):
            self.assertEqual(rollout_directory('/runs/task__xr1__stamp/train/'+suffix, runs_root='/runs'),
                             Path('/runs/task__xr1__stamp/rollout/6000'))

    def test_legacy_requires_explicit_identity_but_outputs_under_runs(self):
        checkpoint = '/old/campaign/task/train/checkpoint-6000'
        with self.assertRaisesRegex(ValueError, 'set RUN_ID'):
            rollout_directory(checkpoint)
        self.assertEqual(rollout_directory(checkpoint, 'task__xr1__import-123', '/runs'),
                         Path('/runs/task__xr1__import-123/rollout/6000'))
        for bad in ('../elsewhere', 'x/y', '', '/abs'):
            with self.assertRaises(ValueError):
                run_directory(bad)

    def test_each_problem_has_its_own_rollout_tree(self):
        self.assertEqual([rollout_root_name(p) for p in (0, 1, 2)], ['rollout', 'rollout_problem1', 'rollout_problem2'])
        with self.assertRaises(ValueError):
            rollout_root_name(-1)
        checkpoint = '/runs/task__xr1__stamp/train/checkpoint-6000'
        self.assertEqual(rollout_directory(checkpoint, runs_root='/runs', problem=0),
                         rollout_directory(checkpoint, runs_root='/runs'))
        self.assertEqual(rollout_directory(checkpoint, runs_root='/runs', problem=1),
                         Path('/runs/task__xr1__stamp/rollout_problem1/6000'))
        # An explicit OUT_DIR of another problem's tree is refused.
        check_rollout_dir('/out/run/rollout_problem1/52k_bh9e8a613/tap_beer', 1)
        check_rollout_dir('/scratch/custom/tap_beer', 1)
        check_rollout_dir('/out/run/rollout/52k/tap_beer', 0)
        for out, problem in (('/out/run/rollout/52k/tap_beer', 1), ('/out/run/rollout_problem2/52k', 1),
                             ('/out/run/rollout_problem1/52k', 0)):
            with self.subTest(out=out, problem=problem):
                with self.assertRaisesRegex(ValueError, 'is under a rollout'):
                    check_rollout_dir(out, problem)
        # The launcher's command line: the default directory of a problem, and the check.
        script = Path(__file__).resolve().parents[1] / 'src/behavior_humanoid_policy/checkpoint/run_layout.py'
        run = lambda *args: subprocess.run(['python3', str(script), *args], capture_output=True, text=True)
        printed = run('--checkpoint', checkpoint, '--runs-root', '/runs', '--bhddl-problem', '1')
        self.assertEqual(printed.stdout.strip(), '/runs/task__xr1__stamp/rollout_problem1/6000')
        self.assertEqual(run('--checkpoint', checkpoint, '--runs-root', '/runs').stdout.strip(),
                         '/runs/task__xr1__stamp/rollout/6000')
        refused = run('--check-out-dir', '/out/run/rollout/52k', '--bhddl-problem', '1')
        self.assertEqual(refused.returncode, 2)
        self.assertIn('rollouts go under rollout_problem1/', refused.stderr)
        self.assertEqual(run('--check-out-dir', '/out/run/rollout_problem1/52k', '--bhddl-problem', '1').returncode, 0)

    def test_a_directory_is_refused_by_the_problem_its_records_ran(self):
        from behavior_humanoid_policy.checkpoint.run_layout import check_recorded_problem, recorded_problems
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            check_recorded_problem(out, 0)
            check_recorded_problem(out, 1)  # empty: anything goes
            trial = out / 'trials' / 'trial_0000' / 'trial.json'
            trial.parent.mkdir(parents=True)
            trial.write_text(json.dumps({'provenance': {}}))  # before the problem was recorded: 0
            (out / 'status.json').write_text(json.dumps({'kind': 'rollout'}))
            self.assertEqual(set(recorded_problems(out).values()), {0})
            check_recorded_problem(out, 0)
            with self.assertRaisesRegex(ValueError, 'holds a rollout of BHDDL problem 0 .* runs problem 1'):
                check_recorded_problem(out, 1)
            for name, data in (('workers/0010/trials/trial_0010/trial.json', {'provenance': {'bhddl_problem': 1}}),
                               ('metrics.json', {'config': {'bhddl_problem': 1}})):
                with self.subTest(name=name):
                    shutil.rmtree(out); out.mkdir()
                    path = out / name; path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(data))
                    check_recorded_problem(out, 1)
                    with self.assertRaisesRegex(ValueError, 'problem 1 .* runs problem 0'):
                        check_recorded_problem(out, 0)

    def test_runs_root_has_no_cluster_default(self):
        with self.assertRaisesRegex(ValueError, 'RUNS_ROOT is required'):
            run_directory('task__xr1__stamp')
        with self.assertRaisesRegex(ValueError, 'set RUN_ID'):
            rollout_directory('/runs/task__xr1__stamp/train/checkpoint-6000')

    def test_implicit_output_cannot_overwrite_existing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(__file__).resolve().parents[1]
            output = Path(tmp)/'run/rollout/6000'
            output.mkdir(parents=True)
            (output/'metrics.json').write_text('{}')
            env = {**os.environ, 'BHP_REPO_ROOT': str(repo), 'BH_REPO_ROOT': '/unused',
                   'CHECKPOINT': '/legacy/train/checkpoint-6000', 'ACTIVITY': 'task',
                   'RUN_ID': 'run', 'RUNS_ROOT': tmp, 'BHP_DRY_RUN': '1'}
            for key in ('OUT_DIR', 'BHP_STATUS_DIR', 'BHP_ISOLATED_RUNTIME'):
                env.pop(key, None)
            result = subprocess.run(['bash', str(repo/'slurm/sbatch_rollout.sh')], env=env,
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('already contains files', result.stderr)
            self.assertEqual((output/'metrics.json').read_text(), '{}')


if __name__ == '__main__':
    unittest.main()
