from shell_harness import HarnessTestCase


class ParallelLauncherTest(HarnessTestCase):
    def test_parallel_command_keeps_twenty_trials(self):
        out = self.tmp / 'out' / 'parallel'
        result = self.harness.run('slurm/sbatch_rollout.sh', **self.rollout_env(out, N_TRIES='20', ROLLOUT_WORKERS='2'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = self.harness.recorded_argv()
        self.assertTrue(argv[0].endswith('/scripts/parallel_rollout.py'))
        self.assertEqual(argv[argv.index('--workers') + 1], '2')
        self.assertEqual(argv[argv.index('--n-tries') + 1], '20')
        self.assertEqual(self.status(out)['parallel_workers'], 2)
