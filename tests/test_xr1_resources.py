from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from behavior_humanoid_policy.policy.xr1.resources import ResourceReport, cuda_oom
from behavior_humanoid_policy.policy.xr1.trainer import parse_args



class ResourceTests(unittest.TestCase):
    def test_xr1_trainer_report_keeps_the_longest_micro_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = ResourceReport(tmp, {"num_gpus": 4, "max_length": 20000})
            for count in (14000, 16500, 15000):
                report.tokens(count)
            report.flush()
            saved = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(saved["peak_micro_batch_tokens"], 16500)

    def test_model_initialization_keeps_resource_report_separate_from_weight_report(self):
        # Execute the real nested Runner class without importing the GPU stack.
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        import behavior_humanoid_policy.policy.xr1.trainer as training
        tree = ast.parse(Path(training.__file__).read_text())
        runner = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == 'Runner')
        code = compile(ast.Module(body=[runner], type_ignores=[]), training.__file__, 'exec')
        for reporting in (False, True):
            for resume in (False, True):
                with tempfile.TemporaryDirectory() as directory:
                    report = Mock() if reporting else None
                    loader = Mock(return_value={'loaded': 42})
                    freezer = Mock(return_value={'trainable_parameters': 42})
                    namespace = dict(BaseRunner=object, MIMODEL=SimpleNamespace(build=lambda _: object()),
                        report=report, load_pretrained=loader, resume=resume, home=Path(directory),
                        freeze_backbones=freezer,
                        recipe=SimpleNamespace(freeze_language_backbone=True, freeze_vision_encoder=True),
                        output=Path(directory), os=__import__('os'), json=json, torch=object())
                    exec(code, namespace)
                    instance = namespace['Runner'](); instance._model = {}
                    instance.configure_model()
                    self.assertEqual(loader.call_count, 0 if resume else 1)
                    freezer.assert_called_once_with(instance.model,
                        freeze_language_backbone=True, freeze_vision_encoder=True)
                    instance.configure_model()
                    self.assertEqual(freezer.call_count, 1)
                    if reporting:
                        self.assertEqual(report.torch_sample.call_count, 2)

    def test_stop_limit_does_not_change_optimizer_schedule(self):
        args, recipe = parse_args(['--dataset', '/data', '--output', '/out', '--job_name', 'test',
                                  '--steps', '6000', '--stop_after_steps', '50'])
        self.assertEqual(recipe.steps, 6000)
        self.assertEqual(args.stop_after_steps, 50)
        self.assertIsNone(args.resource_report_dir)

    def test_warmup_trainer_keeps_adam_on_the_gpu_and_reporting_callbacks(self):
        # Exercise the merged Trainer call without loading any CUDA dependencies.
        import ast
        from types import SimpleNamespace
        import behavior_humanoid_policy.policy.xr1.trainer as training
        args, recipe = parse_args(['--dataset', '/data', '--output', '/out', '--job_name', 'test',
                                  '--steps', '6000', '--stop_after_steps', '50'])
        optimizer, strategy = training.optimization_config(recipe)
        tree = ast.parse(Path(training.__file__).read_text())
        call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == 'Trainer')
        callbacks = [object(), object()]
        kwargs = eval(compile(ast.Expression(call), training.__file__, 'eval'), dict(
            L=SimpleNamespace(Trainer=lambda **kw: kw), DeepSpeedStrategy=lambda **kw: kw,
            strategy_kwargs=strategy, recipe=recipe, args=args, callbacks=callbacks,
            logger=False, output=Path('/out'),
        ))
        self.assertEqual(kwargs['max_steps'], 50)
        self.assertEqual(recipe.steps, 6000)
        self.assertFalse(kwargs['strategy']['offload_optimizer'])
        self.assertIs(kwargs['callbacks'], callbacks)
        self.assertEqual(optimizer['type'], 'deepspeed.ops.adam.FusedAdam')
        # --offload_optimizer true restores the L40S campaign's CPU Adam.
        _, offloaded = parse_args(['--dataset', '/data', '--output', '/out', '--job_name', 'test',
                                   '--offload_optimizer', 'true'])
        optimizer, strategy = training.optimization_config(offloaded)
        self.assertTrue(strategy['offload_optimizer'])
        self.assertEqual(optimizer['type'], 'deepspeed.ops.adam.DeepSpeedCPUAdam')
        self.assertEqual(optimizer['params'], {'lr': 1.0, 'betas': [0.9, 0.95], 'weight_decay': 0.1, 'eps': 1e-8})

    def test_oom_is_not_a_generic_training_failure(self):
        self.assertTrue(cuda_oom(RuntimeError('CUDA out of memory. Tried to allocate')))
        for text in ['CPU out of memory', 'No module named flash_attn', 'NaN loss', 'killed by signal 9']:
            self.assertFalse(cuda_oom(RuntimeError(text)))

    def test_sample_only_allocated_gpu_and_preserve_peak(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ', {'SLURM_JOB_GPUS': '3'}):
            report = ResourceReport(directory, dict(num_gpus=1, effective_batch=32, steps=6000))
            with patch('behavior_humanoid_policy.policy.xr1.resources.subprocess.run', return_value=SimpleNamespace(stdout='GPU-abc, H200, 140000, 60000, 92')) as run:
                report.sample()
            self.assertEqual(run.call_args.args[0][2], '3')
            self.assertEqual(report.summary['peak_gpu_used_bytes'], 60000*1024**2)
            report.loss(1.5)
            with self.assertRaises(FloatingPointError): report.loss(float('nan'))
            report.flush()
            self.assertEqual(json.loads((Path(directory)/'summary.json').read_text())['loss_count'], 1)
            self.assertFalse(list(Path(directory).glob('*.tmp')))

    def test_lifetime_torch_peaks_survive_phase_changes(self):
        from types import SimpleNamespace
        cuda = SimpleNamespace(is_initialized=lambda: True, max_memory_allocated=lambda: 80, max_memory_reserved=lambda: 100)
        with tempfile.TemporaryDirectory() as directory:
            report = ResourceReport(directory, dict(num_gpus=1, effective_batch=32, steps=6000))
            report.torch_sample('backward', SimpleNamespace(cuda=cuda))
            cuda.max_memory_allocated=lambda: 40
            report.torch_sample('save', SimpleNamespace(cuda=cuda))
            self.assertEqual(report.summary['peak_torch_allocated_bytes'], 80)

    def test_rank_one_reports_beside_rank_zero(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ', {'RANK': '1', 'LOCAL_RANK': '1', 'SLURM_JOB_GPUS': '2-3'}):
            report = ResourceReport(directory, dict(num_gpus=2, effective_batch=32, steps=6000))
            self.assertEqual(report.directory, Path(directory)/'rank-1')
            self.assertEqual(report.gpu_id, '3')


if __name__ == '__main__': unittest.main()
