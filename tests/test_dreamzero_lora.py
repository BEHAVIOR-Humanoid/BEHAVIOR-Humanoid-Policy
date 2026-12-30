"""LoRA configuration and strict adapter/base restoration, without the 14B model."""
import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_humanoid_policy.policy.dreamzero.checkpoint import (  # noqa: E402
    LORA_TARGETS, checkpoint_complete, resume_checkpoint, rollout_base,
)
from behavior_humanoid_policy.policy.dreamzero.lora import (  # noqa: E402
    _load_weights, adapter_state_dict, load_base_and_inject, load_lora_checkpoint,
)
from behavior_humanoid_policy.policy import training_config_cli_args  # noqa: E402
from behavior_humanoid_policy.policy.dreamzero import TrainingConfig  # noqa: E402

HAS_PEFT = importlib.util.find_spec('peft') is not None


def command(output, *extra):
    return TrainingConfig.build_command(
        dataset_root=Path('/tmp/dataset'), output_dir=output, job_name='test',
        recipe_args=training_config_cli_args('dreamzero'), extra_args=list(extra),
    )


def checkpoint(path, *, mode='lora', base='/base', rank=16):
    (path / 'experiment_cfg').mkdir(parents=True)
    (path / 'config.json').write_text('{}')
    (path / 'experiment_cfg/metadata.json').write_text('{}')
    (path / 'experiment_cfg/conf.yaml').write_text(
        f'train_architecture: {mode}\npretrained_model_path: {base}\n'
        f'save_lora_only: {str(mode == "lora").lower()}\naction_head_cfg:\n  config:\n'
        f'    lora_rank: {rank}\n    lora_alpha: 16\n    lora_target_modules: {LORA_TARGETS}\n'
    )
    (path / 'trainer_state.json').write_text('{"global_step": 2}')
    (path / 'optimizer.pt').touch()
    (path / 'scheduler.pt').touch()
    save_file({'test': torch.ones(1)}, str(path / 'model.safetensors'))
    return path


class TinyDiffusion(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.state_encoder = nn.Linear(state_dim, 8)
        self.action_encoder = nn.Linear(action_dim, 8)
        self.action_decoder = nn.Linear(8, action_dim)
        for name in ('q', 'k', 'v', 'o'):
            setattr(self, name, nn.Linear(8, 8))
        self.ffn = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 8))

    def forward(self, state, action, context):
        x = self.state_encoder(state) + self.action_encoder(action) + context
        x = self.o(torch.tanh(self.q(x) + self.k(x) + self.v(x)))
        return self.action_decoder(self.ffn(x))


class TinyHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = SimpleNamespace(**cfg)
        self.train_architecture = cfg['train_architecture']
        self.model = TinyDiffusion(cfg['state_dim'], cfg['action_dim'])
        for name in ('text_encoder', 'image_encoder', 'vae'):
            setattr(self, name, nn.Linear(8, 8))

    def inject_lora_after_loading(self):
        # Same PEFT API and trainability contract as the pinned WANPolicyHead.
        import peft
        self.requires_grad_(False)
        self.model = peft.get_peft_model(self.model, peft.LoraConfig(
            r=self.config.lora_rank, lora_alpha=self.config.lora_alpha,
            target_modules=LORA_TARGETS.split(','),
        ))
        for name in ('state_encoder', 'action_encoder', 'action_decoder'):
            getattr(self.model, name).requires_grad_(True)


class TinyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.action_head = TinyHead(config.action_head_cfg['config'])

    def forward(self, state, action, context):
        head = self.action_head
        context = head.vae(head.image_encoder(context)) + head.text_encoder(context)
        return head.model(state, action, context)


def tiny_config(state=48, action=80):
    return {'action_head_cfg': {'config': dict(
        state_dim=state, action_dim=action, train_architecture='lora',
        lora_rank=2, lora_alpha=2, defer_lora_injection=True,
    )}}


class DreamZeroLoraTest(unittest.TestCase):
    def setUp(self):
        self.tmp_path = self.fresh_tmp()

    def fresh_tmp(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_defaults_and_resolved_overrides(self):
        tmp_path = self.tmp_path
        values = TrainingConfig.command_values(command(tmp_path))
        assert values['train_architecture'] == 'lora'
        assert values['save_lora_only'] == 'true'
        assert values['action_head_cfg.config.defer_lora_injection'] == 'true'
        assert values['action_head_cfg.config.lora_target_modules'] == json.dumps(LORA_TARGETS)
        assert TrainingConfig().lora_rank == TrainingConfig().lora_alpha == 16
        argv = command(tmp_path, '--lora_rank', '8', 'action_head_cfg.config.lora_alpha=32')
        cfg = TrainingConfig.config_from_overrides(TrainingConfig.command_values(argv))
        assert (cfg.train_architecture, cfg.lora_rank, cfg.lora_alpha) == ('lora', 8, 32)
        keys = [t.lstrip('+').split('=')[0] for t in argv if '=' in t]
        assert len(keys) == len(set(keys))
        with self.subTest(check='hydra parses the overrides'):
            if importlib.util.find_spec('hydra') is None:
                self.skipTest('hydra is not installed')
            from hydra.core.override_parser.overrides_parser import OverridesParser
            parser = OverridesParser.create()
            parsed = {o.key_or_group: o.value() for o in parser.parse_overrides(argv[argv.index('dreamzero') + 2:])}
            assert parsed['action_head_cfg.config.lora_target_modules'] == LORA_TARGETS
            assert parsed['action_head_cfg.config.lora_rank'] == cfg.lora_rank
            assert parsed['save_lora_only'] is True


    def test_explicit_full(self):
        tmp_path = self.tmp_path
        values = TrainingConfig.command_values(command(tmp_path, '--train_architecture', 'full'))
        assert values['save_lora_only'] == values['action_head_cfg.config.defer_lora_injection'] == 'false'
        assert values['action_head_cfg.config.train_architecture'] == 'full'


    def test_invalid_overrides(self):
        for args in (
            ['--lora_rank', '0'], ['--lora_alpha', '-1'], ['--train_architecture', 'invalid'],
            ['save_lora_only=false'], ['action_head_cfg.config.defer_lora_injection=false'],
            ['action_head_cfg.config.train_architecture=full'],
            ['action_head_cfg.config.lora_target_modules=q'],
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                command(self.fresh_tmp(), *args)


    def test_single_view_checkpoint_remains_loadable_but_cannot_resume_wrist_training(self):
        saved = checkpoint(self.tmp_path / 'checkpoint-2', mode='full')
        path = saved / 'experiment_cfg/conf.yaml'
        path.write_text('num_views: 1\n' + path.read_text())
        self.assertIsNone(rollout_base(saved))
        with self.assertRaises(ValueError):
            command(self.tmp_path)

    def test_resume_preserves_settings_and_rejects_changes(self):
        for mode in ('full', 'lora'):
            with self.subTest(mode=mode):
                tmp_path = self.fresh_tmp()
                saved = checkpoint(tmp_path / 'checkpoint-2', mode=mode, rank=8)
                values = TrainingConfig.command_values(command(tmp_path))
                assert values['train_architecture'] == mode
                assert values['action_head_cfg.config.lora_rank'] == '8'
                assert values['pretrained_model_path'] == '/base'
                assert values['resume_from_checkpoint'] == str(saved)
                for override in ['train_architecture=' + ('full' if mode == 'lora' else 'lora'),
                                 'action_head_cfg.config.lora_rank=4', 'action_head_cfg.config.lora_alpha=8',
                                 'action_head_cfg.config.lora_target_modules=q', 'pretrained_model_path=/different']:
                    with self.subTest(override=override), self.assertRaisesRegex(ValueError, 'new output directory'):
                        command(tmp_path, override)


    def test_legacy_full_metadata(self):
        tmp_path = self.tmp_path
        (tmp_path / 'dreamzero_run_metadata.json').write_text(json.dumps({'command': [
            'train_architecture=full', 'pretrained_model_path=/legacy/base',
        ]}))
        values = TrainingConfig.command_values(command(tmp_path))
        assert values['train_architecture'] == 'full'
        assert values['pretrained_model_path'] == '/legacy/base'


    def test_shards_and_resume_state_required(self):
        tmp_path = self.tmp_path
        saved = checkpoint(tmp_path / 'checkpoint-2')
        newer = checkpoint(tmp_path / 'checkpoint-3')
        (newer / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
            'a': 'model.safetensors', 'b': 'missing.safetensors',
        }}))
        assert not checkpoint_complete(newer)
        assert resume_checkpoint(tmp_path) == saved
        (saved / 'optimizer.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'No complete resumable'):
            resume_checkpoint(tmp_path)
        (saved / 'latest').write_text('global_step2')
        state = saved / 'global_step2'
        state.mkdir()
        (state / 'zero_pp_rank_0_mp_rank_00_optim_states.pt').touch()
        with self.assertRaisesRegex(ValueError, 'No complete resumable'):
            resume_checkpoint(tmp_path)
        (state / 'mp_rank_00_model_states.pt').touch()
        assert resume_checkpoint(tmp_path) == saved


    def test_rollout_base_and_relocation_and_early_failure(self):
        tmp_path = self.tmp_path
        base = tmp_path / 'base'
        base.mkdir()
        save_file({'x': torch.ones(1)}, str(base / 'model.safetensors'))
        saved = checkpoint(tmp_path / 'checkpoint-2', base=str(base))
        with patch.dict(os.environ, {}, clear=True):
            assert rollout_base(saved) == base
        moved = tmp_path / 'moved'
        base.rename(moved)
        with patch.dict(os.environ, {'DREAMZERO_BASE_PATH': str(moved)}):
            assert rollout_base(saved) == moved
        from behavior_humanoid_policy.serving.backends.dreamzero_backend import DreamZeroBackend
        factory = Mock(return_value=SimpleNamespace(modality_configs={}))
        modules = {
            'dreamzero.groot.vla.data.schema': SimpleNamespace(EmbodimentTag=lambda x: x),
            'dreamzero.groot.vla.model.n1_5.sim_policy': SimpleNamespace(GrootSimPolicy=factory),
        }
        with patch.dict(os.environ, {'DREAMZERO_BASE_PATH': str(moved)}), \
                patch.dict(sys.modules, modules), \
                patch('torch.distributed.is_initialized', return_value=True), \
                patch('torch.distributed.device_mesh.init_device_mesh'):
            DreamZeroBackend(saved, device='cpu')
        assert factory.call_args.kwargs['pretrained_base_path'] == str(moved)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'Missing DreamZero weights'):
            DreamZeroBackend(saved)  # Fails before importing the unavailable upstream model.

    @unittest.skipUnless(HAS_PEFT, 'peft is not installed')
    def test_real_peft_trainability_roundtrip_merge_and_optimizer_resume(self):
        tmp_path = self.tmp_path
        torch.manual_seed(2)
        base = tmp_path / 'base'
        base.mkdir()
        original = TinyModel(SimpleNamespace(**tiny_config(12, 14)))
        save_file(original.state_dict(), str(base / 'model.safetensors'))
        model = TinyModel(SimpleNamespace(**tiny_config()))
        load_base_and_inject(model, base)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        x = (torch.randn(32, 48), torch.randn(32, 80), torch.randn(32, 8))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=.9)
        for _ in range(2):
            optimizer.zero_grad()
            model(*x).square().mean().backward()
            for n, p in model.named_parameters():
                assert (p.grad is not None) == p.requires_grad, n
            optimizer.step()
            scheduler.step()
        for n, p in model.named_parameters():
            if n in frozen:
                assert torch.equal(p, frozen[n]), n
        saved = checkpoint(tmp_path / 'checkpoint-2', base=str(base), rank=2)
        (saved / 'config.json').write_text(json.dumps(tiny_config()))
        gathered = {n: p.clone() for n, p in model.state_dict().items()}
        # Ensure export consumes the gathered tensors, never rereads local partitions.
        with patch.object(model, 'state_dict', side_effect=AssertionError('local partition read')):
            adapter = adapter_state_dict(model, gathered)
        assert all('lora_' in n or any(f'.{m}.' in n for m in ('state_encoder', 'action_encoder', 'action_decoder')) for n in adapter)
        assert any('.lora_A.' in n for n in adapter)
        save_file(adapter, str(saved / 'model.safetensors'))
        torch.save(optimizer.state_dict(), saved / 'optimizer.pt')
        torch.save(scheduler.state_dict(), saved / 'scheduler.pt')
        restored = load_lora_checkpoint(TinyModel, SimpleNamespace, str(saved), str(base))
        for n, p in model.state_dict().items():
            assert torch.equal(p, restored.state_dict()[n]), n
        torch.testing.assert_close(model(*x), restored(*x), rtol=0, atol=0)
        assert torch.isfinite(restored(*x)).all() and restored(*x).shape == (32, 80)
        merged = copy.deepcopy(restored)
        merged.action_head.model = merged.action_head.model.merge_and_unload()
        assert not any('lora_' in n for n, _ in merged.named_parameters())
        torch.testing.assert_close(model(*x), merged(*x), rtol=1e-5, atol=1e-6)
        resumed_optimizer = torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad], lr=.01)
        resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, 1, gamma=.9)
        resumed_optimizer.load_state_dict(torch.load(saved / 'optimizer.pt', weights_only=True))
        resumed_scheduler.load_state_dict(torch.load(saved / 'scheduler.pt', weights_only=True))
        assert json.loads((saved / 'trainer_state.json').read_text())['global_step'] == 2
        for net, opt, sched in ((model, optimizer, scheduler), (restored, resumed_optimizer, resumed_scheduler)):
            opt.zero_grad()
            net(*x).square().mean().backward()
            opt.step()
            sched.step()
        for a, b in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert scheduler.state_dict() == resumed_scheduler.state_dict()
        adapter.pop(next(iter(adapter)))
        save_file(adapter, str(saved / 'model.safetensors'))
        with self.assertRaisesRegex(ValueError, 'Incomplete DreamZero adapter'):
            load_lora_checkpoint(TinyModel, SimpleNamespace, str(saved), str(base))


    def test_base_coverage_and_shapes_are_strict(self):
        tmp_path = self.tmp_path
        model = TinyModel(SimpleNamespace(**tiny_config()))
        state = model.state_dict()
        state.pop('action_head.text_encoder.weight')
        save_file(state, str(tmp_path / 'model.safetensors'))
        with self.assertRaisesRegex(ValueError, 'Incomplete DreamZero base'):
            _load_weights(model, tmp_path)
        state = model.state_dict()
        state['action_head.model.q.weight'] = torch.zeros(7, 8)
        save_file(state, str(tmp_path / 'model.safetensors'))
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            _load_weights(model, tmp_path)


if __name__ == '__main__':
    unittest.main()
