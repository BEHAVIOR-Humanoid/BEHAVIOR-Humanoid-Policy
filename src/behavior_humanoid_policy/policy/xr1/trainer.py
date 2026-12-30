"""Repository-owned Lightning entry point for the pinned Xiaomi model and losses."""

from __future__ import annotations

import argparse
from dataclasses import fields, asdict
import json
import math
import os
from pathlib import Path
import shutil

from .train_adapter import (
    TrainingConfig,
    HORIZON,
    FORMAT,
    UPSTREAM_COMMIT,
    xr1_home,
    check_dataset,
    checkpoint_dir,
)


def optimization_config(recipe):
    """AdamW under DeepSpeed ZeRO-2: on the GPU (FusedAdam, as upstream's trainer config),
    or on the CPU (DeepSpeedCPUAdam) when ``recipe.offload_optimizer`` is set.

    Both keep the learning-rate schedule, betas, epsilon, weight decay and ZeRO stage of
    the working L40S campaign, which needed the CPU offload to fit 46 GB GPUs.
    """
    offload = bool(recipe.offload_optimizer)
    return (
        dict(
            type="deepspeed.ops.adam.DeepSpeedCPUAdam" if offload else "deepspeed.ops.adam.FusedAdam",
            params=dict(
                lr=1.0, betas=[0.9, 0.95], weight_decay=recipe.weight_decay, eps=1e-8
            ),
        ),
        dict(
            stage=2,
            offload_optimizer=offload,
            allgather_bucket_size=500_000_000,
            reduce_bucket_size=500_000_000,
        ),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job_name", required=True)
    parser.add_argument("--resource_report_dir", type=Path)
    parser.add_argument("--stop_after_steps", type=int, help="Stop this process early without changing the full learning-rate schedule")
    defaults = TrainingConfig()
    for item in fields(defaults):
        if (
            item.name in TrainingConfig.SHARED_FLAGS
            and TrainingConfig.SHARED_FLAGS[item.name] is None
        ):
            continue
        value = getattr(defaults, item.name)
        kind = (
            (lambda x: {"true": True, "false": False}[x.lower()])
            if isinstance(value, bool)
            else type(value)
            if value is not None
            else str
        )
        parser.add_argument("--" + item.name, type=kind, default=value)
    args = parser.parse_args(argv)
    recipe = TrainingConfig(
        **{
            f.name: getattr(args, f.name, getattr(defaults, f.name))
            for f in fields(defaults)
        }
    )
    recipe.validate()
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= recipe.steps:
        parser.error("stop_after_steps must be in 1..steps")
    return args, recipe


def checkpoint_callback(output, recipe, config, stats, processor, *, initial_step=0, report=None):
    """Publish only complete checkpoints; each saved directory is movable on its own."""
    import torch
    from lightning.pytorch.callbacks import Callback

    class Checkpoints(Callback):
        last_step = initial_step

        def save(self, trainer, module):
            step = trainer.global_step
            if step == self.last_step or step < 1:
                return
            staging = output / f".checkpoint-{step}.staging"
            final = output / f"checkpoint-{step}"
            if trainer.is_global_zero:
                if staging.exists():
                    shutil.rmtree(staging)
                staging.mkdir()
            trainer.strategy.barrier()
            if report:
                report.event('checkpoint_start', step=step)
                report.torch_sample('checkpoint_before', torch)
            trainer.save_checkpoint(str(staging / "trainer.ckpt"))
            trainer.strategy.barrier()
            if trainer.is_global_zero:
                # ZeRO-2 shards optimizer state only; rank zero has all model tensors.
                torch.save(
                    {
                        "module": {
                            k: v.detach().cpu() for k, v in module.state_dict().items()
                        }
                    },
                    staging / "model_states.pt",
                )
                (staging / "run_config.json").write_text(
                    json.dumps(config, indent=2) + "\n"
                )
                (staging / "stats.json").write_text(json.dumps(stats) + "\n")
                shutil.copytree(processor, staging / "processor")
                (staging / "xr1_checkpoint.json").write_text(
                    json.dumps(
                        dict(
                            format=FORMAT,
                            step=step,
                            state_shape=[config["model"]["state_dim"]],
                            action_shape=[config["model"]["action_length"], config["model"]["action_dim"]],
                        )
                    )
                    + "\n"
                )
                if final.exists():
                    raise FileExistsError(final)
                staging.rename(final)
                complete = sorted(
                    (
                        p
                        for p in output.glob("checkpoint-*")
                        if (p / "xr1_checkpoint.json").is_file()
                    ),
                    key=lambda p: int(p.name.split("-")[-1]),
                )
                for old in complete[: -recipe.save_total_limit]:
                    shutil.rmtree(old)
                print(f"[xr1] published checkpoint {final}", flush=True)
            trainer.strategy.barrier()
            if report:
                report.torch_sample('checkpoint_after', torch)
                report.event('checkpoint_complete', step=step)
                report.flush()
            self.last_step = step

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if trainer.global_step and trainer.global_step % recipe.save_freq == 0:
                self.save(trainer, module)

        def on_train_end(self, trainer, module):
            self.save(trainer, module)

    return Checkpoints()


def augment_state(state, noise: float):
    """Add Gaussian noise to a training batch in normalized units."""
    import torch

    return state + noise * torch.randn_like(state)


def rank_seed(seed: int, environ=os.environ) -> int:
    """This rank's seed for everything but the data order: ``seed + RANK``, as upstream seeds
    each rank (mibot/utils/cfg_utils.py), so the GPUs draw their own flow-matching noise,
    timesteps, prefix lengths and masks instead of the same ones."""
    return seed + int(environ.get("RANK", "0"))


def train_sampler(dataset, seed: int, environ=os.environ):
    """The data order every rank shares: each shuffles with ``seed`` and reads its own share,
    as upstream's ``DistributedSampler(seed=42)`` does; None on one process, where the
    loader shuffles. Lightning's own sampler takes its seed from seed_everything, which now
    differs per rank (rank_seed), so the ranks' shares would overlap."""
    world = int(environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return None
    from torch.utils.data import DistributedSampler

    return DistributedSampler(dataset, num_replicas=world, rank=int(environ.get("RANK", "0")),
                              shuffle=True, seed=seed)


def read_resume_config(checkpoint: Path) -> dict:
    saved = json.loads((checkpoint / "run_config.json").read_text())
    if saved.get("sim2real_regularization") is not None:
        raise ValueError(f"Cannot resume {checkpoint} with an unsupported training profile")
    return saved


def validate_resume(checkpoint: Path, config: dict, recipe, stats: dict) -> None:
    from .model import validate_freeze_resume

    saved = read_resume_config(checkpoint)
    validate_freeze_resume(saved.get("recipe", {}), recipe)
    saved_model = dict(saved["model"], backbone_path=config["model"]["backbone_path"])
    if saved_model != config["model"]:
        raise ValueError("XR1 resume would change the model")
    for key in ("state_noise", "episode_tasks", "task_indices", "fps", "cameras"):
        if saved.get(key) != config[key]:
            raise ValueError(f"XR1 resume would change {key}")
    if json.loads((checkpoint / "stats.json").read_text()) != stats:
        raise ValueError("XR1 resume would change normalization")
    if not (checkpoint / "trainer.ckpt").exists():
        raise ValueError("XR1 checkpoint has no resumable trainer state")


def _train(args, recipe, report=None):
    import torch
    import lightning as L
    from lightning.pytorch.loggers import WandbLogger
    from lightning.pytorch.strategies import DeepSpeedStrategy
    from torch.utils.data import DataLoader
    from mibot.models.runner.base_runner import BaseRunner
    from mibot.models import MIMODEL
    from mibot.data.collate.custom_collate import CustomCollate
    from .dataset import Xr1Dataset
    from .model import freeze_backbones, load_pretrained

    root, output = args.dataset.resolve(), args.output.resolve()
    info = check_dataset(root)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != recipe.num_gpus:
        raise ValueError(
            f"XR1 num_gpus={recipe.num_gpus} differs from WORLD_SIZE={world}"
        )
    L.seed_everything(rank_seed(recipe.seed), workers=True)
    noise = float(os.environ.get("BHP_STATE_NOISE", "0.05"))
    if not math.isfinite(noise) or noise < 0:
        raise ValueError("BHP_STATE_NOISE must be finite and nonnegative")
    home = xr1_home().resolve()
    stats = json.loads((root / "meta/stats.json").read_text())
    manifest = json.loads((root / "conversion_manifest.json").read_text())
    from ...data.schema import dimensions
    state_dim, action_dim = dimensions(info)
    model_config = dict(
        type="xr1",
        state_dim=state_dim,
        action_dim=action_dim,
        action_length=HORIZON,
        backbone_path=str(home / "processor"),
        freq_coefficient=1.0,
        freq_excluded_dims=[],
        ffn_gradient_checkpointing=True,
        async_train=recipe.async_train,
    )
    config = dict(
        format=FORMAT,
        upstream_commit=UPSTREAM_COMMIT,
        model=model_config,
        recipe=asdict(recipe),
        dataset=str(root),
        state_noise=noise,
        episode_tasks=[[e["task_index"], e["frames_written"]] for e in manifest["episodes"]],
        task_indices={name: entry["task_indices"] for name, entry in manifest["language"].items()},
        cameras=info["cameras"],
        fps=info["fps"],
    )
    resume = checkpoint_dir(Path(recipe.resume)) if recipe.resume else None
    if resume:
        validate_resume(resume, config, recipe, stats)
    elif output.exists() and any(output.glob("checkpoint-*")):
        raise ValueError(
            "XR1 output already has checkpoints; specify --resume or a new output directory"
        )
    if int(os.environ.get("RANK", "0")) == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"[xr1] fine-tune; freeze_language_backbone={recipe.freeze_language_backbone}; "
        f"freeze_vision_encoder={recipe.freeze_vision_encoder}; GPUs={world}; "
        f"effective batch={recipe.batch_size * world * recipe.gradient_accumulation_steps}; state noise={noise}",
        flush=True,
    )

    class Runner(BaseRunner):
        def configure_model(self):
            if hasattr(self, "model"):
                return
            self.model = MIMODEL.build(self._model)
            if report:
                report.torch_sample('model_initialization', torch)
            if not resume:
                load_report = load_pretrained(
                    self, home / "checkpoints/Xiaomi-Robotics-1-5B/model_states.pt"
                )
                if int(os.environ.get("RANK", "0")) == 0:
                    (output / "pretrained_load.json").write_text(
                        json.dumps(load_report, indent=2) + "\n"
                    )
            trainability = freeze_backbones(
                self.model,
                freeze_language_backbone=recipe.freeze_language_backbone,
                freeze_vision_encoder=recipe.freeze_vision_encoder,
            )
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[xr1] trainable parameters: {trainability}", flush=True)
                (output / "trainable_parameters.json").write_text(
                    json.dumps(trainability, indent=2) + "\n"
                )
            if report:
                report.torch_sample('weights_loaded', torch)

        def training_step(self, batch, batch_idx):
            if report:
                # CustomCollate packs a micro-batch into one sequence of at most max_length tokens.
                report.tokens(batch["input_ids"].shape[-1])
            batch["state"] = augment_state(batch["state"], noise)
            return super().training_step(batch, batch_idx)

    optimizer, strategy_kwargs = optimization_config(recipe)
    params = dict(
        model=model_config,
        pretrained=None,
        optimizer=optimizer,
        scheduler=dict(
            type="mibot.utils.cosine_warmup.get_cosine_schedule_with_warmup",
            params=dict(
                num_training_steps=recipe.steps,
                num_warmup_steps=recipe.warmup_steps,
                warmup_lr_start=5e-7,
                max_lr=recipe.learning_rate,
                min_lr=recipe.min_learning_rate,
            ),
        ),
    )
    dataset = Xr1Dataset(root)
    collate = CustomCollate(
        processor_path=str(home / "processor"), max_length=recipe.max_length
    )
    worker_args = (
        dict(prefetch_factor=recipe.prefetch_factor, persistent_workers=True) if recipe.num_workers else {}
    )
    # Passed explicitly: Lightning keeps a DistributedSampler it is given and sets its epoch.
    sampler = train_sampler(dataset, recipe.seed)
    loader = DataLoader(
        dataset,
        batch_size=recipe.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=recipe.num_workers,
        pin_memory=True,
        collate_fn=collate,
        **worker_args,
    )
    if recipe.wandb_mode:
        os.environ["WANDB_MODE"] = recipe.wandb_mode
    logger = (
        WandbLogger(
            log_model=False,  # Checkpoints stay on cluster storage; W&B is for logs.
            project=recipe.wandb_project,
            name=args.job_name,
            save_dir=str(output),
            config=config,
        )
        if recipe.wandb_enable
        else False
    )
    callbacks = []
    if report:
        from .resources import resource_callback
        callbacks.append(resource_callback(report))
    callbacks.append(checkpoint_callback(
        output, recipe, config, stats, home / "processor",
        initial_step=json.loads((resume / "xr1_checkpoint.json").read_text())["step"] if resume else 0,
        report=report,
    ))
    trainer = L.Trainer(
        accelerator="gpu",
        devices=recipe.num_gpus,
        num_nodes=1,
        precision="bf16-mixed",
        strategy=DeepSpeedStrategy(**strategy_kwargs),
        max_steps=args.stop_after_steps or recipe.steps,
        max_epochs=-1,
        accumulate_grad_batches=recipe.gradient_accumulation_steps,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        log_every_n_steps=recipe.log_freq,
        enable_checkpointing=False,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(output),
        num_sanity_val_steps=0,
    )
    trainer.fit(
        Runner(params),
        train_dataloaders=loader,
        ckpt_path=str(resume / "trainer.ckpt") if resume else None,
    )
    return trainer.global_step


def main(argv=None):
    args, recipe = parse_args(argv)
    report = None
    if args.resource_report_dir:
        from .resources import ResourceReport
        report = ResourceReport(args.resource_report_dir, {
            **asdict(recipe), 'effective_batch': recipe.batch_size * recipe.num_gpus * recipe.gradient_accumulation_steps,
            'stop_after_steps': args.stop_after_steps, 'dataset': str(args.dataset),
        })
        report.start()
    try:
        step = _train(args, recipe, report)
    except BaseException as error:
        if report:
            import sys
            torch = sys.modules.get('torch')
            if torch is not None:
                report.torch_sample('exception', torch)
            report.finish('failed', error)
        raise
    else:
        if report:
            report.summary['step'] = step
            report.finish('completed' if step >= recipe.steps else 'checkpointed')


if __name__ == "__main__":
    main()
