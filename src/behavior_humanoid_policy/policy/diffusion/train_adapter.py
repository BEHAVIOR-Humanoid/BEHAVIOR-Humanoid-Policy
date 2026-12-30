"""Diffusion Policy training configuration.

LeRobot 0.5.1's ``diffusion`` policy, set up like the Diffusion Policy reference that
XPolicyLab uses (``policy/DP/diffusion_policy/config/robot_dp.yaml``): a ResNet-18 trained
from scratch with GroupNorm, a random crop at ~0.9 of the image (center crop at
inference), and an EMA of the weights (``training/ema.py``; LeRobot has none). The
horizon, action chunk, DDIM sampler and U-Net stay this repo's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig, launcher_only, validate_ema


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    batch_size: int
    steps: int
    epochs: float | None
    num_workers: int
    num_gpus: int = field(metadata={"flag": None})

    # Temporal context and rollout chunking.
    n_obs_steps: int  # >=1; number of current/past observation frames given to the policy.
    horizon: int  # Predicted action chunk; must be divisible by 2**len(down_dims), currently 8.
    n_action_steps: int  # 1..(horizon-n_obs_steps+1); actions executed before replanning.

    # Vision encoder: from scratch with GroupNorm, as the DP reference (and LeRobot's defaults).
    vision_backbone: str  # torchvision resnet18/34/50/101/152.
    resize_shape: tuple[int, int] | None  # None keeps 224x224; otherwise (height, width).
    #: Crop of the 224x224 image when resize_shape is None: 201x201 is int(0.9 x 224), 80.5%
    #: of the pixels. Random during training (crop_is_random), center crop at inference
    #: (LeRobot's DiffusionRgbEncoder in eval mode); the checkpoint's config.json carries it,
    #: so rollouts crop the same way. None disables cropping.
    crop_shape: tuple[int, int] | None
    crop_ratio: float  # (0,1]; only with resize_shape (crop = ratio x resize_shape, replacing crop_shape); LeRobot ignores it otherwise.
    crop_is_random: bool  # True=random crop during training; evaluation always uses center crop.
    pretrained_backbone_weights: str | None  # None trains the backbone from scratch; e.g. "ResNet18_Weights.IMAGENET1K_V1" needs use_group_norm=False.
    use_group_norm: bool  # GroupNorm in place of BatchNorm (needed for EMA, as in DP); LeRobot refuses it with pretrained weights.
    spatial_softmax_num_keypoints: int  # >0; visual keypoints retained per camera encoder.
    use_separate_rgb_encoder_per_camera: bool  # False shares weights across camera views.

    # Temporal U-Net.
    down_dims: tuple[int, ...]  # Positive U-Net widths; length sets temporal downsampling.
    kernel_size: int  # Positive odd temporal-convolution kernel; 3, 5, or 7 are typical.
    n_groups: int  # GroupNorm groups; must divide every value in down_dims.
    diffusion_step_embed_dim: int  # Positive diffusion-timestep embedding width.
    use_film_scale_modulation: bool  # True uses FiLM scale+bias; False uses bias only.

    # Diffusion scheduler and inference defaults saved in the checkpoint.
    noise_scheduler_type: str  # "DDPM" or "DDIM"; stored in the checkpoint.
    num_train_timesteps: int  # >0 forward diffusion steps; commonly 100 or 1000.
    beta_schedule: str  # linear/scaled_linear/squaredcos_cap_v2/sigmoid.
    beta_start: float  # Start noise variance; require 0 < beta_start < beta_end.
    beta_end: float  # End noise variance; require beta_start < beta_end < 1.
    prediction_type: str  # "epsilon" (usual) or "sample".
    clip_sample: bool  # Clip each denoised action sample during inference.
    clip_sample_range: float  # Positive clipping magnitude: [-range, +range].
    num_inference_steps: int | None  # None=num_train_timesteps; otherwise 1..num_train_timesteps.

    # Optimization preset.
    compile_model: bool  # True enables torch.compile for the U-Net; first steps compile slowly.
    compile_mode: str  # default/reduce-overhead/max-autotune/max-autotune-no-cudagraphs.
    do_mask_loss_for_padding: bool  # True excludes copy-padded action targets from loss.
    optimizer_lr: float
    optimizer_betas: tuple[float, float]  # Adam (beta1,beta2), each in [0,1).
    optimizer_eps: float  # Adam numerical-stability epsilon; >0.
    optimizer_weight_decay: float  # Adam L2-style weight decay; >=0.
    scheduler_name: str  # linear/cosine/cosine_with_restarts/polynomial/constant/constant_with_warmup.
    scheduler_warmup_steps: int  # >=0 optimizer steps used for LR warmup.

    # Weight EMA (training/ema.py): DP's EMAModel, decay clamp(1 - (1 + step/inv_gamma)^-power,
    # min, max); BatchNorm parameters copied. pretrained_model/ holds the EMA weights.
    # Launcher-only: passed as BHP_EMA* environment variables, not lerobot-train flags.
    ema: bool = launcher_only()  # False trains and saves the raw weights only, as LeRobot does.
    ema_max_decay: float = launcher_only()  # [ema_min_decay, 1); the decay's ceiling (the constant when ema_power is None).
    ema_min_decay: float = launcher_only()  # >=0; the decay's floor.
    ema_power: float | None = launcher_only()  # >0 warmup exponent (0.999 at ~10K updates, 0.9999 at ~215K); None = constant ema_max_decay.
    ema_inv_gamma: float = launcher_only()  # >0; warmup time scale in updates.
    ema_update_after_step: int = launcher_only()  # >=0 updates before averaging starts (the EMA copies until then).

    # Keep LeRobot's padding rule consistent whenever temporal fields change.
    drop_n_last_frames: int = field(init=False)  # Derived as horizon-n_action_steps-n_obs_steps+1; do not edit.

    def __post_init__(self) -> None:
        drop = self.horizon - self.n_action_steps - self.n_obs_steps + 1
        object.__setattr__(self, "drop_n_last_frames", drop)

    def validate(self) -> None:
        super().validate()
        if self.num_gpus < 1:
            raise ValueError("num_gpus must be at least 1")
        if self.n_obs_steps <= 0:
            raise ValueError("diffusion n_obs_steps must be positive")
        if self.horizon <= 0:
            raise ValueError("diffusion horizon must be positive")
        if not 1 <= self.n_action_steps <= self.horizon - self.n_obs_steps + 1:
            raise ValueError("diffusion n_action_steps must be <= horizon - n_obs_steps + 1")
        if not self.down_dims:
            raise ValueError("diffusion down_dims cannot be empty")
        if any(width <= 0 for width in self.down_dims):
            raise ValueError("diffusion down_dims values must be positive")
        downsampling_factor = 2 ** len(self.down_dims)
        if self.horizon % downsampling_factor:
            raise ValueError(
                f"diffusion horizon must be divisible by {downsampling_factor} for {len(self.down_dims)} U-Net stages"
            )
        if self.noise_scheduler_type not in {"DDPM", "DDIM"}:
            raise ValueError("diffusion noise_scheduler_type must be DDPM or DDIM")
        if self.prediction_type not in {"epsilon", "sample"}:
            raise ValueError("diffusion prediction_type must be epsilon or sample")
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError("diffusion vision_backbone must be a torchvision ResNet")
        if self.resize_shape is not None and (
            len(self.resize_shape) != 2 or any(size <= 0 for size in self.resize_shape)
        ):
            raise ValueError("diffusion resize_shape must contain two positive integers")
        if not 0 < self.crop_ratio <= 1:
            raise ValueError("diffusion crop_ratio must be in (0, 1]")
        if self.crop_shape is not None and (
            len(self.crop_shape) != 2 or any(size <= 0 for size in self.crop_shape)
        ):
            raise ValueError("diffusion crop_shape must contain two positive integers")
        # LeRobot 0.5.1 ignores crop_ratio without resize_shape (and with one, replaces
        # crop_shape by crop_ratio x resize_shape, or no crop at crop_ratio 1).
        if self.resize_shape is None and self.crop_ratio < 1:
            raise ValueError("diffusion crop_ratio applies only with resize_shape; set crop_shape instead")
        if self.pretrained_backbone_weights is not None and self.use_group_norm:
            raise ValueError("diffusion pretrained backbone weights require use_group_norm=False")
        if self.spatial_softmax_num_keypoints <= 0:
            raise ValueError("diffusion spatial_softmax_num_keypoints must be positive")
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError("diffusion kernel_size must be a positive odd integer")
        if self.n_groups <= 0 or any(width % self.n_groups for width in self.down_dims):
            raise ValueError("diffusion n_groups must be positive and divide every down_dims value")
        if self.diffusion_step_embed_dim <= 0:
            raise ValueError("diffusion_step_embed_dim must be positive")
        if self.num_train_timesteps <= 0:
            raise ValueError("diffusion num_train_timesteps must be positive")
        if self.beta_schedule not in {"linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"}:
            raise ValueError("unsupported diffusion beta_schedule")
        if not 0 < self.beta_start < self.beta_end < 1:
            raise ValueError("diffusion betas must satisfy 0 < beta_start < beta_end < 1")
        if self.clip_sample_range <= 0:
            raise ValueError("diffusion clip_sample_range must be positive")
        if self.num_inference_steps is not None and not 1 <= self.num_inference_steps <= self.num_train_timesteps:
            raise ValueError("diffusion num_inference_steps must be between 1 and num_train_timesteps")
        if self.compile_mode not in {
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        }:
            raise ValueError("unsupported torch.compile mode")
        if not 0 <= self.optimizer_betas[0] < 1 or not 0 <= self.optimizer_betas[1] < 1:
            raise ValueError("diffusion optimizer_betas must each be in [0, 1)")
        if self.optimizer_lr <= 0 or self.optimizer_eps <= 0 or self.optimizer_weight_decay < 0:
            raise ValueError("invalid diffusion optimizer settings")
        if self.scheduler_name not in {
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        }:
            raise ValueError("unsupported diffusion scheduler_name")
        if self.scheduler_warmup_steps < 0:
            raise ValueError("diffusion scheduler_warmup_steps cannot be negative")
        validate_ema(self)
