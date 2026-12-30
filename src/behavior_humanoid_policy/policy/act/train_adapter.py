"""ACT training configuration."""

from __future__ import annotations

from dataclasses import dataclass, field

from .._recipe import recipe_defaults
from .._shared import SharedTrainingConfig


@dataclass(frozen=True)
@recipe_defaults
class TrainingConfig(SharedTrainingConfig):
    batch_size: int
    steps: int
    epochs: float | None
    num_workers: int
    num_gpus: int = field(metadata={"flag": None})

    # Temporal context and rollout chunking.
    n_obs_steps: int  # LeRobot ACT currently supports only 1; do not change.
    chunk_size: int  # >=1 predicted action-chunk length in environment frames.
    n_action_steps: int  # 1..chunk_size; actions executed before the next model call.

    # Vision encoder.
    vision_backbone: str  # torchvision resnet18/34/50/101/152.
    pretrained_backbone_weights: str | None  # None or matching weights enum.
    replace_final_stride_with_dilation: bool  # True preserves a larger final feature map.

    # Transformer.
    pre_norm: bool  # False=post-norm (paper/default); True=pre-norm transformer blocks.
    dim_model: int  # Transformer width; must be positive and divisible by n_heads.
    n_heads: int  # Positive attention-head count; must divide dim_model.
    dim_feedforward: int  # Positive transformer MLP hidden width.
    feedforward_activation: str  # "relu", "gelu", or "glu".
    n_encoder_layers: int  # >=1 transformer encoder layers.
    n_decoder_layers: int  # >=1; LeRobot uses 1 to match the effective original ACT implementation.

    # Variational encoder and loss.
    use_vae: bool  # True uses ACT's variational latent-style encoder objective.
    latent_dim: int  # Positive VAE latent width; used only when use_vae=True.
    n_vae_encoder_layers: int  # >=1 VAE encoder layers; used only when use_vae=True.
    temporal_ensemble_coeff: float | None  # None disables; typical 0.01; requires n_action_steps=1.
    dropout: float  # Transformer dropout probability in [0,1).
    kl_weight: float  # >=0 multiplier for VAE KL divergence; ignored when use_vae=False.

    # Optimization preset.
    optimizer_lr: float
    optimizer_weight_decay: float  # AdamW weight decay; >=0.
    optimizer_lr_backbone: float  # AdamW learning rate for the visual backbone; >0.

    def validate(self) -> None:
        super().validate()
        if self.num_gpus < 1:
            raise ValueError("num_gpus must be at least 1")
        if self.n_obs_steps != 1:
            raise ValueError("LeRobot ACT currently requires n_obs_steps=1")
        if self.chunk_size <= 0:
            raise ValueError("ACT chunk_size must be positive")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("ACT n_action_steps must be between 1 and chunk_size")
        if self.temporal_ensemble_coeff is not None and self.n_action_steps != 1:
            raise ValueError("ACT temporal ensembling requires n_action_steps=1")
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError("ACT vision_backbone must be a torchvision ResNet")
        if self.dim_model <= 0 or self.n_heads <= 0 or self.dim_model % self.n_heads:
            raise ValueError("ACT dim_model must be divisible by n_heads")
        if self.dim_feedforward <= 0 or self.n_encoder_layers <= 0 or self.n_decoder_layers <= 0:
            raise ValueError("ACT transformer widths and layer counts must be positive")
        if self.feedforward_activation not in {"relu", "gelu", "glu"}:
            raise ValueError("ACT feedforward_activation must be relu, gelu, or glu")
        if self.latent_dim <= 0 or self.n_vae_encoder_layers <= 0:
            raise ValueError("ACT VAE width and layer count must be positive")
        if self.temporal_ensemble_coeff is not None and not 0 < self.temporal_ensemble_coeff <= 1:
            raise ValueError("ACT temporal_ensemble_coeff must be in (0, 1]")
        if not 0 <= self.dropout < 1 or self.kl_weight < 0:
            raise ValueError("invalid ACT loss settings")
        if self.optimizer_lr <= 0 or self.optimizer_lr_backbone <= 0 or self.optimizer_weight_decay < 0:
            raise ValueError("invalid ACT optimizer settings")
