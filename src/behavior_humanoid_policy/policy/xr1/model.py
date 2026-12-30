"""Shared pretrained loading, selective freezing and prompts for XR-1."""

from __future__ import annotations

PROJECTION_KEYS = frozenset(
    {
        "model.state_projector_choice.layers.0.weight",
        "model.state_projector.layers.0.weight",
        "model.action_projector.layers.0.weight",
        "model.action_output_layer.layers.2.weight",
        "model.action_projector_choice.1.layers.0.weight",
    }
)


def freeze_backbones(model, *, freeze_language_backbone=False, freeze_vision_encoder=False):
    """Freeze weights before optimizer creation, without cutting input gradients.

    Robot state projections feed the VLM, so even a frozen language transformer
    must remain in the autograd graph. Preserve upstream freezes and train/eval
    behavior; never detach outputs or run the VLM under no_grad here.
    """
    if freeze_language_backbone:
        model.vlm.model.language_model.requires_grad_(False)
        model.vlm.lm_head.requires_grad_(False)
    if freeze_vision_encoder:
        model.vlm.model.visual.requires_grad_(False)
    return {
        "freeze_language_backbone": freeze_language_backbone,
        "freeze_vision_encoder": freeze_vision_encoder,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def validate_freeze_resume(saved_recipe, recipe):
    """ZeRO optimizer partitions cannot be restored into a different parameter set."""
    for name in ("freeze_language_backbone", "freeze_vision_encoder"):
        # Checkpoints predating these switches used full fine-tuning.
        if saved_recipe.get(name, False) != getattr(recipe, name):
            raise ValueError(
                f"XR1 resume would change {name}; optimizer state is incompatible. "
                "Keep the checkpoint's freeze settings or start a new training run without --resume."
            )


def load_pretrained(runner, weights):
    """Allow exactly the five changed interfaces; never silently drop backbone keys."""
    import torch

    checkpoint = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint["module"]
    expected = runner.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            f"XR1 checkpoint keys differ: missing={sorted(set(expected) - set(state))}, unexpected={sorted(set(state) - set(expected))}"
        )
    mismatches = {k for k in expected if state[k].shape != expected[k].shape}
    if mismatches != PROJECTION_KEYS:
        raise ValueError(
            f"XR1 pretrained shape differences must be exactly the five robot projections, got {sorted(mismatches)}"
        )
    result = runner.load_state_dict(
        {k: v for k, v in state.items() if k not in mismatches}, strict=False
    )
    if set(result.missing_keys) != PROJECTION_KEYS or result.unexpected_keys:
        raise ValueError(f"XR1 pretrained loading failed: {result}")
    report = dict(
        loaded_tensors=len(state) - len(mismatches), reinitialized=sorted(mismatches)
    )
    print(f"[xr1] pretrained loading: {report}", flush=True)
    return report


TRAIN_CAMERAS = ("ego", "wrist_left", "wrist_right")
VIEWS = {
    "ego": ("# Ego View", "observation.images.left"),
    "ego_right": ("# Right-Eye Ego View", "observation.images.right"),
    "wrist_left": ("# Left-Wrist View", "observation.images.wrist_left"),
    "wrist_right": ("# Right-Wrist View", "observation.images.wrist_right"),
}


def ordered_views(names):
    """``names`` in prompt order; the ego view is required and every name must be known."""
    names = set(names)
    unknown = names - set(VIEWS)
    if unknown or "ego" not in names:
        raise ValueError(
            f"XR1 cameras must include 'ego' and come from {list(VIEWS)}, got {sorted(names)}"
        )
    return [name for name in VIEWS if name in names]


def prompt_messages(images, prompt):
    """One chat turn holding every camera. ``images`` is one ego image or ``{view: image}``.

    Ego-only keeps the single-view text existing checkpoints were trained on; more views
    use XPolicyLab's multi-view text, one heading per view. The instruction ends in exactly
    one period, as upstream normalizes it for training and inference alike.
    """
    if not isinstance(prompt, str) or not prompt.strip().rstrip(".").strip():
        raise ValueError("XR1 requires a non-empty instruction")
    prompt = prompt.strip().rstrip(".") + "."
    if not isinstance(images, dict):
        images = {"ego": images}
    views = ordered_views(images)
    if views == ["ego"]:
        content = [
            {
                "type": "text",
                "text": "The following observation is captured from the robot's left eye.\n# Ego View\n",
            },
            {"type": "image", "image": images["ego"]},
        ]
    else:
        content = []
        for index, view in enumerate(views):
            lead = "The following observations are captured from multiple views.\n" if index == 0 else "\n"
            content.append({"type": "text", "text": f"{lead}{VIEWS[view][0]}\n"})
            content.append({"type": "image", "image": images[view]})
    content.append(
        {"type": "text", "text": f"\nGenerate robot actions for the task:\n{prompt} /no_cot"}
    )
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
    ]
