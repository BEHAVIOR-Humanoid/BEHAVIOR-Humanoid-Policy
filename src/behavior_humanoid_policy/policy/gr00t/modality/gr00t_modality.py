"""GR00T N1.7 modality config for this repo's G1 embodiment.

Training uses the left eye and both wrists, a 48-D state and an 80-D action
(64 SONIC latent values, 7 joints per hand and 2 neck joints).

Registered under ``EmbodimentTag.NEW_EMBODIMENT``, the only fine-tune-only tag (projector
index 10). Two consumers, and they reach this file by *different* import mechanisms:

* Training -- ``gr00t/experiment/launch_finetune.py`` takes ``--modality-config-path``,
  appends this file's directory to ``sys.path`` and imports it **by stem**
  (``importlib.import_module("gr00t_modality")``).
* Rollout -- ``eval_adapter.py`` imports it as ``behavior_humanoid_policy.policy.gr00t.modality.gr00t_modality``.

Those produce two *different module objects* for one file, so a process doing both would
run the registration twice. ``register_modality_config`` is
``assert tag.value not in MODALITY_CONFIGS``, i.e. an outright failure rather than a
harmless re-register -- hence the guard in :func:`register`. Training and rollout are
separate processes today, so this cannot bite; the guard is here so that it still cannot
if that ever stops being true.

Pairs with the ``meta/modality.json`` written by ``convert.py``. This file names the
groups; that file gives their index ranges. **They must agree by name**, and nothing
cross-checks them at load time -- a name here that is missing there only warns, then dies
later with ``KeyError: state.<key> not found in episode data``.

The file name is deliberately not ``gr00t.py``: ``launch_finetune`` puts this directory on
``sys.path``, and a module named ``gr00t`` there would shadow the Isaac-GR00T package
itself.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

#: Delta indices for the action chunk. N1.7's action head is built for 40-step chunks
#: (``Gr00tN1d7Config.action_horizon = 40``, and ``max_action_horizon`` is also 40, so 40
#: is the hard ceiling, not a default). Shorter horizons are zero-padded to 40 and masked
#: during training, then truncated at inference.
#:
#: This is read at *training* time only. ``Gr00tPolicy`` takes the modality configs from
#: the checkpoint's own processor, not from ``MODALITY_CONFIGS``, so setting this in a
#: serving process has no effect -- the horizon baked into the checkpoint wins.
#: ``eval_adapter.py`` reads it back off the checkpoint rather than trusting this value.
#:
#: Note the cost of a long horizon: usable timesteps per episode are
#: ``length - action_horizon + 1``, so at 40 every episode loses its last 39 frames.
ACTION_HORIZON = int(os.environ.get("G1_SONIC_ACTION_HORIZON", "40"))

ACTION_KEYS = ("sonic_latent", "left_hand", "right_hand", "neck")

STATE_KEY = "proprio"
LANGUAGE_KEY = "annotation.human.task_description"


def _dataset_path_from_argv(argv: list[str]) -> Path | None:
    """``launch_finetune.py``'s ``--dataset-path``: the dataset this process trains on."""
    for index, token in enumerate(argv):
        for flag in ("--dataset-path", "--dataset_path"):
            if token == flag and index + 1 < len(argv):
                return Path(argv[index + 1])
            if token.startswith(flag + "="):
                return Path(token.split("=", 1)[1])
    return None


def action_keys(argv: list[str] | None = None) -> tuple[str, ...]:
    """Training groups come from the dataset, and are pinned in the processor."""
    dataset = _dataset_path_from_argv(sys.argv if argv is None else argv)
    path = dataset / "meta/modality.json" if dataset else None
    if path is None or not path.is_file():
        return ACTION_KEYS
    groups = json.loads(path.read_text())["action"]
    return tuple(sorted(groups, key=lambda key: groups[key]["start"]))


def build_config() -> dict:
    """The modality config dict, built lazily so importing this module needs no GR00T."""
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )

    def absolute() -> ActionConfig:
        # All four groups are absolute joint/latent targets, not deltas. This is what
        # keeps meta/relative_stats.json unnecessary: generate_rel_stats() only computes
        # anything for groups whose rep is RELATIVE, so nothing is computed -- even though
        # launch_finetune.py sets config.model.use_relative_action = True.
        return ActionConfig(
            rep=ActionRepresentation.ABSOLUTE,
            type=ActionType.NON_EEF,
            format=ActionFormat.DEFAULT,
        )

    return {
        "video": ModalityConfig(delta_indices=[0], modality_keys=["left", "wrist_left", "wrist_right"]),
        "state": ModalityConfig(delta_indices=[0], modality_keys=[STATE_KEY]),
        "action": ModalityConfig(
            delta_indices=list(range(ACTION_HORIZON)),
            modality_keys=list(action_keys()),
            action_configs=[absolute() for _ in action_keys()],
        ),
        "language": ModalityConfig(delta_indices=[0], modality_keys=[LANGUAGE_KEY]),
    }


def register() -> bool:
    """Register the config under NEW_EMBODIMENT. True if this call did the registering.

    Idempotent by inspection rather than by try/except: ``register_modality_config``
    raises ``AssertionError``, which is also what a genuinely broken config would raise,
    so catching it would hide real failures.
    """
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
    from gr00t.data.embodiment_tags import EmbodimentTag

    if EmbodimentTag.NEW_EMBODIMENT.value in MODALITY_CONFIGS:
        return False
    register_modality_config(build_config(), embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
    return True


# Import-time side effect: this is the whole contract with launch_finetune.py, which
# imports the file purely for this.
register()
