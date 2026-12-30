"""Each rollout trial's texture sets, drawn the way teleop draws each episode's.

Teleop (``sim_1k_physics``) draws the texture sets again at every reset with
``bhddl.mujoco.scene.textures.assign(seed, episode)`` and the renderer re-skins in place; the offline
replays that rendered the training videos apply each episode's recorded draw. Until 2026-11-20 a
rollout applied only the draw baked into its scene (episode 0 of the process's ``--seed``), so every
trial of a process had the same shelf, fridge, chair and table colours, and a parallel worker had
the look of its own ``--seed``.

Now the trial with evaluation-wide index ``i`` of an evaluation started with ``--seed s`` gets
``assign(s, i)``. Trial 0 keeps the baked look, and the draws do not depend on how
``scripts/parallel_rollout.py`` splits the trials. ``BHP_TRIAL_TEXTURES=0`` turns it off, for
comparisons with, or resumes of, rollouts from before the change: every trial then keeps its
process's baked draw, ``assign(process --seed, 0)``, as they all did.

A trial records its draw in ``trial.json`` under ``provenance.texture_sets``.
"""
from __future__ import annotations

import functools
import os
from typing import Callable

TRIAL_TEXTURES_ENV = "BHP_TRIAL_TEXTURES"


def enabled(environ=os.environ) -> bool:
    return environ.get(TRIAL_TEXTURES_ENV, "1") != "0"


def evaluation_trial(seed: int, process_seed: int, offset: int) -> tuple[int, int]:
    """(the evaluation's base seed, the trial's evaluation-wide index) of the trial reset with
    ``seed`` in a process started with ``--seed process_seed`` whose first trial is evaluation
    trial ``offset``. policy_eval_sync seeds trial i with ``--seed + i``, and parallel_rollout
    starts the worker at offset k with ``--seed base + k``."""
    base = int(process_seed) - int(offset)
    return base, int(seed) - base


@functools.lru_cache(maxsize=None)
def _counts() -> dict[str, int | list[int]]:
    """Class -> the texture sets teleop draws from: ``inventory``'s set indices, which need not
    run 1..n (BHDDL 4bf8ca9's house rug Rug001 has 1, 4, 5, 6). A count from ``scan`` made
    ``assign`` draw 1..n, so a rollout asked for Rug001 set 2 and the renderer failed. A class
    whose sets do run 1..n is given as that count: the same draw on every BHDDL (``assign``
    takes set lists only since 4bf8ca9)."""
    from bhddl.mujoco.scene.textures import inventory

    return {cls: as_counts(entry["sets"]) for cls, entry in inventory().items()}


def as_counts(sets) -> int | list[int]:
    """``n`` for sets 1..n, else the sorted set indices."""
    indices = sorted(int(i) for i in sets)
    return len(indices) if indices == list(range(1, len(indices) + 1)) else indices


def trial_texture_sets(base_seed: int, trial: int, counts: dict[str, int] | None = None) -> dict[str, int]:
    """Teleop's texture draw for evaluation trial ``trial``."""
    from bhddl.mujoco.scene.textures import assign

    return assign(int(base_seed), int(trial), _counts() if counts is None else counts)


def process_texture_sets(process_seed: int, counts: dict[str, int] | None = None) -> dict[str, int]:
    """The draw baked into the scene of a process started with ``--seed process_seed``."""
    return trial_texture_sets(process_seed, 0, counts=counts)


def for_process(process_seed: int, offset: int, per_trial: bool = True,
                counts: dict[str, int] | None = None) -> Callable[[int], dict[str, int]]:
    """Draw by trial seed or reuse the process's baked draw with ``per_trial=False``."""
    def texture_sets(seed: int) -> dict[str, int]:
        if not per_trial:
            return process_texture_sets(process_seed, counts=counts)
        return trial_texture_sets(*evaluation_trial(seed, process_seed, offset), counts=counts)

    return texture_sets
