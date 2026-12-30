"""Let SONIC stand the robot before a trial's first observation, as teleop did.

Every demonstration's first row was recorded well after its simulation started. By then
SONIC had held the robot on its standing latent for 0.5-1.8 s (median 1.8 s; ``sim_step[0]``
of 296 episodes' data.npz), so a policy was trained on a robot that had already settled.

A rollout trial used to hand the policy the raw reset keyframe instead:
- knees at -0.087 rad, outside every demonstration's range (min 0.043);
- 6 of the 48 state dimensions outside the demonstrations' 1-99% band;
- zero velocities;
- the state only came back into range after 10-25 ticks.

XPolicyLab's RoboDojo client likewise steps 200 physics steps (0.8 s) before the first frame.

``bind_settle`` wraps the evaluator's ``reset_trial_state``. After the reset, which leaves
SONIC on its standing latent (``SonicPolicy.reset``), it steps the env for ``SETTLE_TICKS``
control ticks:
- SONIC runs on those tokens, exactly as the trial loop runs it;
- the hands and the neck get zero targets, the pose the reset put them in.
A custom joint controller (``settle_target``; BODY_CONTROL=joint) stands the robot with its
own body targets instead of SONIC.

Those ticks are not the trial's: they do not count against MAX_TICKS and the recorder keeps
them out of the rollout's rows (``rollout_recording`` steps the env unrecorded while a reset
runs). ``BHP_SETTLE_TICKS`` sets the count; 0 turns settling off.

The last ``BHP_SETTLE_RENDER_TICKS`` of them (default 20) are rendered and the frames thrown
away, when the evaluator provides ``module.SETTLE_RENDER`` (scripts/policy_eval_isaac.py does):
``(begin, render)``, where ``begin(seed)`` starts the renderer's trial (the trial's texture
sets, warm-up passes) before the settle, and ``render(env)`` draws every camera. Without it
the renderer's first frame of a trial was its first draw since the previous trial: until
2026-11-22 the first one or two frames of every Isaac trial, the policy's first observations,
were washed out and untextured, or still showed the previous trial's view, while the
training replays rendered without a break.
"""
from __future__ import annotations

import functools
import os
from typing import Any

SETTLE_TICKS_ENV = "BHP_SETTLE_TICKS"
SETTLE_RENDER_TICKS_ENV = "BHP_SETTLE_RENDER_TICKS"
#: 20 rendered ticks (0.4 s): the first observations were bad for two frames after 4 draws.
DEFAULT_SETTLE_RENDER_TICKS = 20
#: 100 control ticks at 50 Hz: 2 s, a little past the demonstrations' median 1.8 s.
DEFAULT_SETTLE_TICKS = 100
HAND_WIDTH = 7
NECK_WIDTH = 2


def settle_ticks(environ=os.environ) -> int:
    """``BHP_SETTLE_TICKS`` (default ``DEFAULT_SETTLE_TICKS``); 0 turns settling off."""
    raw = environ.get(SETTLE_TICKS_ENV, "").strip()
    ticks = DEFAULT_SETTLE_TICKS if not raw else int(raw)
    if ticks < 0:
        raise ValueError(f"{SETTLE_TICKS_ENV} must be 0 or more, got {ticks}")
    return ticks


def settle_render_ticks(environ=os.environ) -> int:
    """``BHP_SETTLE_RENDER_TICKS`` (default ``DEFAULT_SETTLE_RENDER_TICKS``): how many of the
    settle's last ticks are rendered; 0 renders none."""
    raw = environ.get(SETTLE_RENDER_TICKS_ENV, "").strip()
    ticks = DEFAULT_SETTLE_RENDER_TICKS if not raw else int(raw)
    if ticks < 0:
        raise ValueError(f"{SETTLE_RENDER_TICKS_ENV} must be 0 or more, got {ticks}")
    return ticks


def settle(env: Any, sonic_policy: Any, ticks: int, render=None, render_last: int = 0,
           body_target=None) -> int:
    """Step ``env`` for ``ticks`` control ticks under SONIC's current tokens (or
    ``body_target(state)``'s 29 body targets when given), with the hands and neck held at zero
    targets, and call ``render(env)`` after each of the last ``render_last`` of them. Returns the
    ticks run, which is fewer when the env reports the episode over (its trial then ends on its
    first tick, as it would have anyway)."""
    if body_target is None:
        import torch

    import numpy as np

    hand = np.zeros(HAND_WIDTH, dtype=np.float32)
    neck = np.zeros(NECK_WIDTH, dtype=np.float32)
    for tick in range(ticks):
        if body_target is not None:
            body = np.asarray(body_target(env.get_pos()), dtype=np.float32)
        else:
            # The trial loop's SONIC step (policy_eval_sync.run_trial), without set_tokens.
            observation = sonic_policy.compute_observation(env.get_pos())
            with torch.inference_mode():
                raw = sonic_policy(torch.from_numpy(observation[None]).float())
            values = raw[0].detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)[0]
            body = np.asarray(sonic_policy.process_action(values), dtype=np.float32)
        if body.shape != (29,) or not np.all(np.isfinite(body)):
            raise ValueError(f"the body controller produced an invalid body action while settling (tick {tick}): "
                             f"shape {body.shape}")
        terminated, _info = env.step(body, hand.copy(), hand.copy(), neck.copy())
        if terminated:
            return tick + 1
        if render is not None and tick >= ticks - render_last:
            render(env)
    return ticks


def bind_settle(module) -> int:
    """Settle the robot after every ``module.reset_trial_state``; bound once. Returns the
    tick count, which ``module.SETTLE_TICKS`` also records for the rollout's provenance."""
    bound = getattr(module, "SETTLE_TICKS", None)
    if bound is not None:
        return bound
    reset_trial_state = getattr(module, "reset_trial_state", None)
    ticks = settle_ticks() if reset_trial_state is not None else 0
    module.SETTLE_TICKS = ticks
    if ticks == 0:
        return ticks

    module.SETTLE_RENDER_TICKS = settle_render_ticks()

    @functools.wraps(reset_trial_state)
    def reset_and_settle(env, high_level_policy, sonic_policy, scheduler, *args, **kwargs):
        result = reset_trial_state(env, high_level_policy, sonic_policy, scheduler, *args, **kwargs)
        hooks = getattr(module, "SETTLE_RENDER", None)  # (begin, render), set by policy_eval_isaac
        render, render_last = None, 0
        if hooks is not None and module.SETTLE_RENDER_TICKS:
            begin, render = hooks
            begin(kwargs.get("seed"))
            render_last = module.SETTLE_RENDER_TICKS
        ran = settle(env, sonic_policy, ticks, render=render, render_last=render_last,
                     body_target=getattr(high_level_policy, "settle_target", None))
        if ran < ticks:
            print(f"[rollout_settle] the episode ended {ran} ticks into the {ticks}-tick settle; "
                  "the trial starts from there and ends on its first tick", flush=True)
        return result

    module.reset_trial_state = reset_and_settle
    return ticks
