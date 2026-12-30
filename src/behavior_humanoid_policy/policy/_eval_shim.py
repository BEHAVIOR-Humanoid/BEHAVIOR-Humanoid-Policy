from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import runpy
import sys
from typing import Any, Callable

import numpy as np

from ..language.rollout import task_instruction
from ..language.stage_language import StageLanguageError
from ..paths import REPO_ROOT


@dataclass(frozen=True)
class RuntimePlan:
    model_dir: Path
    hz: float
    load: Callable[..., Any]
    image_size: tuple[int, int] | None = (224, 224)
    direct: bool = False


def run_isaac(shim: str, argv: list[str] | None = None) -> int:
    bridge = runpy.run_path(str(REPO_ROOT / "scripts" / "policy_eval_isaac.py"))
    args = sys.argv[1:] if argv is None else argv
    return bridge["main"](["--policy-shim", shim, *args])


class ChunkQueueRuntime:
    """``reset``/``select`` for a runtime whose ``_predict_chunk`` returns the rows to execute.

    ``fresh_chunk`` then means what it means for ACT and diffusion: this tick cost a forward
    pass. The evaluator only reports it, but it says how often the policy re-planned.
    """

    backend: str

    def __init__(self):
        self._queue: list[np.ndarray] = []
        self.prompt: str | None = None

    def reset(self) -> None:
        self.prompt = None
        self._queue.clear()

    def reset_trial(self, env, seed) -> None:
        self.reset()
        text = task_instruction(env)
        self.prompt = text.lower() if self.backend == 'psi0' else text

    def select(self, image: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, bool]:
        """One action per policy-due tick, refilling from a fresh chunk when empty."""
        from behavior_humanoid.rollout.policy_inference import split_policy_action

        if self.prompt is None:
            raise StageLanguageError("Call reset_trial with the current task before selecting actions")
        fresh_chunk = not self._queue
        if fresh_chunk:
            self._queue = self._predict_chunk(image, state)
            if not self._queue:
                raise ValueError(f"{self.backend} returned an empty action chunk")
        values = np.asarray(self._queue.pop(0), dtype=np.float32).reshape(-1)
        # Apply the evaluator's 80-D width and finite-value checks.
        split_policy_action(values)
        return values, fresh_chunk
