"""Directory names shared by the recipes, checkpoint selection and rollout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HF_PREFIX = "checkpoint-"


@dataclass(frozen=True)
class CheckpointLayout:
    prefix: str
    # Parent globs relative to train/. Empty for trainers with their own selection.
    search_roots: tuple[str, ...]

    def step_text(self, path: Path) -> str | None:
        """Decimal digits after the prefix, or None."""
        if not path.name.startswith(self.prefix):
            return None
        digits = path.name[len(self.prefix):]
        return digits if digits.isdecimal() else None

    def latest_dir(self, parent: Path) -> Path | None:
        """GR00T and Psi0 eval raise ValueError for non-integer step suffixes."""
        if not self.prefix:
            return next((path for path in self.numbered_children(parent) if path.is_dir()), None)
        dirs = sorted(
            (p for p in parent.glob(f"{self.prefix}*") if p.is_dir()),
            key=lambda p: int(p.name.removeprefix(self.prefix)),
        )
        return dirs[-1] if dirs else None

    def numbered_children(self, parent: Path) -> list[Path]:
        """Numbered entries in descending step order."""
        steps = [(int(step), path) for path in parent.glob(f"{self.prefix}*")
                 if (step := self.step_text(path)) is not None]
        return [path for _, path in sorted(steps, key=lambda item: item[0], reverse=True)]
