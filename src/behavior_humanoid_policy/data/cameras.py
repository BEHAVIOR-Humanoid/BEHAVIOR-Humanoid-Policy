"""Validate source camera sizes from a conversion manifest or an archived run.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

KEY = "source_cameras"
RUN_FILE = "run.json"


def valid(value: Any) -> dict[str, list[int]] | None:
    """A recorded ``{key: [width, height]}``, or None when absent or malformed."""
    if not isinstance(value, dict) or not value:
        return None
    out = {}
    for key, size in value.items():
        if not (isinstance(key, str) and isinstance(size, (list, tuple)) and len(size) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)):
            return None
        out[key] = [int(size[0]), int(size[1])]
    return out


def of_run(checkpoint) -> tuple[dict[str, list[int]] | None, Path | None]:
    """What the ``run.json`` beside ``checkpoint`` (it or a parent) records, and that file."""
    if not checkpoint:
        return None, None
    path = Path(checkpoint).expanduser()
    for directory in (path, *path.parents):
        run = directory / RUN_FILE
        if run.is_file():
            try:
                record = json.loads(run.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None, run
            return valid((record.get("dataset") or {}).get(KEY)), run
    return None, None
