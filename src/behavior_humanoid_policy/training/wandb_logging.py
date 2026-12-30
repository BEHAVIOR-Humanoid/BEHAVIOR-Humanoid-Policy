"""Load job-local W&B credentials without putting secrets in submission commands."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from typing import Mapping


def logging_env(env: Mapping[str, str]) -> dict[str, str]:
    out = dict(env)
    out["WANDB_LOG_MODEL"] = "false"
    filename = out.get("BHP_WANDB_CREDENTIAL_FILE")
    if not filename:
        return out
    path = Path(filename).expanduser()
    # A dedicated file avoids replacing either account's normal W&B login.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError("W&B credential file must be owned by the job user and private (0600)")
        try:
            data = json.loads(stream.read(16385))
        except (ValueError, UnicodeError):
            raise ValueError("Invalid W&B credential file") from None
    key = data.get("api_key") if isinstance(data, dict) else None
    if not isinstance(key, str) or not key.strip() or any(c.isspace() for c in key):
        raise ValueError("W&B credential file must contain a nonempty api_key")
    out["WANDB_API_KEY"] = key
    return out
