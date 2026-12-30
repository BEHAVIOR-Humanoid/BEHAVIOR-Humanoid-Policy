"""Publish one v2 dataset or a matched pair of train and validation datasets."""

from __future__ import annotations

import json
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator
from uuid import uuid4


def destination(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symlink: {path}")
    return path.resolve()


def _contains(root: Path, path: Path) -> bool:
    # resolve() can leave two spellings for the same directory on case-insensitive volumes.
    return root.exists() and any(p.exists() and p.samefile(root) for p in (path, *path.parents))


def _check_output(source: Path, output: Path, *, split: str, version: str, overwrite: bool) -> None:
    if destination(output) != output or _contains(source, output) or _contains(output, source):
        raise ValueError(f"Input and output must be disjoint directories: {source}, {output}")
    if not output.exists():
        return
    if not overwrite:
        raise FileExistsError(f"Output already exists: {output}")
    if not output.is_dir():
        raise NotADirectoryError(output)
    if not any(output.iterdir()):
        return
    manifest = output / "conversion_manifest.json"
    info = output / "meta/info.json"
    record = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if (record.get("source_format") != "lerobot_v3.0" or record.get("split", "train") != split
            or not info.is_file() or json.loads(info.read_text()).get("codebase_version") != version):
        raise ValueError(f"Refusing to overwrite {output}: expected a derived {version} {split} dataset")


@contextmanager
def staged_outputs(
    source: Path, outputs: dict[str, Path], *, version: str, overwrite: bool,
) -> Iterator[dict[str, Path]]:
    """Write beside the destination. Publish train last and roll back failed renames."""
    for split, output in outputs.items():
        _check_output(source, output, split=split, version=version, overwrite=overwrite)

    parent = outputs["train"].parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix=".conversion-") as tmp:
        staged = {split: Path(tmp) / target.name for split, target in outputs.items()}
        yield staged

        # A conversion can take hours. Recheck before moving any existing directory.
        backups = []
        with ExitStack() as rollback:
            for split, output in outputs.items():
                _check_output(source, output, split=split, version=version, overwrite=overwrite)
                if output.exists():
                    backup = parent / f".{output.name}.backup-{uuid4().hex}"
                    output.rename(backup)
                    rollback.callback(backup.rename, output)
                    backups.append(backup)
            for split in reversed(outputs):
                staged[split].rename(outputs[split])
                rollback.callback(outputs[split].rename, staged[split])
            rollback.pop_all()
        for backup in backups:
            shutil.rmtree(backup)
