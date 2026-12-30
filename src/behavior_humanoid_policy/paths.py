import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = SRC_ROOT.parent


def dataset_dir(data_root: Path, fmt: str, name: str) -> Path:
    return Path(data_root) / f"converted_data_{fmt}_lw" / name


def conda_python(name: str, env) -> Path:
    folders = [Path(path) for path in env.get("CONDA_ENVS_PATH", "").split(os.pathsep) if path]
    if env.get("CONDA_PREFIX"):
        prefix = Path(env["CONDA_PREFIX"])
        folders.append(prefix.parent if prefix.parent.name == "envs" else prefix / "envs")
    if env.get("CONDA_SH"):
        folders.append(Path(env["CONDA_SH"]).parent.parent.parent / "envs")
    if env.get("CONDA_BASE"):
        folders.append(Path(env["CONDA_BASE"]) / "envs")
    if env.get("CONDA_EXE"):
        folders.append(Path(env["CONDA_EXE"]).resolve().parent.parent / "envs")
    if not folders:
        home = Path(env.get("HOME") or Path.home())
        folders.extend(home / base / "envs" for base in ("miniforge3", "miniconda3", "anaconda3"))
    candidates = [folder.expanduser() / name / "bin/python" for folder in folders]
    return next((path for path in candidates if path.is_file() and os.access(path, os.X_OK)), candidates[0])
