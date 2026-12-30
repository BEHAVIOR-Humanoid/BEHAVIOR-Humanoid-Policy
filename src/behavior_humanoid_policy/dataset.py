"""Prepare a training dataset from a finished local BHP LeRobot v3.0 conversion."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from .data.prepare import check_source, convert
from .policy import TRAINING_CONFIGS, dataset_format


def _training_path(source: Path, fmt: str, output: Path | None) -> Path:
    if fmt == "lerobot":
        if output is not None:
            raise ValueError("This policy uses --dataset directly. Omit --output-dir.")
        return source
    if output is None:
        raise ValueError(f"Provide a fresh --output-dir for the {fmt} dataset")
    output = output.expanduser()
    if output.is_symlink():
        raise ValueError(f"Refusing a symlink for --output-dir: {output}")
    output = output.resolve()
    if output.exists():
        raise ValueError(f"Choose a fresh --output-dir. {output} already exists.")
    # resolve() preserves aliases that differ only in case on some filesystems.
    for parent in output.parents:
        if parent.exists() and (not parent.is_dir() or parent.samefile(source)):
            raise ValueError(f"Choose an --output-dir outside --dataset with valid parent directories. Got {parent}.")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="bhp-dataset", allow_abbrev=False, description=__doc__,
        epilog="DreamZero uses GR00T data.",
    )
    parser.add_argument("--policy", required=True, choices=sorted(TRAINING_CONFIGS))
    parser.add_argument("--dataset", type=Path, required=True, help="Local BHP LeRobot v3.0 root.")
    parser.add_argument("--output-dir", type=Path, help="New directory for gr00t, dreamzero, psi0 or xr1.")
    parser.add_argument("--dry-run", action="store_true", help="Check metadata and preview paths without writing.")
    args = parser.parse_args(argv)
    fmt = dataset_format(args.policy)
    try:
        source = args.dataset.expanduser().resolve()
        check_source(source, args.policy)
        training = _training_path(source, fmt, args.output_dir)
        if args.dry_run:
            print(f"[dry-run] policy={args.policy} format={fmt} source={source}")
        elif fmt != "lerobot":
            convert(source, training, fmt)
    except ImportError as error:
        parser.error(f"Activate the bh_policy environment for conversion. {error}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(shlex.join(["bhp-train", "--policy", args.policy, "--dataset", str(training), "--dry-run"]))


if __name__ == "__main__":
    main()
