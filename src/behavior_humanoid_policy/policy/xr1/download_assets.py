#!/usr/bin/env python3
"""Download a portable, revision-pinned XR-1 bundle without importing torch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

XR1_REPO = "XiaomiRobotics/Xiaomi-Robotics-1-5B"
XR1_REVISION = "ee21d524b5c52ac961d941e1bc7d6d92836c3d5e"
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def metadata(repo, revision="main"):
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",
        timeout=60,
    ) as response:
        return json.load(response)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download(repo, revision, entry, root):
    name = entry["rfilename"]
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = entry.get("lfs", {}).get("sha256")
    size = entry["size"]
    if (
        path.is_file()
        and path.stat().st_size == size
        and (not expected or digest(path) == expected)
    ):
        print(f"Verified existing {path}", flush=True)
        return {"path": str(path), "size": size, "sha256": digest(path)}
    partial = path.with_name(path.name + ".partial")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            break
        request = urllib.request.Request(
            f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true",
            headers={"Range": f"bytes={offset}-"} if offset else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                append = bool(offset and response.status == 206)
                done = offset if append else 0
                reported = done
                with partial.open("ab" if append else "wb") as stream:
                    while block := response.read(8 * 1024 * 1024):
                        stream.write(block)
                        done += len(block)
                        if done - reported >= 512 * 1024 * 1024:
                            print(
                                f"{name}: {done / 1024**3:.2f}/{size / 1024**3:.2f} GiB",
                                flush=True,
                            )
                            reported = done
            if partial.stat().st_size == size:
                break
        except OSError as error:
            print(f"Download attempt {attempt + 1}: {error}", flush=True)
            if attempt == 4:
                raise
            time.sleep(2)
    actual = digest(partial)
    if partial.stat().st_size != size or (expected and actual != expected):
        raise ValueError(
            f"Size or SHA256 mismatch for {partial}; remove this partial file before retrying"
        )
    partial.replace(path)
    print(f"Verified {name}: {size} bytes sha256={actual}", flush=True)
    return {"path": str(path), "size": size, "sha256": actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--home", type=Path, default=Path(os.environ.get("XR1_HOME", "checkpoints/xr1"))
    )
    parser.add_argument("--qwen-revision", default=QWEN_REVISION)
    parser.add_argument(
        "--verify-only", action="store_true", help="Verify a transferred bundle offline"
    )
    args = parser.parse_args()
    root = args.home.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "assets.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.verify_only:
        if not previous.get("files"):
            raise ValueError("No completed assets.json manifest")
        for entry in previous["files"]:
            path = (root / entry["path"]).resolve()
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or path.stat().st_size != entry["size"]
                or digest(path) != entry["sha256"]
            ):
                raise ValueError(f"Asset verification failed: {entry['path']}")
        print(f"Verified {len(previous['files'])} assets in {root}")
        return
    qwen_revision = (
        previous.get("qwen_revision", args.qwen_revision)
        if args.qwen_revision == "main"
        else args.qwen_revision
    )
    manifest = {
        "xr1_repo": XR1_REPO,
        "xr1_revision": XR1_REVISION,
        "qwen_repo": QWEN_REPO,
        "files": [],
    }
    for repo, revision, directory in (
        (XR1_REPO, XR1_REVISION, "checkpoints/Xiaomi-Robotics-1-5B"),
        (QWEN_REPO, qwen_revision, "processor"),
    ):
        data = metadata(repo, revision)
        if repo == QWEN_REPO:
            manifest["qwen_revision"] = data["sha"]
        for entry in data["siblings"]:
            name = entry["rfilename"]
            wanted = (
                name == "model_states.pt"
                if repo == XR1_REPO
                else (
                    "/" not in name
                    and name.endswith((".json", ".txt", ".jinja", ".model"))
                    and not name.endswith(".index.json")
                )
            )
            if wanted:
                record = download(repo, data["sha"], entry, root / directory)
                record["path"] = str(Path(record["path"]).relative_to(root))
                manifest["files"].append(record)
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    print(f"Portable XR1_HOME ready: {root}", flush=True)


if __name__ == "__main__":
    main()
