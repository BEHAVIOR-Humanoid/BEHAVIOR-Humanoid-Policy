"""HuggingFace repo-id validation and cache-slug naming. Standard library only.

The regex is the security boundary. It is applied *before* any part of a repo id
touches a filesystem path, so ``../etc/passwd`` and ``org/../x`` are rejected as
identifiers rather than caught later as traversals.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any


# ``owner/name``: exactly one slash, each segment starting alphanumeric, and only
# letters, digits, '.', '_' and '-' after that. No path separators beyond the one,
# no whitespace, no shell metacharacters.
REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

# A branch, tag, or commit sha. Slashes are legal in branch names ("user/feature"),
# so '..' is rejected separately below.
REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")

_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
_SLUG_MAX_CHARS = 80

# Repo ids this repository synthesizes for its own on-disk datasets. They are not
# fetchable and must never be handed to the Hub.
LOCAL_REPO_PREFIX = "local/"

__all__ = [
    "LOCAL_REPO_PREFIX",
    "REPO_ID_RE",
    "REVISION_RE",
    "is_hub_repo_id",
    "sanitize_repo_id",
    "split_repo_id",
    "validate_repo_id",
    "validate_revision",
]


def validate_repo_id(repo_id: Any) -> str:
    """Accept only a well-formed ``owner/name``; reject anything path-shaped."""
    if not isinstance(repo_id, str):
        raise ValueError(f"Hub repo id must be a string, got {type(repo_id).__name__}")
    candidate = repo_id.strip()
    if not candidate:
        raise ValueError("Hub repo id must not be empty")
    if not REPO_ID_RE.match(candidate):
        raise ValueError(
            f"Invalid Hub repo id: {repo_id!r}. Expected 'owner/name' using "
            "letters, digits, '.', '_', or '-'."
        )
    # REPO_ID_RE already forbids these, but a traversal slipping through would be a
    # filesystem escape rather than a validation nit, so assert it directly.
    if any(part in {"", ".", ".."} for part in candidate.split("/")):
        raise ValueError(f"Invalid Hub repo id: {repo_id!r}")
    return candidate


def validate_revision(revision: Any) -> str | None:
    """Accept a branch, tag, or commit sha; ``None`` means the default revision."""
    if revision is None:
        return None
    if not isinstance(revision, str):
        raise ValueError(f"Hub revision must be a string, got {type(revision).__name__}")
    candidate = revision.strip()
    if not candidate:
        return None
    if not REVISION_RE.match(candidate) or ".." in candidate:
        raise ValueError(f"Invalid Hub revision: {revision!r}")
    return candidate


def split_repo_id(repo_id: str) -> tuple[str, str]:
    """``org/name`` -> ``("org", "name")``, after validation."""
    owner, name = validate_repo_id(repo_id).split("/", 1)
    return owner, name


def sanitize_repo_id(repo_id: str, revision: str | None = None) -> str:
    """One filesystem-safe path segment for a hub reference.

    ``lightwheel/supermarket`` becomes ``lightwheel__supermarket-3f2a9c11``. The
    digest covers the revision as well as the id, so pinning a tag never clobbers
    the default-branch cache entry, and it keeps truncated slugs distinct. The
    result contains no separator, so it is safe to use as a directory name, a
    SLURM job name component, and an output-directory prefix.
    """
    owner, name = split_repo_id(repo_id)
    checked_revision = validate_revision(revision)
    slug = _SLUG_UNSAFE_RE.sub("-", f"{owner}__{name}")[:_SLUG_MAX_CHARS]
    digest = hashlib.sha256(f"{repo_id.strip()}\n{checked_revision or ''}".encode()).hexdigest()[:8]
    return f"{slug}-{digest}"


def is_hub_repo_id(value: Any) -> bool:
    """True when a string looks like a real Hub id rather than a local label."""
    if not isinstance(value, str):
        return False
    candidate = value.strip()
    if not candidate or candidate.startswith(LOCAL_REPO_PREFIX):
        return False
    try:
        validate_repo_id(candidate)
    except ValueError:
        return False
    return True
