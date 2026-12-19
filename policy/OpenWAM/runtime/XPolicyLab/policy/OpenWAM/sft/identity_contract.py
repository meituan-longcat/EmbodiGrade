"""Explicit metadata identity for runs whose contract forbids file hashing."""

from __future__ import annotations

import os
from pathlib import Path


def identity_mode() -> str:
    mode = os.environ.get("OPENWAM_IDENTITY_MODE", "sha256")
    if mode not in {"sha256", "metadata"}:
        raise ValueError(f"unsupported OPENWAM_IDENTITY_MODE={mode!r}")
    return mode


def file_metadata(path: str | Path, *, include_path: bool = True) -> dict:
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    if not path.is_file():
        raise ValueError(f"identity requires a regular file: {path}")
    result = {"size_bytes": stat.st_size, "mtime_seconds": int(stat.st_mtime)}
    if include_path:
        result["path"] = str(path)
    return result

