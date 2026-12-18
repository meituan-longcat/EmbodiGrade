"""Content-addressed CPU build artifacts shared by simulator processes."""

import json
import os
import pickle
import sys
from fcntl import LOCK_EX, flock
from functools import lru_cache
from hashlib import blake2b
from hashlib import file_digest as hash_file
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

from sim.utils import REPO

CACHE = REPO / "cache" / "scene-build"


def file_digest(path):
    path = Path(path)
    stat = path.stat()
    # Some shared filesystems round both timestamps to whole seconds. A same-size
    # rewrite can still share this revision until the current second has elapsed.
    if stat.st_ctime_ns // 1_000_000_000 >= time_ns() // 1_000_000_000:
        return _file_digest(path)
    return _cached_file_digest(
        path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    )


def array_digest(array):
    return array.shape, array.dtype.str, blake2b(array.tobytes(), digest_size=32).hexdigest()


@lru_cache
def producer_version(files, packages):
    return (
        sys.implementation.cache_tag,
        file_digest(__file__),
        tuple(file_digest(path) for path in files),
        tuple(version(package) for package in packages),
    )


def cached_artifact(stage, inputs, build, *, files, packages=()):
    """Read or build one artifact. Only the process holding the per-key lock builds it."""
    key = blake2b(
        json.dumps((producer_version(files, packages), inputs), separators=(",", ":")).encode(),
        digest_size=32,
    ).hexdigest()
    path = CACHE / stage / key[:2] / f"{key}.pkl"
    if path.is_file():
        with path.open("rb") as source:
            return pickle.load(source)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("ab") as lock:
        flock(lock, LOCK_EX)
        if path.is_file():
            with path.open("rb") as source:
                return pickle.load(source)
        artifact = build()
        with TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / path.name
            with temp.open("wb") as output:
                pickle.dump(artifact, output, protocol=5)
            os.replace(temp, path)
        return artifact


@lru_cache(maxsize=4096)
def _cached_file_digest(path, revision):
    return _file_digest(path)


def _file_digest(path):
    with path.open("rb") as source:
        return hash_file(source, lambda: blake2b(digest_size=32)).hexdigest()
