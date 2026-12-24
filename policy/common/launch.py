"""Validate common inputs before invoking a native trainer."""

import argparse
import hashlib
import os
from pathlib import Path


def native_interpreter(path: Path) -> str:
    """Keep a virtual environment's executable path even when it is a symlink."""
    interpreter = path.expanduser().absolute()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise ValueError(f"Native Python must be an executable file: {interpreter}")
    return str(interpreter)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gpu_list(value):
    parts = value.split(",")
    if any(not part.isdecimal() for part in parts):
        raise argparse.ArgumentTypeError("GPU IDs must be nonnegative integers")
    gpus = [int(part) for part in parts]
    if len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError("GPU IDs must be distinct")
    return gpus
