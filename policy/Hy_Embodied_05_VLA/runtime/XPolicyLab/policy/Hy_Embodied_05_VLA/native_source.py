"""Resolve one Hy source tree for the policy server and simulation trainer."""

import os
from pathlib import Path


POLICY_ROOT = Path(__file__).resolve().parent


def resolve_native_source(configured=None) -> Path:
    """Use an explicit source or the checked-in simulation source by default."""
    requested = configured or os.environ.get("HY_VLA_ROOT")
    source = (POLICY_ROOT / Path(requested or "native_hy").expanduser()).resolve()
    if not (source / "hy_vla/__init__.py").is_file() or not (source / "robotwin_eval/transforms.py").is_file():
        raise FileNotFoundError(f"Hy native source is incomplete: {source}")
    return source


if __name__ == "__main__":
    print(resolve_native_source())
