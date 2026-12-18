"""Shared workspace paths and immutable simulation values."""

from pathlib import Path

import numpy as np
import warp as wp

REPO = Path(__file__).resolve().parents[2]
ASSETS = (REPO / "assets").resolve()
HAND_LINKS = ("gripper", "tip_left", "tip_right", "link6", "link7", "link8", "left_link7", "left_link8")
SETTLE_SECONDS = 1.0  # Simulated seconds for the shared settling window.

# CUDA 13 NVRTC writes about 1 GB of precompiled headers per process to TMPDIR and removes them only on a
# clean exit. Killed evaluation and Studio workers left tens of GB on the 50 GB system disk until kernel
# builds failed for lack of space. Without them a cold build of four solver modules took 10.1 s instead
# of 9.6 s; kernels stay cached either way. Every simulator process imports this module before it builds
# a kernel.
wp.config.use_precompiled_headers = False


def freeze(value):
    """Discard input mappings at the YAML/JSON boundary."""
    if isinstance(value, dict):
        return tuple((k, freeze(v)) for k, v in value.items())
    return tuple(freeze(v) for v in value) if isinstance(value, (list, tuple)) else value


def plain(value):
    """Convert immutable values to JSON/YAML values at an output boundary."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: plain(item) for key, item in value.items()}
        return [[plain(key), plain(item)] for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str) for v in value):
            return {k: plain(v) for k, v in value}
        return [plain(v) for v in value]
    return value


def get(pairs, name, default=None):
    """Read a named value from immutable (name, value) pairs."""
    return next((v for k, v in pairs if k == name), default)
