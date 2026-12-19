"""Verify the published prompt-corrected Dual-YAM TRAIN metadata."""

import hashlib
from pathlib import Path


METADATA_SHA256 = {
    "info.json": "439e1268fc93c6dbcdbee13b99f47e9a58f6becc7cf0dfb3ada0f28ddfb14efa",
    "episodes.jsonl": "079141cb12f818d5d1df8b2280aa33df193011312d11dc9f4536ad6de9dd2b65",
    "tasks.jsonl": "89c0d79605054eeb4033ef7c551c3d11b0662464e0a3833569fbaae6ff7cc2c5",
}


def validate_raw_root(root: str | Path) -> None:
    meta = Path(root).resolve(strict=True) / "meta"
    for name, expected in METADATA_SHA256.items():
        source = meta / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected Dual-YAM TRAIN metadata: {source}")
