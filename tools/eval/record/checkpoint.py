"""Atomic per-move evaluation checkpoints with rolling retention."""

from __future__ import annotations

import json
import struct
import time
from collections import deque
from contextlib import suppress
from pathlib import Path

import msgpack

from tools.eval.record.recording_data import CONTAINER, decode_extra, encode_extra, pack_state
from tools.eval.run.runtime import durable_write, write_json

CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINTS_DIR = "checkpoints"
LATEST_POINTER = "latest.json"
CKPT_MAGIC = b"EVACKPT\x01"
CKPT_HEADER = struct.Struct("<8sQ")
BIGINT = 4


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, corrupted, or incompatible."""


class CheckpointLayoutMismatchError(CheckpointError):
    """Raised when a checkpoint's scene state_layout differs from the live scene."""


def encode_checkpoint(payload: dict) -> bytes:
    """Serialize and Zstandard-compress a checkpoint payload."""
    import pyarrow as pa  # noqa: PLC0415 Only workers need the compression backend.

    raw = msgpack.packb(payload, default=_encode_checkpoint_extra, use_bin_type=True)
    compressed = pa.compress(raw, codec="zstd")
    return CKPT_HEADER.pack(CKPT_MAGIC, len(raw)) + bytes(compressed)


def decode_checkpoint(data: bytes) -> dict:
    """Decompress and deserialize a checkpoint payload."""
    import pyarrow as pa  # noqa: PLC0415 Only workers need the compression backend.

    if len(data) < CKPT_HEADER.size:
        raise CheckpointError("Checkpoint file is truncated")
    magic, raw_length = CKPT_HEADER.unpack_from(data, 0)
    if magic != CKPT_MAGIC:
        raise CheckpointError("Invalid checkpoint magic header")
    try:
        raw = pa.decompress(data[CKPT_HEADER.size :], decompressed_size=raw_length, codec="zstd")
        payload = msgpack.unpackb(raw, ext_hook=_decode_checkpoint_extra, strict_map_key=False)
    except (
        ValueError, TypeError, KeyError, OverflowError, OSError, pa.ArrowException, msgpack.UnpackException
    ) as error:
        raise CheckpointError(f"Failed to decode checkpoint: {error}") from error
    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint payload is not a mapping")
    return payload


def save_checkpoint(attempt_path: Path, frame: int, payload: dict, *, keep: int = 2) -> Path:
    """Atomically write a checkpoint, update latest.json, and prune older checkpoints."""
    ckpt_dir = attempt_path / CHECKPOINTS_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    filename = f"step_{frame:06d}.ckpt"
    target = ckpt_dir / filename
    durable_write(target, encode_checkpoint(payload))
    meta = payload.get("meta") or {}
    pointer = {
        "schema_version": int(meta.get("schema_version", CHECKPOINT_SCHEMA_VERSION)),
        "frame": int(frame),
        "sim_time": float(meta.get("sim_time", 0.0)),
        "file": filename,
        "created_at_unix_s": time.time(),
        "agent": payload.get("agent"),
    }
    write_json(ckpt_dir / LATEST_POINTER, pointer)
    existing = sorted(
        (path for path in ckpt_dir.glob("step_*.ckpt") if path.stem[5:].isdigit()),
        key=lambda path: int(path.stem[5:]),
    )
    if keep > 0 and len(existing) > keep:
        for old in existing[:-keep]:
            if old.name != filename:
                with suppress(FileNotFoundError):
                    old.unlink()
    return target


def read_latest_pointer(attempt_path: Path) -> dict | None:
    """Read and minimally validate checkpoints/latest.json for an attempt."""
    pointer_path = attempt_path / CHECKPOINTS_DIR / LATEST_POINTER
    if not pointer_path.is_file():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(pointer, dict):
        return None
    if pointer.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return None
    frame = pointer.get("frame")
    filename = pointer.get("file")
    if type(frame) is not int or frame <= 0 or filename != f"step_{frame:06d}.ckpt":
        return None
    target = attempt_path / CHECKPOINTS_DIR / filename
    if target.is_symlink() or not target.is_file():
        return None
    return pointer


def load_checkpoint(attempt_path: Path, *, expected_state_layout: dict | None = None) -> dict:
    """Load and validate the latest checkpoint for an attempt."""
    pointer = read_latest_pointer(attempt_path)
    if pointer is None:
        raise CheckpointError(f"No valid checkpoint pointer in {attempt_path / CHECKPOINTS_DIR}")
    ckpt_path = attempt_path / CHECKPOINTS_DIR / pointer["file"]
    try:
        data = ckpt_path.read_bytes()
    except OSError as error:
        raise CheckpointError(f"Could not read checkpoint {ckpt_path}: {error}") from error
    payload = decode_checkpoint(data)
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise CheckpointError("Checkpoint missing meta section")
    if meta.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointError(f"Unsupported checkpoint schema version: {meta.get('schema_version')}")
    if meta.get("frame") != pointer["frame"] or meta["frame"] <= 0:
        raise CheckpointError(
            f"Checkpoint frame mismatch: pointer={pointer['frame']} payload={meta.get('frame')}"
        )
    if expected_state_layout is not None and meta.get("state_layout") != expected_state_layout:
        raise CheckpointLayoutMismatchError("Checkpoint state_layout does not match current scene")
    return payload


def find_resumable_attempt(root: Path, episode_index: int) -> tuple[Path, dict] | None:
    """Return the latest incomplete attempt and checkpoint pointer for an episode, if resumable."""
    parent = root / "attempts" / f"episode_{episode_index:06d}"
    if not parent.is_dir():
        return None
    candidates = sorted(path for path in parent.glob("recording_*") if path.is_dir())
    if not candidates:
        return None
    latest = candidates[-1]
    header_path = latest / "attempt.json"
    if not header_path.is_file():
        return None
    try:
        header = json.loads(header_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict):
        return None
    if header.get("complete") is True and header.get("reward_valid") is True:
        return None
    pointer = read_latest_pointer(latest)
    if pointer is None:
        return None
    return latest, pointer


def read_agent_session_state(attempt_path: Path) -> dict:
    """Read persisted agent session ID and latest usage summary for an attempt."""
    agent_dir = attempt_path / "agent"
    result: dict = {}
    session_path = agent_dir / "session.json"
    if session_path.is_file():
        with suppress(OSError, ValueError):
            data = json.loads(session_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in ("session_id", "thread_id", "harness"):
                    if isinstance(data.get(key), str):
                        result[key] = data[key]
    for name in ("usage_live.json", "usage.json"):
        usage_path = agent_dir / name
        if usage_path.is_file():
            with suppress(OSError, ValueError):
                usage = json.loads(usage_path.read_text(encoding="utf-8"))
                if isinstance(usage, dict):
                    result["usage"] = usage
                    break
    return result


def _encode_checkpoint_extra(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return msgpack.ExtType(BIGINT, str(value).encode("ascii"))
    if isinstance(value, (set, deque)):
        kind = "set" if isinstance(value, set) else "deque"
        return msgpack.ExtType(CONTAINER, pack_state((kind, list(value))))
    if isinstance(value, Path):
        return str(value)
    return encode_extra(value)


def _decode_checkpoint_extra(code, data):
    if code == BIGINT:
        return int(data.decode("ascii"))
    return decode_extra(code, data)
