"""Read and recover evaluation recordings without loading the simulator."""

import json
import os
import struct
from collections import deque

import msgpack
import numpy as np

RECORD = struct.Struct("<QII")
ARRAY = 1
CONTAINER = 2
PARTICLE_ARRAY = 3
PARTICLE_STREAM = "particles.frames"
PARTICLE_MAGIC = b"EVAPART\x01"
PARTICLE_KEYFRAME_INTERVAL = 32


class ParticleCodec:
    """Predict each array from the last sample of the same field within a frame block."""

    def __init__(self):
        self.block = None
        self.previous = {}

    def begin(self, frame):
        block = frame // PARTICLE_KEYFRAME_INTERVAL
        if self.block != block:
            self.previous.clear()
            self.block = block

    def encode(self, key, value):
        dtype, shape = value.dtype.str, value.shape
        identity = key, dtype, shape
        current = value.ravel().view(np.uint8).reshape(value.size, value.itemsize)
        previous = self.previous.get(identity)
        self.previous[identity] = current
        delta = current if previous is None else np.bitwise_xor(current, previous)
        # Group the same byte of every element together before Zstandard compression.
        return msgpack.ExtType(PARTICLE_ARRAY, pack_state((key, dtype, shape, delta.T.tobytes())))

    def decode_extra(self, code, data):
        if code != PARTICLE_ARRAY:
            return decode_extra(code, data)
        key, dtype, shape, payload = msgpack.unpackb(data, use_list=False)
        identity = key, dtype, shape
        width = np.dtype(dtype).itemsize
        planes = np.frombuffer(payload, dtype=np.uint8).reshape(width, -1)
        current = np.empty((planes.shape[1], width), dtype=np.uint8)
        for lane, plane in enumerate(planes):
            current[:, lane] = plane
        if (previous := self.previous.get(identity)) is not None:
            np.bitwise_xor(current, previous, out=current)
        self.previous[identity] = current
        value = current.view(dtype).reshape(shape)
        value.flags.writeable = False
        return value


def read_events(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def recover_trajectory(attempt, header):
    """Rebuild the Parquet suffix from the synchronous per-frame action journal."""
    import pyarrow as pa  # noqa: PLC0415 Only for recording recovery.
    import pyarrow.parquet as pq  # noqa: PLC0415

    trial = header["trial"]
    dt = 1 / header["evaluation"]["control_hz"]
    for schema_path in attempt.glob("data/*.schema.arrow"):
        stem = schema_path.name.removesuffix(".schema.arrow")
        target = schema_path.with_name(f"{stem}.parquet")
        if target.exists():
            continue
        schema = pa.ipc.read_schema(pa.BufferReader(schema_path.read_bytes()))
        log = target.with_suffix(".actions.jsonl")
        temporary = target.with_suffix(".recovering")
        with temporary.open("wb") as stream:
            with pq.ParquetWriter(stream, schema, compression="zstd") as writer:
                rows = []
                for event in read_events(log):
                    frame = event["step"] - 1
                    row = dict(event)
                    row.update(
                        frame_index=frame,
                        episode_index=trial["episode_index"],
                        task_index=trial["task_index"],
                        index=event.get(
                            "index", trial["global_index_start"] + frame * trial.get("global_index_stride", 1)
                        ),
                    )
                    row["next.timestamp"] = (frame + 1) * dt
                    row["next.sim_state_json"] = json.dumps(event["next_sim_state"], separators=(",", ":"))
                    row["next.task_result_json"] = json.dumps(event["task_result"], separators=(",", ":"))
                    rows.append(row)
                    if len(rows) >= 128:
                        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                        rows.clear()
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            stream.flush()
            os.fdatasync(stream.fileno())
        temporary.replace(target)
        schema_path.unlink()
        for chunk in target.parent.glob(f"{stem}.part-*.parquet"):
            chunk.unlink()
    # A recording interrupted after its Parquet was finalized can still hold the journal.
    for log in attempt.glob("data/*.actions.jsonl"):
        if log.with_name(log.name.removesuffix(".actions.jsonl") + ".parquet").exists():
            log.unlink()


def encode_extra(value):
    if isinstance(value, np.ndarray):
        return msgpack.ExtType(ARRAY, msgpack.packb((value.dtype.str, value.shape, value.tobytes())))
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot encode recording value of type {type(value).__name__}")


def decode_extra(code, data):
    if code == ARRAY:
        dtype, shape, payload = msgpack.unpackb(data)
        return np.frombuffer(payload, dtype=dtype).reshape(shape)
    if code == CONTAINER:
        kind, items = msgpack.unpackb(data, ext_hook=decode_extra)
        if kind == "scalar":
            return items[0][()]
        return {"tuple": tuple, "deque": deque, "mapping": dict, "set": set}[kind](items)
    raise ValueError(f"Unknown state extension {code}")


def pack_state(value):
    return msgpack.packb(value, default=encode_extra, use_bin_type=True)


def read_frames(path):
    """Read only complete records. An interrupted append can leave a partial final record."""
    import pyarrow as pa  # noqa: PLC0415 Only when decompressing frames.

    particles = ParticleCodec()
    with path.open("rb") as stream:
        if path.name == PARTICLE_STREAM and stream.read(len(PARTICLE_MAGIC)) not in (b"", PARTICLE_MAGIC):
            raise ValueError(f"Unsupported particle stream format in {path}")
        previous = -1
        while header := stream.read(RECORD.size):
            if len(header) != RECORD.size:
                break
            frame, length, raw_length = RECORD.unpack(header)
            data = stream.read(length)
            if len(data) != length:
                break
            if frame <= previous:
                raise ValueError(f"Out-of-order frame {frame} in {path}")
            previous = frame
            decoded = pa.decompress(data, decompressed_size=raw_length, codec="zstd")
            particles.begin(frame)
            yield frame, msgpack.unpackb(decoded, ext_hook=particles.decode_extra)
