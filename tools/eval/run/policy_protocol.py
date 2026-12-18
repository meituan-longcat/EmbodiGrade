"""EVA MessagePack serialization for policy observations."""

import msgpack
import numpy as np


def packb(value) -> bytes:
    """Serialize a msgpack value with the EVA NumPy extension."""
    return msgpack.packb(value, default=_pack_array)


def _pack_array(value):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value
