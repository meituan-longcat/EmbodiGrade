"""Binary OpenPI websocket protocol used by the reference closed-loop evaluator."""
import msgpack
import numpy as np
from websockets.sync.client import connect


def pack_numpy(value):
    if isinstance(value, np.ndarray) and value.dtype.kind in "buif":
        return {b"__ndarray__": True, b"shape": value.shape,
                b"dtype": value.dtype.str, b"data": value.tobytes()}
    raise TypeError(f"Unsupported OpenPI value: {type(value).__name__}")


def unpack_numpy(value):
    if b"__ndarray__" in value or b"__npgeneric__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind not in "buif":
            raise ValueError(f"Unsupported OpenPI array dtype: {dtype}")
        if b"__ndarray__" in value:
            return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"])
        return dtype.type(value[b"data"])
    return value


class OpenPiPolicyClient:
    def __init__(self, host, port, action_dim):
        self.action_dim = action_dim
        self.connection = connect(f"ws://{host}:{port}", compression=None, max_size=None)
        try:
            self.metadata = self.receive()
        except BaseException:
            self.close()
            raise

    def receive(self):
        frame = self.connection.recv(timeout=120)
        if isinstance(frame, str):
            raise RuntimeError(frame)
        return msgpack.unpackb(frame, object_hook=unpack_numpy)

    def request(self, message):
        self.connection.send(msgpack.packb(message, default=pack_numpy))
        return self.receive()

    def infer(self, observation):
        response = self.request(observation)
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        if actions.ndim == 1:
            actions = actions[None]
        if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions):
            raise ValueError(f"Expected [T, {self.action_dim}] OpenPI actions, got {actions.shape}")
        if not np.isfinite(actions).all():
            raise ValueError("OpenPI returned non-finite actions")
        return dict(response, actions=actions)

    def reset(self):
        if self.metadata.get("supports_reset"):
            self.request({"type": "reset"})

    def close(self):
        self.connection.close()
