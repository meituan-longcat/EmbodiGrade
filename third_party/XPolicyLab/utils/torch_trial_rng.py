"""Isolate Torch sampling for one policy trial step."""

from contextlib import contextmanager
import hashlib

import torch


@contextmanager
def torch_trial_rng(device, namespace: str, policy_seed: int, step: int):
    """Restore CPU and the selected device's CUDA RNG after inference."""
    for name, value in (("policy_seed", policy_seed), ("step", step)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    key = f"{namespace}:{policy_seed}:{step}".encode("ascii")
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & ((1 << 63) - 1)
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        yield
