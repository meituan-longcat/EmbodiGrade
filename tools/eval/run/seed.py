"""Process startup and deterministic simulation library settings."""

import os
import random
import sys

DEFAULT_SIMULATION_SEED = 0
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_MAX_SEED = 2**32 - 1


def bootstrap_simulation_seed(seed: int | None = None) -> int:
    """Set startup environment and strict non-Replicator libraries before Newton initialization."""
    seed = ensure_process_seed_environment(seed)
    return configure_simulation_seed(seed)


def configure_simulation_seed(seed: int | None = None) -> int:
    """Seed Python, NumPy, Torch, and Warp."""
    seed = normalize_simulation_seed(seed)
    expected = {
        "PYTHONHASHSEED": str(seed),
        "CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE_CONFIG,
    }
    mismatched = [name for name, value in expected.items() if os.environ.get(name) != value]
    if mismatched:
        raise RuntimeError(
            "simulation seed bootstrap is required before importing the simulator; "
            f"environment mismatch: {', '.join(mismatched)}"
        )

    import numpy as np  # noqa: PLC0415 (a) Load NumPy only when seeding the simulator.
    import torch  # noqa: PLC0415 (a) Load CUDA dependencies only when seeding the simulator.
    import warp as wp  # noqa: PLC0415 (a) Load Warp only when seeding the simulator.

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    wp.rand_init(seed)
    return seed


def normalize_simulation_seed(seed: int | None = None) -> int:
    """Return the single supported simulation seed, defaulting to zero."""
    if seed is None:
        return DEFAULT_SIMULATION_SEED
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"simulation_seed must be an integer in [0, {_MAX_SEED}]")
    return seed


def ensure_process_seed_environment(seed: int | None = None) -> int:
    """Restart once so hash and CUDA determinism settings precede Python and CUDA."""
    seed = normalize_simulation_seed(seed)
    expected = {
        "PYTHONHASHSEED": str(seed),
        "CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE_CONFIG,
    }
    if all(os.environ.get(name) == value for name, value in expected.items()):
        return seed
    environment = os.environ.copy()
    environment.update(expected)
    os.execvpe(sys.executable, [sys.executable, *sys.orig_argv[1:]], environment)
