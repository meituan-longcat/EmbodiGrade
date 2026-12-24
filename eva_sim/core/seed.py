"""Process-wide deterministic settings for the EmbodiGrade simulation."""

from __future__ import annotations

import os
import random
import sys

DEFAULT_SIMULATION_SEED = 0
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_MAX_SEED = 2**32 - 1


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


def configure_simulation_seed(
    seed: int | None = None,
    *,
    replicator: bool = True,
) -> int:
    """Seed Python, NumPy, Torch, and optionally Replicator strictly."""
    seed = normalize_simulation_seed(seed)
    expected = {
        "PYTHONHASHSEED": str(seed),
        "CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE_CONFIG,
    }
    mismatched = [
        name for name, value in expected.items() if os.environ.get(name) != value
    ]
    if mismatched:
        raise RuntimeError(
            "simulation seed bootstrap is required before importing the simulator; "
            f"environment mismatch: {', '.join(mismatched)}"
        )

    # Keep argument validation usable without loading numerical or simulator libraries.
    import numpy as np
    import torch
    import warp as wp

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    wp.rand_init(seed)
    if replicator:
        import carb.settings

        # Set the RNG's source setting before any Replicator graph or sampler exists.
        # The SDK setter skips unset zero and otherwise tries to build a graph too early.
        carb.settings.get_settings().set_int("/omni/replicator/globalSeed", seed)
        if "omni.replicator.core" in sys.modules:
            import omni.graph.core as og
            from omni.replicator.core.scripts.utils import utils

            # Camera initialization owns graph creation; physics-only runs have none.
            graph = og.Controller().graph(utils.GRAPH_PATH)
            if graph:
                initialize_replicator_seed(seed)
    return seed


def bootstrap_simulation_seed(seed: int | None = None) -> int:
    """Set startup environment and strict non-Replicator libraries before AppLauncher."""
    seed = ensure_process_seed_environment(seed)
    return configure_simulation_seed(seed, replicator=False)


def initialize_replicator_seed(seed: int) -> None:
    """Initialize Replicator's graph only after the rendering stage is ready."""
    import omni.graph.core as og
    from omni.replicator.core.scripts.utils import utils

    graph = utils.get_graph()
    variable = graph.find_variable("globalSeed")
    if not variable:
        graph.create_variable("globalSeed", og.Type(og.BaseDataType.INT64))
        variable = graph.find_variable("globalSeed")
    variable.set(graph.get_default_graph_context(), seed)


__all__ = [
    "CUBLAS_WORKSPACE_CONFIG",
    "DEFAULT_SIMULATION_SEED",
    "bootstrap_simulation_seed",
    "configure_simulation_seed",
    "ensure_process_seed_environment",
    "initialize_replicator_seed",
    "normalize_simulation_seed",
]
