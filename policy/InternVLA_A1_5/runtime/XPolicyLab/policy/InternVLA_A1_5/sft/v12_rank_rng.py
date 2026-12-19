"""Optionally save the RNG state of each Dual-YAM training rank."""

from __future__ import annotations

import json
from pathlib import Path


SCHEMA = "internvla_v12_rank_rng_v1"
REQUIRED_KEYS = {"py_rng_version", "py_rng_state", "np_rng_state_values",
                 "np_rng_state_index", "np_rng_has_gauss", "np_rng_cached_gaussian",
                 "torch_rng_state"}


def gather_rank_rng_states(expected_world_size: int) -> list[dict]:
    """Every rank calls before the main-only checkpoint block; consumes no RNG."""
    import torch.distributed as dist
    from lerobot.utils.random_utils import serialize_rng_state

    if not dist.is_initialized() or dist.get_world_size() != expected_world_size:
        raise ValueError("per-rank RNG capture requires the expected initialized process group")
    state = {name: value.detach().cpu().clone() for name, value in serialize_rng_state().items()}
    record = {"rank": dist.get_rank(), "state": state}
    records = [None] * expected_world_size
    dist.all_gather_object(records, record)
    if [item["rank"] for item in records] != list(range(expected_world_size)):
        raise ValueError("per-rank RNG collective returned an incomplete or reordered rank set")
    return records


def save_rank_rng_states(checkpoint: Path, step: int, records: list[dict], world_size: int) -> None:
    """Rank zero writes all ranks into the same not-yet-published staging tree."""
    from safetensors.torch import save_file

    if len(records) != world_size or [record["rank"] for record in records] != list(range(world_size)):
        raise ValueError("cannot publish an incomplete per-rank RNG set")
    directory = checkpoint / "training_state"
    directory.mkdir(parents=True, exist_ok=True)
    files = [f"rng_state_rank_{rank}.safetensors" for rank in range(world_size)]
    for filename, record in zip(files, records):
        if not REQUIRED_KEYS.issubset(record["state"]):
            raise ValueError("rank RNG state lacks native Python/numpy/torch components")
        destination = directory / filename
        if destination.exists():
            raise FileExistsError(destination)
        save_file(record["state"], destination)
    manifest = directory / "rank_rng_manifest.json"
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump({"schema": SCHEMA, "world_size": world_size, "optimizer_step": step,
                   "rank_files": files}, stream, indent=2)


def verify_rank_rng_states(checkpoint: Path, step: int, world_size: int, *, require_cuda: bool = False) -> None:
    """All files are mandatory; never fall back to the native rank-zero RNG."""
    from safetensors import safe_open

    directory = checkpoint / "training_state"
    expected = {"schema": SCHEMA, "world_size": world_size, "optimizer_step": step,
                "rank_files": [f"rng_state_rank_{rank}.safetensors" for rank in range(world_size)]}
    manifest = directory / "rank_rng_manifest.json"
    if manifest.is_symlink() or json.loads(manifest.read_text(encoding="utf-8")) != expected:
        raise ValueError("per-rank RNG manifest differs from this checkpoint/world/step")
    required = REQUIRED_KEYS | ({"torch_cuda_rng_state"} if require_cuda else set())
    for filename in expected["rank_files"]:
        path = directory / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"missing, empty or symlink per-rank RNG state: {path}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            if not required.issubset(tensors.keys()):
                raise ValueError(f"incomplete Python/numpy/torch/CUDA RNG state: {path}")


def restore_rank_rng_state(checkpoint: Path, step: int, rank: int, world_size: int) -> None:
    import torch
    from safetensors.torch import load_file
    from lerobot.utils.random_utils import deserialize_rng_state

    if not 0 <= rank < world_size:
        raise ValueError("rank is outside the saved RNG world")
    verify_rank_rng_states(checkpoint, step, world_size, require_cuda=torch.cuda.is_available())
    state = load_file(checkpoint / "training_state" / f"rng_state_rank_{rank}.safetensors")
    deserialize_rng_state(state)
