"""Explicit bounded-validation contract; never changes the optimizer LR budget."""

from __future__ import annotations

from pathlib import Path


V12_CONTRACT = "dual_yam_sim_v1_2"
EPOCH_CONTRACTS = {V12_CONTRACT, "arx-x5-real"}


def memory_layout(profile: str = "native", revision: str = "original") -> tuple[int, int]:
    """Only an explicit new-data comparison may alter the micro/GA split."""
    if profile == "native":
        return 8, 8
    if profile == "micro4-ga16" and revision == "promptfix_20261101":
        return 4, 16
    raise ValueError("Unknown or unauthorized InternVLA memory comparison profile")


def epoch_checkpoint_steps(full_steps: int) -> tuple[int, ...]:
    if full_steps <= 0 or full_steps % 10:
        raise ValueError("The Dual-YAM checkpoint schedule requires ten epochs with equal numbers of updates")
    return tuple((full_steps // 10) * epoch for epoch in range(1, 11))


def validate_epoch_checkpoint_settings(
    contract: str, strict_epochs: int, group_sizes: tuple[int, ...], sample_count: int,
    full_steps: int, save_freq: int, initial_checkpoint: str, keep_checkpoints: int,
) -> tuple[int, ...]:
    """Bind save intervals to the actual native optimizer groups, not rough BS division."""
    if (contract not in EPOCH_CONTRACTS or strict_epochs != 10 or not group_sizes
            or any(size <= 0 for size in group_sizes) or sum(group_sizes) != sample_count):
        raise ValueError("Epoch checkpoints require complete optimizer groups for ten strict epochs")
    if (full_steps != strict_epochs * len(group_sizes) or save_freq != len(group_sizes)
            or initial_checkpoint != "0" or keep_checkpoints != 0):
        raise ValueError("epoch saves require one save per native epoch, all ten retained, no initial")
    return epoch_checkpoint_steps(full_steps)


def epoch_checkpoint_due(
    step: int, strict_epoch_completed: bool, epoch_index: int, updates_per_epoch: int,
    local_stop_after_updates: int = 0,
) -> bool:
    if step < 1 or updates_per_epoch < 1:
        raise ValueError("checkpoint boundary needs a positive completed optimizer update")
    boundary = step % updates_per_epoch == 0
    if boundary != strict_epoch_completed or (boundary and step != epoch_index * updates_per_epoch):
        raise ValueError("native sample/accumulation boundary differs from the epoch checkpoint schedule")
    return boundary or (local_stop_after_updates > 0 and step == local_stop_after_updates)


def hl_runtime_environment(
    inherited: dict[str, str], *, prefix: Path, ffmpeg: Path, cuda: Path, cache: Path,
) -> dict[str, str]:
    """Relocate runtime tools/caches, not checkpoint or normalization state."""
    env = inherited.copy()
    env["PATH"] = ":".join((str(prefix / "bin"), str(ffmpeg / "bin"), str(cuda / "bin"),
                            "/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin"))
    env["LD_LIBRARY_PATH"] = ":".join((str(ffmpeg / "lib"),
        str(prefix / "lib/python3.11/site-packages/torch/lib"), str(cuda / "lib64"), str(prefix / "lib")))
    env["LD_PRELOAD"] = ":".join((str(ffmpeg / "lib/libstdc++.so.6"), str(ffmpeg / "lib/libgcc_s.so.1")))
    for name, relative in {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "HF_DATASETS_CACHE": "hf_datasets", "TRANSFORMERS_CACHE": "transformers",
        "XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch_extensions",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor", "TRITON_CACHE_DIR": "triton",
        "UV_CACHE_DIR": "uv", "NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "matplotlib",
    }.items():
        env[name] = str(cache / relative)
    env["INTERNVLA_CACHE_ROOT"] = str(cache)
    env["INTERNVLA_HF_HOME"] = str(cache / "hf")
    env["PYTHONNOUSERSITE"] = "1"
    return env


def local_stop_limit(contract: str, local_validation: str, stop: str, full_steps: int) -> int:
    if local_validation not in {"0", "1"}:
        raise ValueError("INTERNVLA_LOCAL_VALIDATION must be 0 or 1")
    if not stop.isdecimal():
        raise ValueError("INTERNVLA_STOP_AFTER_UPDATES must be a non-negative integer")
    limit = int(stop)
    if local_validation == "1":
        if contract not in EPOCH_CONTRACTS or not 0 < limit < full_steps:
            raise ValueError("Local validation requires the Dual-YAM training dataset and a positive stop step below the full update count")
    elif limit:
        raise ValueError("stop_after_updates is permitted only in explicit local validation")
    return limit
