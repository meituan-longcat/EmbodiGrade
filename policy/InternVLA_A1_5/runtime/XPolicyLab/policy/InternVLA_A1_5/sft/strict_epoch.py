"""Finite, no-repeat eight-rank batches with deterministic resume positions."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


def global_microbatch_sizes(total_samples: int, world_size: int, per_rank_batch: int) -> tuple[int, ...]:
    """Cover every sample once, keeping every rank's microbatch in [1, batch]."""
    if world_size < 1 or per_rank_batch < 1 or total_samples < world_size:
        raise ValueError("strict epochs require positive dimensions and at least one sample per rank")
    capacity = world_size * per_rank_batch
    full, tail = divmod(total_samples, capacity)
    sizes = [capacity] * full
    if 0 < tail < world_size:
        # Borrow from the preceding full microstep so no rank is empty in the
        # final microstep. This does not duplicate or drop any sample.
        if not sizes:
            raise ValueError("cannot make a nonempty microbatch on every rank")
        sizes[-1] -= world_size - tail
        sizes.append(world_size)
    elif tail:
        sizes.append(tail)
    if sum(sizes) != total_samples or any(not world_size <= n <= capacity for n in sizes):
        raise AssertionError("strict microbatch partition is invalid")
    return tuple(sizes)


def optimizer_group_sizes(microbatch_sizes: tuple[int, ...], accumulation_steps: int) -> tuple[int, ...]:
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    return tuple(
        sum(microbatch_sizes[offset : offset + accumulation_steps])
        for offset in range(0, len(microbatch_sizes), accumulation_steps)
    )


class StrictEpochBatchSampler(Sampler[list[int]]):
    """Yield one deterministic, finite rank-local batch at a time."""

    def __init__(
        self, total_samples: int, rank: int, world_size: int,
        per_rank_batch: int, seed: int,
    ) -> None:
        if rank < 0 or rank >= world_size:
            raise ValueError(f"rank {rank} outside world size {world_size}")
        self.total_samples = total_samples
        self.rank = rank
        self.world_size = world_size
        self.per_rank_batch = per_rank_batch
        self.seed = seed
        self.epoch = 0
        self.start_microstep = 0
        self.global_sizes = global_microbatch_sizes(total_samples, world_size, per_rank_batch)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def set_start_microstep(self, microstep: int) -> None:
        if microstep < 0 or microstep > len(self.global_sizes):
            raise ValueError(f"invalid strict-epoch resume microstep {microstep}")
        self.start_microstep = microstep

    def __len__(self) -> int:
        return len(self.global_sizes)

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.total_samples, generator=generator).tolist()
        cursor = 0
        for microstep, global_size in enumerate(self.global_sizes):
            base, extra = divmod(global_size, self.world_size)
            local_size = base + int(self.rank < extra)
            local_offset = self.rank * base + min(self.rank, extra)
            if microstep >= self.start_microstep:
                yield order[cursor + local_offset : cursor + local_offset + local_size]
            cursor += global_size
        if cursor != self.total_samples:
            raise AssertionError("strict sampler did not consume the full epoch")


def optimizer_steps_per_epoch(total_samples: int, world_size: int, per_rank_batch: int,
                              accumulation_steps: int) -> int:
    microsteps = len(global_microbatch_sizes(total_samples, world_size, per_rank_batch))
    return math.ceil(microsteps / accumulation_steps)
