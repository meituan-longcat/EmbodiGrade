"""Deterministic sample-range planning for exact-epoch distributed training.

The official full-phase micro-batch and accumulation remain 8 and 4.  A final
partial optimizer batch runs separately with just enough micro-batches to
consume every real residual sample after a full-state checkpoint resume; no
sample padding or silent duplication is permitted.
"""

from __future__ import annotations

from dataclasses import dataclass

EPOCH_CHECKPOINT_PROTOCOL = "dual_yam_v12_epoch_v1"


@dataclass(frozen=True)
class ExactEpochPlan:
    source_samples: int
    epochs: int
    world_size: int
    micro_batch: int = 8
    accumulation: int = 4
    tail_micro_batch: int | None = None

    def __post_init__(self) -> None:
        if min(self.source_samples, self.epochs, self.world_size, self.micro_batch, self.accumulation) < 1:
            raise ValueError("all exact-epoch planning parameters must be positive")
        if self.tail_micro_batch is not None and self.tail_micro_batch < 1:
            raise ValueError("tail micro-batch size must be positive")

    @property
    def total_samples(self) -> int:
        return self.source_samples * self.epochs

    @property
    def global_batch(self) -> int:
        return self.world_size * self.micro_batch * self.accumulation

    @property
    def full_steps(self) -> int:
        return self.total_samples // self.global_batch

    @property
    def full_samples(self) -> int:
        return self.full_steps * self.global_batch

    @property
    def tail_samples(self) -> int:
        return self.total_samples - self.full_samples

    @property
    def tail_accumulation(self) -> int:
        """Number of no-padding micro-batches in the one tail optimizer update."""
        if self.tail_samples == 0:
            return 0
        global_tail_micro_batch = self.world_size * self.tail_batch_size
        return (self.tail_samples + global_tail_micro_batch - 1) // (
            global_tail_micro_batch
        )

    @property
    def tail_batch_size(self) -> int:
        return self.micro_batch if self.tail_micro_batch is None else self.tail_micro_batch

    def sample_range(self, phase: str, *, completed_full_steps: int = 0) -> tuple[int, int]:
        if phase == "full":
            if not 0 <= completed_full_steps <= self.full_steps:
                raise ValueError("completed_full_steps is outside the full phase")
            return completed_full_steps * self.global_batch, self.full_samples
        if phase == "tail":
            if completed_full_steps != self.full_steps:
                raise ValueError("tail requires a checkpoint after every full optimizer step")
            if self.tail_samples == 0:
                raise ValueError("there is no tail optimizer update")
            if self.tail_samples < self.world_size:
                raise ValueError("tail has fewer real samples than ranks; no zero-sample rank allowed")
            return self.full_samples, self.total_samples
        raise ValueError(f"unknown exact-epoch phase: {phase!r}")

    def rank_indices(self, phase: str, rank: int, *, completed_full_steps: int = 0) -> range:
        if not 0 <= rank < self.world_size:
            raise ValueError("rank is outside world size")
        start, stop = self.sample_range(phase, completed_full_steps=completed_full_steps)
        return range(start + rank, stop, self.world_size)


def cumulative_epoch_checkpoint_steps(plan: ExactEpochPlan) -> tuple[int, ...]:
    """First optimizer boundary covering each true cumulative epoch boundary.

    This schedules observation/saving only. It does not truncate/restart batches,
    pad samples, change the continuous sampler, or add optimizer updates. The
    final partial update, when present, contains only its real residual samples.
    """
    steps = tuple((epoch * plan.source_samples + plan.global_batch - 1) // plan.global_batch
                  for epoch in range(1, plan.epochs + 1))
    if len(set(steps)) != len(steps):
        raise ValueError("distinct epoch checkpoints require at least one optimizer boundary per epoch")
    return steps


def epoch_checkpoint_name(plan: ExactEpochPlan, epoch: int) -> str:
    if not 1 <= epoch <= plan.epochs:
        raise ValueError("checkpoint epoch is outside the training budget")
    step = cumulative_epoch_checkpoint_steps(plan)[epoch - 1]
    return "last.ckpt" if epoch == plan.epochs else f"epoch_{epoch:02d}_step_{step:08d}.ckpt"


class ExactRangeSampler:
    """No-padding sampler whose reported length matches Lightning's loop cursor.

    After a full-state resume, Lightning restores the number of batches already
    processed in the current epoch.  The iterator must yield only the remaining
    real indices, but ``len(dataloader)`` must include that restored cursor.
    This applies to both the full phase and its separately sized tail phase.
    Reporting only the remaining length makes Lightning end the epoch early
    and replay the beginning of this sliced sampler.
    """

    def __init__(self, plan: ExactEpochPlan, phase: str, rank: int, *, completed_full_steps: int = 0):
        self.indices = plan.rank_indices(phase, rank, completed_full_steps=completed_full_steps)
        if phase == "full":
            self.reported_length = len(plan.rank_indices("full", rank))
        else:
            # Lightning restores the full phase's batch cursor from its
            # checkpoint.  Report an epoch long enough for that cursor plus
            # the real tail batches, while yielding only the unsampled tail.
            # Otherwise it consumes the first tail batch to finish the old
            # epoch, then replays the tail at batch index zero.
            full_micro_batches = plan.full_steps * plan.accumulation
            self.reported_length = (
                full_micro_batches * plan.tail_batch_size + len(self.indices)
            )

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return self.reported_length


@dataclass
class ExactTailProgress:
    """Fail closed unless one optimizer update consumes the complete no-pad tail."""

    total_samples: int
    micro_batches: int
    global_micro_batch: int
    seen_samples: int = 0
    seen_micro_batches: int = 0

    def __post_init__(self) -> None:
        if min(self.total_samples, self.micro_batches, self.global_micro_batch) < 1:
            raise ValueError("exact tail progress requires positive counts")
        expected = (self.total_samples + self.global_micro_batch - 1) // self.global_micro_batch
        if self.micro_batches != expected:
            raise ValueError(f"tail needs {expected} micro-batches, got {self.micro_batches}")

    def observe(self, global_samples: int) -> None:
        if self.seen_micro_batches >= self.micro_batches:
            raise RuntimeError("exact tail received an extra micro-batch")
        expected = min(self.global_micro_batch, self.total_samples - self.seen_samples)
        if global_samples != expected:
            raise RuntimeError(
                f"exact tail micro-batch has {global_samples} real samples, expected {expected}"
            )
        self.seen_samples += global_samples
        self.seen_micro_batches += 1

    def assert_complete(self) -> None:
        if (self.seen_samples, self.seen_micro_batches) != (self.total_samples, self.micro_batches):
            raise RuntimeError(
                f"exact tail consumed {self.seen_samples}/{self.total_samples} samples in "
                f"{self.seen_micro_batches}/{self.micro_batches} micro-batches"
            )


def tail_rank_loss_scale(
    local_samples: int,
    world_size: int,
    total_samples: int,
    tail_accumulation: int,
    full_accumulation: int,
) -> float:
    """Match the completed full phase's effective native gradient scale.

    The native Lightning/ZeRO-2 return-dict path has been measured on GPU: a
    GAS=G update of G equal micro-batches has net gradient scale 1/G**2
    against their ordinary mean.  Weight the real tail samples while keeping
    that already-trained full-phase scale (G=full_accumulation).  This does
    not claim equivalence to one giant native forward: XR1 normalizes some
    masked losses within each micro-batch.
    """
    if (min(local_samples, world_size, total_samples, tail_accumulation, full_accumulation) < 1
            or local_samples > total_samples):
        raise ValueError("tail loss scale requires positive sample/world/accumulation counts")
    return (
        local_samples * world_size * tail_accumulation**3
        / (total_samples * full_accumulation**2)
    )
