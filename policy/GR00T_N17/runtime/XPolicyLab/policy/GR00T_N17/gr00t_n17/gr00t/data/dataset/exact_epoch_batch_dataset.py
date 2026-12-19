"""Finite, exactly-once epoch batches for a single GR00T sharded dataset.

The native sharder defines eligible action windows.  This dataset changes only
their sampling schedule: every eligible window is visited once per epoch, with
one nonempty (possibly short) batch on every rank at the epoch tail.  Workers
yield complete batches so PyTorch cannot combine the tail with the next epoch.
"""

from __future__ import annotations

import os

import numpy as np
import torch.distributed as dist
from torch.utils.data import IterableDataset, get_worker_info


class ExactEpochBatchDataset(IterableDataset):
    def __init__(
        self, native_mixture, *, epochs: int, per_rank_batch: int, expected_windows: int,
        gradient_accumulation_steps: int = 1, accumulation_contract: str | None = None,
    ):
        super().__init__()
        if len(native_mixture.datasets) != 1:
            raise ValueError("Exact epochs currently require one native sharded dataset")
        if epochs < 1 or per_rank_batch < 1:
            raise ValueError("epochs and per-rank batch must be positive")
        if gradient_accumulation_steps not in (1, 2):
            raise ValueError("Exact epochs support one accumulation step or two with the Dual-YAM schedule enabled")
        if gradient_accumulation_steps == 2 and accumulation_contract != "dual_yam_sim_v1_2":
            raise ValueError("accumulation 2 is opt-in for dual_yam_sim_v1_2 only")
        self.native_mixture = native_mixture
        self.source = native_mixture.datasets[0]
        self.seed = native_mixture.seed
        self.epochs = epochs
        self.per_rank_batch = per_rank_batch
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.accumulation_contract = accumulation_contract
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

        total = int(sum(self.source.shard_lengths))
        if total != expected_windows:
            raise ValueError(
                f"native synchronized action windows {total} differ from expected {expected_windows}"
            )
        self.eligible_windows = total
        self.global_micro_batch = self.world_size * per_rank_batch
        self.effective_global_batch = self.global_micro_batch * gradient_accumulation_steps
        self.full_optimizer_steps, tail = divmod(total, self.effective_global_batch)
        quotient, remainder = divmod(tail, self.world_size)
        self.optimizer_tail_by_rank = [quotient + (rank < remainder) for rank in range(self.world_size)]
        self.tail_by_rank = [
            count - (gradient_accumulation_steps - 1) * per_rank_batch
            for count in self.optimizer_tail_by_rank
        ] if tail else [0] * self.world_size
        if tail and not all(count > 0 for count in self.tail_by_rank):
            raise ValueError("exact epoch tail must have a nonempty final microbatch on every rank")
        self.optimizer_steps_per_epoch = self.full_optimizer_steps + int(bool(tail))
        self.total_optimizer_steps = self.optimizer_steps_per_epoch * epochs
        self.steps_per_epoch = self.optimizer_steps_per_epoch * gradient_accumulation_steps
        self.full_steps = self.steps_per_epoch - int(bool(tail))
        self.total_steps = self.steps_per_epoch * epochs
        self.start_step = 0
        self.start_optimizer_step = 0

        # Small integer metadata only.  The existing native loader still reads
        # each requested episode and applies the exact original processor.
        self.sample_refs = np.empty((total, 2), dtype=np.int32)
        self.group_ids_by_shard = []
        offset = 0
        for shard in self.source.sharded_episodes:
            groups = []
            for episode_index, step_indices in shard:
                count = len(step_indices)
                if count == 0:
                    continue
                ids = np.arange(offset, offset + count, dtype=np.int32)
                self.sample_refs[offset : offset + count, 0] = episode_index
                self.sample_refs[offset : offset + count, 1] = step_indices
                groups.append(ids)
                offset += count
            self.group_ids_by_shard.append(groups)
        if offset != total:
            raise AssertionError(f"native shard metadata has {offset} windows, expected {total}")

    def __len__(self):
        # DataLoader uses batch_size=None: one yielded item is one microbatch.
        return self.total_steps

    def get_dataset_statistics(self):
        return self.native_mixture.get_dataset_statistics()

    def get_initial_actions(self):
        return self.native_mixture.get_initial_actions()

    def reset_seed(self, seed: int):
        raise RuntimeError("Exact epoch training cannot resume by reseeding; use a new run")

    def resume_from_step(self, step: int):
        """Resume the exact sample order after a full optimizer checkpoint."""
        if not 0 <= step < self.total_optimizer_steps:
            raise ValueError(f"resume step {step} is outside [0, {self.total_optimizer_steps})")
        self.start_optimizer_step = step
        self.start_step = step * self.gradient_accumulation_steps

    def _epoch_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + epoch)
        order = np.empty(self.eligible_windows, dtype=np.int32)
        offset = 0
        for shard_index in rng.permutation(len(self.group_ids_by_shard)):
            groups = self.group_ids_by_shard[int(shard_index)]
            for group_index in rng.permutation(len(groups)):
                group = groups[int(group_index)]
                count = len(group)
                order[offset : offset + count] = rng.permutation(group)
                offset += count
        if offset != self.eligible_windows:
            raise AssertionError("exact epoch permutation omitted native windows")
        return order

    def _batch_ids(self, order: np.ndarray, step: int) -> np.ndarray:
        optimizer_step, micro_index = divmod(step, self.gradient_accumulation_steps)
        per_rank_update = self.per_rank_batch * self.gradient_accumulation_steps
        # Keep exactly the original effective-batch samples on each rank, then
        # split its original rank batch.  Do not reassign samples across ranks.
        if optimizer_step < self.full_optimizer_steps:
            offset = (
                (optimizer_step * self.world_size + self.rank) * per_rank_update
                + micro_index * self.per_rank_batch
            )
            return order[offset : offset + self.per_rank_batch]
        offset = (
            self.full_optimizer_steps * self.effective_global_batch
            + sum(self.optimizer_tail_by_rank[: self.rank])
            + micro_index * self.per_rank_batch
        )
        count = min(
            self.per_rank_batch,
            self.optimizer_tail_by_rank[self.rank] - micro_index * self.per_rank_batch,
        )
        return order[offset : offset + count]

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        num_workers = worker.num_workers if worker else 1
        cached_episode_index = None
        cached_episode_data = None
        for epoch in range(self.epochs):
            order = self._epoch_order(epoch)
            for step in range(self.steps_per_epoch):
                absolute_step = epoch * self.steps_per_epoch + step
                if absolute_step < self.start_step:
                    continue
                # DataLoader merges iterable workers in worker-id order.  On
                # resume the first remaining step must be assigned to worker
                # zero, even when the checkpoint step is not worker-aligned.
                if (absolute_step - self.start_step) % num_workers != worker_id:
                    continue
                batch = []
                for sample_id in self._batch_ids(order, step):
                    episode_index, step_index = map(int, self.sample_refs[int(sample_id)])
                    if episode_index != cached_episode_index:
                        cached_episode_data = self.source.episode_loader[episode_index]
                        cached_episode_index = episode_index
                    batch.append(self.source.get_datapoint(cached_episode_data, step_index))
                if not batch:
                    raise AssertionError("empty rank batch would desynchronize distributed training")
                yield batch

    def describe(self) -> dict:
        return {
            "eligible_windows": self.eligible_windows,
            "epochs": self.epochs,
            "world_size": self.world_size,
            "per_rank_batch": self.per_rank_batch,
            "steps_per_epoch": self.steps_per_epoch,
            "total_steps": self.total_steps,
            "accumulation_steps": self.gradient_accumulation_steps,
            "global_micro_batch": self.global_micro_batch,
            "effective_global_batch": self.effective_global_batch,
            "optimizer_steps_per_epoch": self.optimizer_steps_per_epoch,
            "total_optimizer_steps": self.total_optimizer_steps,
            "start_optimizer_step": self.start_optimizer_step,
            "start_micro_cursor": self.start_step,
            "tail_by_rank": self.tail_by_rank,
            "optimizer_tail_by_rank": self.optimizer_tail_by_rank,
            "seed": self.seed,
            "pid": os.getpid(),
        }
