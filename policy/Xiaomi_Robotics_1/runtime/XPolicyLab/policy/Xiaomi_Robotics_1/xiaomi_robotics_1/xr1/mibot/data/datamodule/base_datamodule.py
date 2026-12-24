# Copyright (C) 2026 Xiaomi Corporation.
from copy import deepcopy
from time import perf_counter

from lightning import LightningDataModule
from mmengine import Config, DATASETS
from torch.utils.data import DataLoader, DistributedSampler

from mibot.data.collate.custom_collate import CustomCollate
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.data.exact_epoch import ExactEpochPlan, ExactRangeSampler


class TimedDataLoader(DataLoader):
    """Measure the main process's wait for each native prefetched batch."""

    def __iter__(self):
        iterator = super().__iter__()
        while True:
            started = perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            self.last_data_wait_seconds = perf_counter() - started
            yield batch


@DATASETS.register_module()
class BaseDataModule(LightningDataModule):
    def __init__(self, params: Config) -> None:
        super().__init__()
        self.params: Config = params
        self.batch_size: int = params.train_datasets.get("batch_size", 16)
        self.exact_epochs = int(params.train_datasets.get("exact_epochs", 0))
        self.exact_phase = str(params.train_datasets.get("exact_phase", ""))
        self.tail_batch_size = int(params.train_datasets.get("exact_tail_batch_size", self.batch_size))
        self.train_batch_size = self.tail_batch_size if self.exact_phase == "tail" else self.batch_size
        self.collate_fn = CustomCollate(strict_no_drop=self.exact_epochs > 0)
        self.train_set = None

    def setup(self, stage=None) -> None:
        if stage in (None, "fit") and self.train_set is None:
            self.train_set = JsonDataset(deepcopy(self.params))

    def train_dataloader(self) -> DataLoader:
        if self.train_set is None:
            self.setup("fit")
        if self.exact_epochs > 0:
            import torch.distributed as dist

            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError("exact epochs require an initialized distributed process group")
            plan = ExactEpochPlan(
                self.train_set.source_sample_count, self.exact_epochs,
                dist.get_world_size(), self.batch_size,
                int(self.params.train_datasets.get("gradient_accumulation_steps", 4)),
                self.tail_batch_size,
            )
            phase = self.exact_phase
            completed = int(self.params.train_datasets.get("completed_full_steps", 0))
            sampler = ExactRangeSampler(plan, phase, dist.get_rank(), completed_full_steps=completed)
            if phase == "full" and len(sampler.indices) % self.batch_size:
                raise RuntimeError("full exact-epoch phase must end on a micro-batch boundary")
            if phase == "tail":
                rank_micro_batches = (len(sampler.indices) + self.train_batch_size - 1) // self.train_batch_size
                if rank_micro_batches != plan.tail_accumulation:
                    raise RuntimeError("exact tail micro-batch count differs across ranks")
        else:
            sampler = DistributedSampler(self.train_set, shuffle=True, seed=42)
        self.train_loader = TimedDataLoader(
            self.train_set,
            batch_size=self.train_batch_size,
            sampler=sampler,
            num_workers=8,
            prefetch_factor=4,
            collate_fn=self.collate_fn,
            persistent_workers=True,
            pin_memory=True,
        )
        if self.exact_phase == "tail":
            expected_batches = plan.full_steps * plan.accumulation + plan.tail_accumulation
            if len(self.train_loader) != expected_batches:
                raise RuntimeError(
                    f"exact tail loader reports {len(self.train_loader)} batches, "
                    f"expected restored cursor plus tail: {expected_batches}"
                )
        return self.train_loader
