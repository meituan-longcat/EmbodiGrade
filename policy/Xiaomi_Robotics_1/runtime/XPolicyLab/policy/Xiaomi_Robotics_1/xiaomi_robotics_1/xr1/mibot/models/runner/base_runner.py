# Copyright (C) 2026 Xiaomi Corporation.
from importlib import import_module
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
from lightning import LightningModule
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler as LRScheduler

from transformers.utils import logging

from mibot.models import MIMODEL
from mibot.data.exact_epoch import ExactTailProgress, tail_rank_loss_scale

logger = logging.get_logger(__name__)


@MIMODEL.register_module()
class BaseRunner(LightningModule):
    def __init__(self, params: Dict[str, Any]):
        super().__init__()
        self._pretrained: Optional[str] = params.get("pretrained")
        self._model: Dict[str, Any] = params.get("model")
        self._optimizer: Dict[str, Any] = params.get("optimizer")
        self._scheduler: Optional[Dict[str, Any]] = params.get("scheduler")
        # Only the final no-padding exact-epoch optimizer update uses this.
        # DeepSpeed averages rank gradients, so uneven rank micro-batches must
        # be reweighted to the mean over all real residual samples.
        self._exact_tail_total_samples = int(params.get("exact_tail_total_samples", 0))
        self._exact_tail_progress: Optional[ExactTailProgress] = None

    def configure_model(self) -> None:
        self.model = MIMODEL.build(self._model)

        if self._pretrained:
            ckpt = torch.load(
                self._pretrained,
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )
            info = self.load_state_dict(ckpt["module"], strict=False)
            if info.missing_keys or info.unexpected_keys:
                raise RuntimeError(f"Checkpoint does not match the configured model: {info}")
            logger.info(f"Loaded pretrained model from {self._pretrained}: {info}")

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.build_optimizer(self._optimizer, self.named_parameters())
        scheduler = self.build_scheduler(self._scheduler, optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    @staticmethod
    def build_optimizer(cfg: Dict[str, Any], parameters: Iterator[Tuple[str, torch.Tensor]]) -> Optimizer:
        module_params = cfg.get("params", {})
        parameters = list(parameters)

        no_decay = [
            "bias",
            "norm",
            "Norm",
            "ln",
            "Ln",
            "rotary_emb",
            "adaln",
        ]

        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in parameters if not any(nd in n.lower() for nd in no_decay) and p.requires_grad],
                "weight_decay": module_params.get("weight_decay", 0.1),
            },
            {
                "params": [p for n, p in parameters if any(nd in n.lower() for nd in no_decay) and p.requires_grad],
                "weight_decay": 0.0,
            },
        ]

        module_type = cfg["type"]
        module_name, class_name = module_type.rsplit(".", 1)
        module = import_module(module_name)
        optimizer_class = getattr(module, class_name)

        return optimizer_class(optimizer_grouped_parameters, **module_params)

    @staticmethod
    def build_scheduler(cfg: Optional[Dict[str, Any]], optimizer: Optimizer) -> Optional[LRScheduler]:
        if cfg is None:
            return None

        module_type = cfg["type"]
        module_params = cfg.get("params", {})
        module_name, class_name = module_type.rsplit(".", 1)
        module = import_module(module_name)
        scheduler_class = getattr(module, class_name)

        return scheduler_class(optimizer, **module_params)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        self.log("train/token", batch["input_ids"].shape[1])
        # xr1.forward consumes action via batch.pop("action").  Capture the
        # real tail-batch cardinality before forwarding so the rank-weighted
        # loss uses the samples actually presented to the model.
        tail_samples = int(batch["action"].shape[0]) if self._exact_tail_total_samples else 0
        tail_device = batch["action"].device if self._exact_tail_total_samples else None
        loss_dict = self.model(batch, return_loss=True)
        if self._exact_tail_total_samples:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError("exact tail loss requires an initialized distributed process group")
            world_size = torch.distributed.get_world_size()
            accumulation = int(self.trainer.accumulate_grad_batches)
            datamodule = self.trainer.datamodule
            global_micro_batch = world_size * int(datamodule.train_batch_size)
            full_accumulation = int(
                datamodule.params.train_datasets.get("gradient_accumulation_steps", 0)
            )
            if self._exact_tail_progress is None:
                self._exact_tail_progress = ExactTailProgress(
                    self._exact_tail_total_samples, accumulation, global_micro_batch
                )
            total = torch.tensor(tail_samples, device=tail_device, dtype=torch.long)
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
            self._exact_tail_progress.observe(int(total.item()))
            scale = tail_rank_loss_scale(
                tail_samples, world_size, self._exact_tail_total_samples,
                accumulation, full_accumulation,
            )
            loss_dict["loss"] = loss_dict["loss"] * scale
        for loss_name, loss_value in loss_dict.items():
            self.log(f"train/{loss_name}", loss_value.detach())
        self.log("lr", self.optimizers().param_groups[0]["lr"])
        return loss_dict

    def assert_exact_tail_complete(self) -> None:
        if self._exact_tail_total_samples:
            if self._exact_tail_progress is None:
                raise RuntimeError("exact tail produced no micro-batches")
            self._exact_tail_progress.assert_complete()
