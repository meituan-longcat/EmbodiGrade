# Copyright (C) 2026 Xiaomi Corporation.
import json
import hashlib
import logging
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, ModelSummary
from lightning.pytorch.loggers import WandbLogger

from mmengine import Config, DATASETS
from omegaconf import DictConfig
from mibot.models import MIMODEL

from mibot.utils.cfg_utils import helper

import mibot.data
from mibot.data.exact_checkpoint import ExactEpochCheckpoint, validate_exact_checkpoint
from mibot.data.exact_epoch import ExactEpochPlan

warnings.filterwarnings("ignore")

FORMAL_DUAL_YAM_CORPORA = {
    "real_robot": (1054, 491114, 19184, 36),
    "eva_sim": (969, 469699, 18347, 158),
}


class OptimizerStepTiming(Callback):
    """Persist one rank-zero wall-clock timing record per optimizer step."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = Path(output_dir)
        self.started_at = None
        self.loop_started_at = None
        self.last_step = 0
        self.records = []
        self.accumulated_data_wait_seconds = 0.0
        self.accumulated_selected_samples = 0
        self.accumulated_micro_batches = 0

    @staticmethod
    def _synchronize() -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_train_start(self, trainer, pl_module) -> None:
        # A restored optimizer step is not a new update.  Without this, the
        # first post-resume micro-batch is mislabeled as the checkpoint step.
        self.last_step = int(trainer.global_step)
        if trainer.is_global_zero:
            self._synchronize()
            self.loop_started_at = time.perf_counter()
            if os.environ.get("MIBOT_GATE_START_FILE"):
                marker = Path(os.environ["MIBOT_GATE_START_FILE"])
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(str(time.monotonic_ns()) + "\n", encoding="utf-8")

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        if trainer.is_global_zero:
            loader = getattr(trainer.datamodule, "train_loader", None)
            self.accumulated_data_wait_seconds += getattr(loader, "last_data_wait_seconds", 0.0)
            self.accumulated_selected_samples += int(batch["action"].shape[0])
            self.accumulated_micro_batches += 1
        if trainer.is_global_zero and self.started_at is None:
            self._synchronize()
            self.started_at = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = int(trainer.global_step)
        if not trainer.is_global_zero or step <= self.last_step or self.started_at is None:
            return
        self._synchronize()
        completed_at_monotonic_ns = time.monotonic_ns()
        metrics = {}
        for name, value in trainer.callback_metrics.items():
            if hasattr(value, "detach") and value.numel() == 1:
                metrics[str(name)] = float(value.detach().cpu())
        record = {
            "optimizer_step": step,
            "seconds": time.perf_counter() - self.started_at,
            "completed_at_monotonic_ns": completed_at_monotonic_ns,
            "data_wait_seconds": self.accumulated_data_wait_seconds,
            "selected_samples": self.accumulated_selected_samples,
            "micro_batches": self.accumulated_micro_batches,
            "metrics": metrics,
        }
        self.records.append(record)
        self.last_step = step
        self.started_at = None
        self.accumulated_data_wait_seconds = 0.0
        self.accumulated_selected_samples = 0
        self.accumulated_micro_batches = 0
        path = self.output_dir / "optimizer_step_timing.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def on_train_end(self, trainer, pl_module) -> None:
        if not trainer.is_global_zero:
            return
        seconds = [record["seconds"] for record in self.records]
        summary = {
            "optimizer_steps": int(trainer.global_step),
            "timed_optimizer_steps": len(seconds),
            "mean_seconds_per_optimizer_step": sum(seconds) / len(seconds) if seconds else None,
            "mean_data_wait_seconds_per_optimizer_step": (
                sum(record["data_wait_seconds"] for record in self.records) / len(self.records)
                if self.records else None
            ),
            "mean_selected_samples_per_optimizer_step": (
                sum(record["selected_samples"] for record in self.records) / len(self.records)
                if self.records else None
            ),
            "steady_mean_seconds_per_optimizer_step": (
                sum(seconds[1:]) / len(seconds[1:]) if len(seconds) > 1 else None
            ),
            "training_loop_seconds": (
                time.perf_counter() - self.loop_started_at
                if self.loop_started_at is not None
                else None
            ),
            "first_metrics": self.records[0]["metrics"] if self.records else {},
            "final_metrics": self.records[-1]["metrics"] if self.records else {},
        }
        (self.output_dir / "training_timing.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


class ExactSampleTrace(Callback):
    """Record only consumed batch positions in the bounded local gate."""

    def __init__(self, output_dir: str, phase: str) -> None:
        self.output_dir = Path(output_dir)
        self.phase = phase

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        positions = batch.pop("_exact_position")
        if positions.numel() != batch["action"].shape[0]:
            raise RuntimeError("sample trace count differs from consumed action batch")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"rank_{trainer.global_rank}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "phase": self.phase,
                "global_step_before_batch": int(trainer.global_step),
                "positions": positions.tolist(),
            }) + "\n")


def prepare(cfg: Dict[str, Any]) -> Tuple[Config, LightningDataModule, LightningModule, List[Any]]:
    cfg: Config = helper(cfg)
    exact_data = cfg.data.params.train_datasets
    exact_epochs = int(exact_data.get("exact_epochs", 0))
    if exact_epochs > 0:
        # Lightning otherwise replaces our no-padding sampler with its own
        # DistributedSampler, which duplicates the final real samples.
        cfg.trainer["use_distributed_sampler"] = False
    datamodule: LightningDataModule = DATASETS.build(cfg.data)
    exact_callback = None
    if exact_epochs > 0:
        datamodule.setup("fit")
        world_size = int(os.environ.get("WORLD_SIZE", "0"))
        if world_size < 1 or int(cfg.trainer.num_nodes) != 1:
            raise RuntimeError("exact-epoch training requires a single-node torchrun WORLD_SIZE")
        plan = ExactEpochPlan(
            datamodule.train_set.source_sample_count, exact_epochs, world_size,
            tail_micro_batch=int(exact_data.get("exact_tail_batch_size", 8)),
        )
        phase = str(exact_data.get("exact_phase", ""))
        completed = int(exact_data.get("completed_full_steps", 0))
        checkpoint_path = cfg.trainer.get("ckpt_path")
        accumulation = int(cfg.trainer.get("accumulate_grad_batches", 0))
        local_gate_mode = os.environ.get("MIBOT_EXACT_LOCAL_GATE", "0")
        if local_gate_mode not in {"0", "1"}:
            raise RuntimeError("MIBOT_EXACT_LOCAL_GATE must be 0 or 1")
        local_gate = local_gate_mode == "1"
        if int(exact_data.batch_size) != 8 or plan.tail_samples < world_size:
            raise RuntimeError("Xiaomi exact recipe requires micro 8 and a viable tail")
        if int(exact_data.get("gradient_accumulation_steps", 4)) != plan.accumulation:
            raise RuntimeError("Xiaomi exact recipe requires native full accumulation=4")
        data_paths = list(exact_data.get("paths", []))
        if len(data_paths) != 1:
            raise RuntimeError("exact-epoch training requires exactly one converted TRAIN data path")
        data_root = Path(data_paths[0]).resolve(strict=True).parent
        provenance = json.loads((data_root / "train_provenance.json").read_text(encoding="utf-8"))
        domain = provenance.get("domain")
        dataset_contract = os.environ.get('MIBOT_DUAL_YAM_DATASET_CONTRACT', 'dual_yam_generalization_v1')
        v12 = dataset_contract in {'dual_yam_sim_v1_2', 'arx-x5-real'}
        if not v12 and dataset_contract != 'dual_yam_generalization_v1':
            raise RuntimeError('unknown explicit Xiaomi dual_yam dataset contract')
        validation_stop_after = None
        checkpoint_protocol = None
        if os.environ.get('MIBOT_V12_VALIDATION_STOP_AFTER'):
            if not v12:
                raise RuntimeError('The Dual-YAM validation stop is unavailable for legacy runs')
            validation_stop_after = int(os.environ['MIBOT_V12_VALIDATION_STOP_AFTER'])
        if local_gate:
            if (world_size != 4 or exact_epochs != 1 or plan.source_samples != 1295
                    or plan.full_steps != 10 or plan.tail_samples != 15
                    or not Path(cfg.trainer.default_root_dir).is_relative_to(
                        Path(__file__).resolve().parents[5] / "temp/Xiaomi_Robotics_1_dual_yam_real10"
                    )):
                raise RuntimeError("4-GPU local gate must use only the pinned two real TRAIN episodes and temp output")
            # A bounded restart from the already-published step-2 full-state
            # checkpoint verifies real DeepSpeed resume and tail without
            # writing four more ~37 GiB diagnostic periodics to SSD.  The
            # formal 8-GPU run below is deliberately unaffected.
            local_resume_test = os.environ.get("MIBOT_EXACT_LOCAL_RESUME_TEST", "0") == "1"
            if local_resume_test and phase == "full" and completed != 2:
                raise RuntimeError("local resume test must restart the verified step-2 checkpoint")
            expected_interval = 100000 if local_resume_test else 2
            expected_domain = "real_robot"
            expected_episodes = 2
        elif v12:
            if local_gate:
                raise RuntimeError('Dual-YAM simulation training cannot use the legacy four-GPU validation mode')
            from XPolicyLab.policy.Xiaomi_Robotics_1.sft import v12_contract as contract
            expected_episodes = contract.EPISODES
            if (world_size != contract.WORLD_SIZE or exact_epochs != contract.EPOCHS
                    or plan.source_samples != contract.FRAMES or plan.full_steps != contract.FULL_STEPS
                    or plan.tail_samples != contract.TAIL_SAMPLES):
                raise RuntimeError('Xiaomi training requires the complete selected split and eight GPUs')
            expected_interval, expected_domain = 0, contract.DOMAIN
            checkpoint_protocol = contract.CHECKPOINT_PROTOCOL
            if os.environ.get('MIBOT_V12_CHECKPOINT_PROTOCOL') != checkpoint_protocol:
                raise RuntimeError('Select the cumulative epoch checkpoint protocol for the selected training split')
        else:
            corpus = FORMAL_DUAL_YAM_CORPORA.get(domain)
            if corpus is None:
                raise RuntimeError(f"formal Xiaomi dual_yam rejects unknown TRAIN domain: {domain}")
            expected_episodes, expected_samples, expected_full_steps, expected_tail = corpus
            if (world_size != 8 or exact_epochs != 10 or plan.source_samples != expected_samples
                    or plan.full_steps != expected_full_steps or plan.tail_samples != expected_tail):
                raise RuntimeError(
                    f"formal Xiaomi dual_yam {domain} requires 8 GPUs and the complete "
                    f"10-epoch TRAIN corpus ({expected_samples} frames, "
                    f"{expected_full_steps} full steps + {expected_tail} tail samples)"
                )
            expected_interval = 2000
            expected_domain = domain
        if cfg.trainer.get("enable_checkpointing") is not False:
            raise RuntimeError("exact-epoch checkpoints require trainer.enable_checkpointing=false")
        if int(cfg.trainer.get("save_interval", 0)) != expected_interval:
            raise RuntimeError(f"Set save_interval to {expected_interval} for this training schedule")
        if cfg.trainer.get("save_last") is not None or cfg.trainer.get("save_top_k") is not None:
            raise RuntimeError("exact-epoch path uses its own retained full-state checkpoint callback")

        source_root = Path(provenance["source_root"]).resolve(strict=True)
        train_metadata = None
        if v12:
            from XPolicyLab.policy.Xiaomi_Robotics_1.sft.v12_contract import train_identity
            train_metadata = train_identity(data_root, provenance)
            train_manifest_sha = None
        else:
            train_manifest_sha = hashlib.sha256((source_root / "train.episodes.jsonl").read_bytes()).hexdigest()
        if (domain != expected_domain or provenance.get("split") != "train"
                or provenance.get("complete_train_split") is not (not local_gate)
                or provenance.get("conversion_complete") is not True
                or (not v12 and provenance.get("train_manifest_sha256") != train_manifest_sha)
                or int(provenance.get("selected_frames", -1)) != plan.source_samples
                or int(provenance.get("selected_episodes", -1)) != expected_episodes
                or int(provenance.get("selected_episodes", -1)) != len(datamodule.train_set.files)):
            raise RuntimeError("exact-epoch training data does not match the complete original TRAIN manifest")
        if local_gate and (provenance.get("selected_episodes") != 2 or not data_root.is_relative_to(
            Path(__file__).resolve().parents[5] / "temp/Xiaomi_Robotics_1_dual_yam_real10"
        )):
            raise RuntimeError("local gate may only read its two-episode temp conversion")

        if phase == "full":
            if plan.tail_batch_size != plan.micro_batch:
                raise RuntimeError("full phase must retain native micro 8")
            if accumulation != plan.accumulation or int(cfg.trainer.max_steps) != plan.full_steps:
                raise RuntimeError("full phase requires native accumulation=4 and exact full optimizer steps")
            if not 0 <= completed < plan.full_steps:
                raise RuntimeError("full-phase resume cursor is outside the available optimizer steps")
            if (checkpoint_path is None) != (completed == 0):
                raise RuntimeError("full-phase checkpoint and completed step cursor must be paired")
            if exact_data.get("tail_target_samples") is not None:
                raise RuntimeError("full phase must not apply a tail loss rescale")
        elif phase == "tail":
            expected_tail_batch = 5 if domain == "eva_sim" and not local_gate else 8
            if plan.tail_batch_size != expected_tail_batch:
                raise RuntimeError(
                    f"{domain} exact tail requires micro-batch {expected_tail_batch}"
                )
            if (accumulation != plan.tail_accumulation or completed != plan.full_steps
                    or int(cfg.trainer.max_steps) != plan.full_steps + 1 or checkpoint_path is None):
                raise RuntimeError(
                    "tail requires full-phase checkpoint, exact tail accumulation "
                    "and one optimizer update"
                )
            if int(exact_data.get("gradient_accumulation_steps", 0)) != plan.accumulation:
                raise RuntimeError("tail must retain the full-phase accumulation=4 scale")
            if int(cfg.model.params.get("exact_tail_total_samples", -1)) != plan.tail_samples:
                raise RuntimeError("tail loss must be scaled to the exact number of real residual samples")
        else:
            raise RuntimeError("exact-epoch phase must be 'full' or 'tail'")
        if checkpoint_path is not None:
            validate_exact_checkpoint(
                Path(checkpoint_path), plan=plan, expected_phase="full",
                expected_step=completed, train_manifest_sha256=train_manifest_sha,
                train_metadata_identity=train_metadata,
                checkpoint_protocol=checkpoint_protocol,
            )
        exact_callback = ExactEpochCheckpoint(
            cfg.trainer.default_root_dir, plan, phase, train_manifest_sha,
            every_n_steps=expected_interval, resumed_step=completed,
            train_metadata_identity=train_metadata, validation_stop_after=validation_stop_after,
            checkpoint_protocol=checkpoint_protocol,
        )

    model: LightningModule = MIMODEL.build(cfg.model)
    callbacks = [ModelSummary(max_depth=2), OptimizerStepTiming(cfg.trainer.default_root_dir)]
    trace_dir = os.environ.get("MIBOT_EXACT_INDEX_TRACE_DIR")
    if trace_dir:
        if not exact_epochs or not local_gate:
            raise RuntimeError("sample-index trace requires the bounded local exact-epoch gate")
        callbacks.append(ExactSampleTrace(trace_dir, phase))
    if exact_callback is None:
        save_last = cfg.trainer.pop("save_last", True)
        save_top_k = cfg.trainer.pop("save_top_k", -1)
        checkpoint_filename = cfg.trainer.pop("checkpoint_filename", None)
        callbacks.append(ModelCheckpoint(
            save_top_k=save_top_k, save_last=save_last, filename=checkpoint_filename,
            every_n_train_steps=cfg.trainer.pop("save_interval", 10000),
            dirpath=cfg.trainer.default_root_dir, enable_version_counter=False,
        ))
    else:
        cfg.trainer.pop("save_interval")
        callbacks.append(exact_callback)
    cfg.trainer["callbacks"] = callbacks

    logger: List[Any] = [
        WandbLogger(
            project=cfg.trainer.pop("project"),
            name=cfg.trainer.pop("exp_name"),
            config=cfg,
        )
    ]

    logging.getLogger("lightning.pytorch").setLevel(logging.INFO)

    return (cfg, datamodule, model, logger)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    cfg, datamodule, model, logger = prepare(cfg)
    ckpt_path: Optional[str] = cfg.trainer.pop("ckpt_path", None)
    trainer = Trainer(**cfg.trainer, logger=logger)
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
