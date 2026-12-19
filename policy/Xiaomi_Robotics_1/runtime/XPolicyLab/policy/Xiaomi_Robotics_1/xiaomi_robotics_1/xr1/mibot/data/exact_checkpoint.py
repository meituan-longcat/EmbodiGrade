"""Retained full-state checkpoints for no-padding exact-epoch training.

DeepSpeed requires every rank to participate in a save.  Write to an
attempt-unique sibling first and publish a checkpoint only after its model and
all optimizer shards exist; an interrupted write is never a resume candidate.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from lightning.pytorch.callbacks import Callback

from mibot.data.exact_epoch import (ExactEpochPlan, EPOCH_CHECKPOINT_PROTOCOL,
                                  cumulative_epoch_checkpoint_steps, epoch_checkpoint_name)


METADATA_NAME = "xpolicy_exact_checkpoint.json"
EPOCH_DATASETS = {
    EPOCH_CHECKPOINT_PROTOCOL: "dual_yam_sim_v1_2",
    "arx_x5_real_v14_epoch_v1": "arx-x5-real",
}


def validate_exact_checkpoint(
    path: Path,
    *,
    plan: ExactEpochPlan,
    expected_phase: str,
    expected_step: int,
    train_manifest_sha256: str | None = None,
    train_metadata_identity: dict | None = None,
    checkpoint_protocol: str | None = None,
) -> dict:
    """Fail closed unless the checkpoint is a complete matching full-state save."""
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"DeepSpeed checkpoint is not a directory: {path}")
    metadata = json.loads((path / METADATA_NAME).read_text(encoding="utf-8"))
    expected = {
        "format_version": 3 if checkpoint_protocol is not None else 2 if train_metadata_identity is not None else 1,
        "phase": expected_phase,
        "optimizer_step": expected_step,
        "source_samples": plan.source_samples,
        "epochs": plan.epochs,
        "world_size": plan.world_size,
        "micro_batch": plan.micro_batch,
    }
    if train_metadata_identity is None:
        expected['train_manifest_sha256'] = train_manifest_sha256
    else:
        if train_manifest_sha256 is not None:
            raise ValueError('metadata identity must not masquerade as a manifest checksum')
        if 'train_manifest_sha256' in metadata:
            raise ValueError('metadata checkpoint must not contain a fake manifest checksum field')
        expected['train_metadata_identity'] = train_metadata_identity
    if checkpoint_protocol is not None:
        if (checkpoint_protocol not in EPOCH_DATASETS or train_metadata_identity is None
                or train_metadata_identity.get('dataset_contract') != EPOCH_DATASETS[checkpoint_protocol]):
            raise ValueError('Epoch checkpoints require the Dual-YAM dataset in metadata mode')
        steps = cumulative_epoch_checkpoint_steps(plan)
        if not isinstance(metadata.get('validation_only'), bool):
            raise ValueError('epoch checkpoint must explicitly identify validation-only state')
        validation = metadata.get('validation_only') is True
        epoch = steps.index(expected_step) + 1 if expected_step in steps and not validation else None
        samples = expected_step * plan.global_batch if expected_phase == 'full' else plan.total_samples
        expected.update(checkpoint_protocol=checkpoint_protocol,
            identity_mode='metadata', dataset_contract=EPOCH_DATASETS[checkpoint_protocol],
            final=expected_phase == 'tail' and expected_step == plan.full_steps + 1 and not validation,
            epoch_checkpoint_steps=list(steps), epoch_index=epoch,
            retained_model=epoch is not None,
            recovery_only=expected_phase == 'full' and expected_step == plan.full_steps and not validation,
            nominal_epoch_samples=epoch * plan.source_samples if epoch is not None else None,
            epoch_boundary_overshoot_samples=samples - epoch * plan.source_samples if epoch is not None else None)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"checkpoint {path} has {key}={metadata.get(key)!r}, expected {value!r}")
    expected_accumulation = plan.accumulation if expected_phase == "full" else plan.tail_accumulation
    if metadata.get("accumulation") != expected_accumulation:
        raise ValueError(f"checkpoint {path} accumulation differs from {expected_accumulation}")
    if expected_phase == "tail" and plan.tail_batch_size != plan.micro_batch:
        if metadata.get("tail_micro_batch") != plan.tail_batch_size:
            raise ValueError(f"checkpoint {path} tail micro-batch differs from {plan.tail_batch_size}")
    expected_samples = (
        expected_step * plan.global_batch if expected_phase == "full"
        else plan.total_samples
    )
    if metadata.get("completed_samples") != expected_samples:
        raise ValueError(f"checkpoint {path} sample cursor differs from {expected_samples}")
    checkpoint = path / "checkpoint"
    model_state = checkpoint / "mp_rank_00_model_states.pt"
    optimizer_states = sorted(checkpoint.glob("*optim_states.pt"))
    if not model_state.is_file() or model_state.stat().st_size == 0:
        raise FileNotFoundError(f"missing DeepSpeed model state: {model_state}")
    if len(optimizer_states) != plan.world_size or any(item.stat().st_size == 0 for item in optimizer_states):
        raise FileNotFoundError(
            f"expected {plan.world_size} nonempty DeepSpeed optimizer-state shards in {checkpoint}, "
            f"got {len(optimizer_states)}"
        )
    return metadata


class ExactEpochCheckpoint(Callback):
    """Save checkpoints at fixed intervals or at the end of each Dual-YAM epoch."""

    def __init__(
        self,
        output_dir: str,
        plan: ExactEpochPlan,
        phase: str,
        train_manifest_sha256: str | None = None,
        *,
        every_n_steps: int = 2000,
        resumed_step: int = 0,
        train_metadata_identity: dict | None = None,
        validation_stop_after: int | None = None,
        checkpoint_protocol: str | None = None,
    ) -> None:
        super().__init__()
        if checkpoint_protocol is None and every_n_steps < 1:
            raise ValueError("checkpoint interval must be positive")
        if checkpoint_protocol is not None and (
            checkpoint_protocol not in EPOCH_DATASETS or every_n_steps != 0
            or train_metadata_identity is None
            or train_metadata_identity.get('dataset_contract') != EPOCH_DATASETS[checkpoint_protocol]
        ):
            raise ValueError('To save Dual-YAM epoch checkpoints, supply training metadata and disable interval saves')
        if phase not in {"full", "tail"}:
            raise ValueError(f"unknown exact-epoch checkpoint phase: {phase}")
        self.output_dir = Path(output_dir)
        self.plan = plan
        self.phase = phase
        self.train_manifest_sha256 = train_manifest_sha256
        self.train_metadata_identity = train_metadata_identity
        self.validation_stop_after = validation_stop_after
        self.checkpoint_protocol = checkpoint_protocol
        self.epoch_checkpoint_steps = (cumulative_epoch_checkpoint_steps(plan)
                                       if checkpoint_protocol is not None else ())
        if train_metadata_identity is not None and train_manifest_sha256 is not None:
            raise ValueError('metadata identity cannot be stored as train_manifest_sha256')
        if validation_stop_after is not None and (
            train_metadata_identity is None or phase != 'full'
            or not max(1, resumed_step) < validation_stop_after < plan.full_steps
        ):
            raise ValueError('Stop Dual-YAM validation at optimizer step 2 or later, after the resume step and before the full update count')
        self.every_n_steps = every_n_steps
        self.last_saved_step = resumed_step

    @property
    def terminal_step(self) -> int:
        return self.plan.full_steps + int(self.phase == "tail")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = int(trainer.global_step)
        if self.validation_stop_after is not None and step >= self.validation_stop_after:
            if step != self.validation_stop_after:
                raise RuntimeError('bounded validation overshot its optimizer-step boundary')
            trainer.should_stop = True
        if self.phase != "full" or step <= self.last_saved_step:
            return
        if step >= self.terminal_step:
            return
        if self.checkpoint_protocol is not None:
            if step not in self.epoch_checkpoint_steps:
                return
            name = epoch_checkpoint_name(self.plan, self.epoch_checkpoint_steps.index(step) + 1)
        else:
            if step % self.every_n_steps != 0:
                return
            name = f"step_{step:08d}.ckpt"
        self._save(trainer, name, step)

    def on_train_end(self, trainer, pl_module) -> None:
        step = int(trainer.global_step)
        if self.validation_stop_after is not None and step == self.validation_stop_after:
            self._save(trainer, f'validation_step_{step:08d}.ckpt', step)
            return
        if step != self.terminal_step:
            raise RuntimeError(f"exact {self.phase} phase stopped at {step}, expected {self.terminal_step}")
        if self.phase == "tail":
            pl_module.assert_exact_tail_complete()
        name = ("recovery_only/full_phase_final.ckpt" if self.checkpoint_protocol is not None
                else "full_phase_final.ckpt") if self.phase == "full" else "last.ckpt"
        self._save(trainer, name, step)

    def _save(self, trainer, name: str, step: int) -> None:
        target = self.output_dir / name
        if target.exists():
            raise FileExistsError(f"refusing to overwrite a retained exact-epoch checkpoint: {target}")
        token = trainer.strategy.broadcast(uuid.uuid4().hex if trainer.is_global_zero else None)
        if self.checkpoint_protocol is not None and trainer.is_global_zero:
            target.parent.mkdir(parents=True, exist_ok=True)
        if self.checkpoint_protocol is not None:
            trainer.strategy.barrier("epoch checkpoint parent ready")
        staging = target.parent / f".{target.name}.inflight-{token}"
        if staging.exists():
            raise FileExistsError(f"checkpoint staging path already exists: {staging}")

        # Explicit weights_only=False retains optimizer, scheduler, precision,
        # callback and fit-loop state; all DeepSpeed ranks must call this.
        trainer.save_checkpoint(staging, weights_only=False)
        if trainer.is_global_zero:
            checkpoint = staging / "checkpoint"
            model_state = checkpoint / "mp_rank_00_model_states.pt"
            optimizer_states = sorted(checkpoint.glob("*optim_states.pt"))
            if not model_state.is_file() or model_state.stat().st_size == 0:
                raise FileNotFoundError(f"DeepSpeed checkpoint lacks model state: {model_state}")
            if len(optimizer_states) != self.plan.world_size or any(
                item.stat().st_size == 0 for item in optimizer_states
            ):
                raise FileNotFoundError(
                    f"DeepSpeed checkpoint lacks {self.plan.world_size} optimizer shards: {checkpoint}"
                )
            completed_samples = (
                step * self.plan.global_batch if self.phase == "full" else self.plan.total_samples
            )
            metadata = {
                "format_version": 3 if self.checkpoint_protocol is not None else 2 if self.train_metadata_identity is not None else 1,
                "phase": self.phase,
                "optimizer_step": step,
                "completed_samples": completed_samples,
                "source_samples": self.plan.source_samples,
                "epochs": self.plan.epochs,
                "world_size": self.plan.world_size,
                "micro_batch": self.plan.micro_batch,
                "accumulation": (
                    self.plan.accumulation if self.phase == "full" else self.plan.tail_accumulation
                ),
            }
            if self.train_metadata_identity is None:
                metadata['train_manifest_sha256'] = self.train_manifest_sha256
            else:
                metadata.update(train_metadata_identity=self.train_metadata_identity,
                    identity_mode='metadata', dataset_contract=self.train_metadata_identity['dataset_contract'],
                    validation_only=self.validation_stop_after is not None,
                    validation_stop_after=self.validation_stop_after,
                    final=self.phase == 'tail' and step == self.terminal_step and self.validation_stop_after is None)
            if self.checkpoint_protocol is not None:
                epoch = (self.epoch_checkpoint_steps.index(step) + 1
                         if step in self.epoch_checkpoint_steps and self.validation_stop_after is None else None)
                metadata.update(checkpoint_protocol=self.checkpoint_protocol,
                    epoch_checkpoint_steps=list(self.epoch_checkpoint_steps), epoch_index=epoch,
                    retained_model=epoch is not None,
                    recovery_only=self.phase == 'full' and step == self.plan.full_steps and self.validation_stop_after is None,
                    nominal_epoch_samples=epoch * self.plan.source_samples if epoch is not None else None,
                    epoch_boundary_overshoot_samples=completed_samples - epoch * self.plan.source_samples if epoch is not None else None)
            if self.phase == "tail" and self.plan.tail_batch_size != self.plan.micro_batch:
                metadata["tail_micro_batch"] = self.plan.tail_batch_size
            (staging / METADATA_NAME).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            staging.rename(target)
        trainer.strategy.barrier("exact checkpoint published")
        self.last_saved_step = step
