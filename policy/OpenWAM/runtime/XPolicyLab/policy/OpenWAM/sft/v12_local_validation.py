"""Run a short Dual-YAM validation with the native eight-GPU settings."""
from __future__ import annotations

import json
import os
from pathlib import Path

ARX = os.environ.get("OPENWAM_DATASET_CONTRACT") == "arx-x5-real"
MICRO_STEPS_PER_EPOCH = 2407 if ARX else 19586
OPTIMIZER_STEPS_PER_EPOCH = 301 if ARX else 2449
MICRO_STEPS_PER_UPDATE = 8


class LocalValidationComplete(Exception):
    """All ranks saved and restored a bounded non-final native checkpoint."""


def stop_after_updates(environ=None) -> int | None:
    env = os.environ if environ is None else environ
    text = env.get("OPENWAM_LOCAL_VALIDATION_STOP_AFTER_UPDATES")
    if text is None:
        return None
    if env.get("OPENWAM_DATASET_CONTRACT") not in {"dual_yam_sim_v1_2", "arx-x5-real"}:
        raise ValueError("Select the Dual-YAM training dataset for local validation")
    if env.get("OPENWAM_FULL_COMMAND_TARGET") != "dual_yam_full_command_v1":
        raise ValueError("local validation hook requires the full-command recipe")
    if not text.isdigit() or not 2 <= int(text) < 10 * OPTIMIZER_STEPS_PER_EPOCH:
        raise ValueError("local validation needs >=2 optimizer updates and must remain non-final")
    return int(text)


def bounded_resume_position(
    state: dict, receipt: dict, batches: int, accumulation: int, *, subset: bool = False
) -> tuple[int, int, int, int]:
    if (
        accumulation != MICRO_STEPS_PER_UPDATE
        or (not subset and batches != MICRO_STEPS_PER_EPOCH)
        or receipt.get("validation_subset", False) != subset
        or receipt.get("batches_per_epoch", batches) != batches
    ):
        raise ValueError("bounded OpenWAM restart requires the formal loader and accumulation")
    micro = state["global_step"]
    opt = state["opt_step"]
    epoch, skip = divmod(micro, batches)
    saved_epoch = epoch if skip else epoch - 1
    if (
        opt < 2 or skip % accumulation or state["epoch"] != saved_epoch or (subset and epoch != 0)
        or opt != epoch * OPTIMIZER_STEPS_PER_EPOCH + skip // accumulation
        or receipt["status"] != "local_validation_stopped" or receipt["is_final"] is not False
        or receipt["world_size"] != 8 or receipt["micro_step"] != micro or receipt["optimizer_step"] != opt
    ):
        raise ValueError("bounded OpenWAM state does not match a committed validation update")
    return micro, opt, epoch, skip


def enable_bounded_validation() -> None:
    stop = stop_after_updates()
    if stop is None:
        return
    from openwam.train import openwam_trainer as native

    subset = os.environ.get("OPENWAM_LOCAL_VALIDATION_SUBSET") == "1"
    if subset:
        conversion = Path(os.environ["OPENWAM_DATASET_ROOT"]) / "meta/conversion_summary.json"
        summary = json.loads(conversion.read_text())
        limit = summary.get("selected_manifest_limit")
        if (
            type(limit) is not int or not 1 < limit < summary["source_manifest_episodes"]
            or limit != summary["episodes_converted"]
        ):
            raise ValueError("bounded OpenWAM subset requires a converted prefix of the verified TRAIN corpus")

    original_train = native.OpenWAMTrainer.train
    original_log = native.OpenWAMTrainer.log_step
    original_resume = native.OpenWAMTrainer.resume_if_configured
    original_prepare = native.OpenWAMTrainer.prepare_accelerate

    def prepare_for_validation(self, optimizer, dataloader, scheduler):
        prepared = original_prepare(self, optimizer, dataloader, scheduler)
        self._xpl_validation_batches = len(prepared[1])
        if subset and self._xpl_validation_batches <= stop * MICRO_STEPS_PER_UPDATE:
            raise ValueError("bounded OpenWAM subset must cover the requested updates before the first epoch ends")
        if not subset and self._xpl_validation_batches != MICRO_STEPS_PER_EPOCH:
            raise ValueError("bounded OpenWAM validation requires the formal TRAIN loader length")
        return prepared

    def resume_for_validation(self, state_dir, dataloader, accumulation):
        state_dir = Path(state_dir)
        receipt_path = state_dir.parent / "local_validation.json"
        if not receipt_path.is_file():
            return original_resume(self, str(state_dir), dataloader, accumulation)
        state = json.loads((state_dir / "trainer_state.json").read_text())
        receipt = json.loads(receipt_path.read_text())
        position = bounded_resume_position(state, receipt, len(dataloader), accumulation, subset=subset)
        micro, prior_opt, epoch, skip = position
        if self.accelerator.num_processes != 8 or self._run_seed is None or prior_opt >= stop:
            raise ValueError("bounded OpenWAM restart requires the seeded eight-GPU run and a later stop update")
        restored = native.load_full_state(self.accelerator, str(state_dir))
        if restored != state:
            raise RuntimeError("native full-state restore counters changed during bounded resume")
        self._xpl_last_opt_step = prior_opt
        self._xpl_resume_from_full_state = True
        self._xpl_local_validation_restart_step = prior_opt
        native.logger.info(
            "Bounded OpenWAM restored optimizer update %d and microstep %d, skipping %d batches of epoch %d",
            prior_opt, micro, skip, epoch,
        )
        return position

    def log_and_stop(self, **kwargs):
        result = original_log(self, **kwargs)
        opt = int(kwargs["opt_step"])
        if opt < stop:
            return result
        if opt != stop or self.accelerator.num_processes != 8:
            raise RuntimeError("local validation optimizer cursor/world size drift")
        micro = int(kwargs["global_step"])
        if micro % MICRO_STEPS_PER_EPOCH % MICRO_STEPS_PER_UPDATE:
            raise RuntimeError("local validation must stop after a complete optimizer update")
        output = Path(kwargs["output_path"])
        native.save_weights(self.accelerator, self.architecture, str(output), micro, final=False)
        native.save_full_state(self.accelerator, str(output), micro, opt, int(kwargs["epoch"]))
        self.accelerator.wait_for_everyone()
        restored = native.load_full_state(self.accelerator, str(output / f"accel_state_step_{micro}"))
        if restored != {"global_step": micro, "opt_step": opt, "epoch": int(kwargs["epoch"])}:
            raise RuntimeError("native full-state reload counters differ")
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            weights = output / f"checkpoint_step_{micro}.safetensors"
            if weights.stat().st_size <= 0:
                raise RuntimeError("bounded native checkpoint is empty")
            report = output / "local_validation.json"
            temporary = report.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({
                "status": "local_validation_stopped", "is_final": False,
                "optimizer_step": opt, "micro_step": micro, "world_size": 8,
                "global_batch_size": 256, "checkpoint": str(weights),
                "full_state_restored": True, "scheduler_optimizer_steps": 60000,
                "configured_optimizer_steps": 10 * OPTIMIZER_STEPS_PER_EPOCH,
                "validation_subset": subset, "batches_per_epoch": self._xpl_validation_batches,
                "restart_from_optimizer_step": getattr(self, "_xpl_local_validation_restart_step", None),
            }, indent=2) + "\n")
            temporary.replace(report)
        self.accelerator.wait_for_everyone()
        raise LocalValidationComplete()

    def train_until_validation(self, *args, **kwargs):
        try:
            return original_train(self, *args, **kwargs)
        except LocalValidationComplete:
            if self.accelerator.is_main_process:
                native.logger.info("OpenWAM local_validation_stopped; native checkpoint restored; is_final=false")

    native.OpenWAMTrainer.train = train_until_validation
    native.OpenWAMTrainer.prepare_accelerate = prepare_for_validation
    native.OpenWAMTrainer.resume_if_configured = resume_for_validation
    native.OpenWAMTrainer.log_step = log_and_stop
