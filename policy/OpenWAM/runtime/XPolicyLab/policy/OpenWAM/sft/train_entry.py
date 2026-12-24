"""Run native OpenWAM with its official LR horizon and per-rank evidence.

The native trainer still owns model, loss, optimizer, precision and ZeRO.
The launcher fixes accumulation across loader boundaries, retains the existing
prefetch patch, and records optimizer-step and data-wait metrics.
"""

from __future__ import annotations

import csv
import math
import os
import runpy
import sys
import time
from pathlib import Path

_DATA_WAIT = {"seconds": 0.0}


def v12_epoch_checkpoint_mode(environ=None) -> bool:
    """Opt in only for the requested v1.2 epoch model inventory."""
    env = os.environ if environ is None else environ
    flag = env.get("OPENWAM_V12_EPOCH_CHECKPOINTS", "0")
    if flag not in {"0", "1"}:
        raise ValueError("OPENWAM_V12_EPOCH_CHECKPOINTS must be 0 or 1")
    if flag == "0":
        return False
    if (env.get("OPENWAM_DATASET_CONTRACT") not in {"dual_yam_sim_v1_2", "arx-x5-real"}
            or env.get("OPENWAM_FULL_COMMAND_TARGET") != "dual_yam_full_command_v1"
            or env.get("OPENWAM_OPT_CHECKPOINT_INTERVAL") != "0"):
        raise ValueError("epoch checkpoints require explicit v1.2 full-command scope and no 2k snapshots")
    return True


def final_save_interval(global_step: int, total_micro_steps: int, save_steps, *, epoch_only: bool):
    """The epoch-10 snapshot is already final; do not write its weights twice."""
    if epoch_only and global_step == total_micro_steps and save_steps:
        if global_step % int(save_steps):
            raise ValueError("final must coincide with the tenth saved epoch boundary")
        return None
    return save_steps


def bootstrap_command_kernel_caches(environ=None) -> dict[str, str]:
    """Set owner/run/rank-local compiled caches before importing native libraries."""
    import re

    env = os.environ if environ is None else environ
    if env.get("OPENWAM_GRIPPER_TARGET", "next_state") != "dual_yam_command_v1":
        return {}
    if env.get("OPENWAM_DUAL_YAM_REAL") != "1":
        raise ValueError("command kernel caches require OPENWAM_DUAL_YAM_REAL=1")
    raw_root = env.get("OPENWAM_KERNEL_CACHE_ROOT")
    if not raw_root:
        raise ValueError("command training requires an explicit local OPENWAM_KERNEL_CACHE_ROOT")
    declared = Path(raw_root)
    root = declared.resolve(strict=False)
    if (
        not declared.is_absolute()
        or declared.parent != Path("/tmp")
        or root.parent != Path("/tmp")
        or not re.fullmatch(r"embodigrade_openwam_command_[A-Za-z0-9._-]+", declared.name)
        or root != declared
    ):
        raise ValueError("command kernel cache root must be a direct /tmp/embodigrade_openwam_command_<run> directory")
    rank = env.get("LOCAL_RANK", "0")
    if not re.fullmatch(r"[0-7]", rank):
        raise ValueError("command kernel cache LOCAL_RANK must be 0 through 7")
    rank_root = root / f"rank{rank}"
    updates = {
        "TRITON_CACHE_DIR": str(rank_root / "triton"),
        "TORCH_EXTENSIONS_DIR": str(rank_root / "torch_extensions"),
        "TORCHINDUCTOR_CACHE_DIR": str(rank_root / "torchinductor"),
        "NUMBA_CACHE_DIR": str(rank_root / "numba"),
    }
    for path in updates.values():
        destination = Path(path)
        # Existing rank/cache links must not redirect a local compiler to a
        # shared mount. Refuse them instead of changing any prior cache tree.
        if destination.resolve(strict=False) != destination:
            raise ValueError(f"command kernel cache directory resolves outside its declared path: {destination}")
    for path in updates.values():
        Path(path).mkdir(parents=True, exist_ok=True, mode=0o700)
    env.update(updates)
    return updates


def prune_completed_full_states(output_dir: str | Path, retain: int = 2) -> list[int]:
    """Prune only superseded, atomically committed native recovery states."""

    import shutil

    if retain < 1:
        raise ValueError("at least one native recovery state must be retained")
    base = Path(output_dir).resolve(strict=True)
    states = [
        path for path in base.glob("accel_state_step_*")
        if path.is_dir() and not path.is_symlink()
        and (path / "trainer_state.json").is_file()
        and path.name.removeprefix("accel_state_step_").isdigit()
    ]
    states.sort(key=lambda path: int(path.name.removeprefix("accel_state_step_")))
    for old in states[:-retain]:
        if old.parent != base:
            raise RuntimeError(f"refusing to prune state outside native run: {old}")
        shutil.rmtree(old)
    return [int(path.name.removeprefix("accel_state_step_")) for path in states[-retain:]]


def native_epoch_resume_position(
    meta: dict,
    prepared_batches: int,
    grad_accum: int,
    *,
    expected_micro_steps_per_epoch: int = 15315,
    optimizer_steps_per_epoch: int = 1915,
    num_epochs: int = 10,
) -> tuple[int, int, int, int]:
    """Return native loop counters from a committed dual_yam epoch-boundary state."""

    global_step = int(meta["global_step"])
    opt_step = int(meta["opt_step"])
    if grad_accum != 8 or prepared_batches != expected_micro_steps_per_epoch:
        raise ValueError("prepared dual_yam loader/accumulation drifted from resume contract")
    if global_step < 0 or global_step > num_epochs * prepared_batches or global_step % prepared_batches:
        raise ValueError(f"refusing non-boundary OpenWAM resume step {global_step}")
    start_epoch = global_step // prepared_batches
    if opt_step != start_epoch * optimizer_steps_per_epoch:
        raise ValueError(f"full-state optimizer count mismatch: {meta}")
    expected_epoch = max(0, start_epoch - 1)
    if int(meta["epoch"]) != expected_epoch:
        raise ValueError(f"full-state epoch mismatch: {meta}")
    return global_step, opt_step, start_epoch, 0


def _patch_dataloader_wait() -> None:
    """Measure time blocked at Accelerate's real per-rank batch iterator."""

    from accelerate.data_loader import DataLoaderShard

    original_iter = DataLoaderShard.__iter__

    def timed_iter(dataloader):
        iterator = original_iter(dataloader)
        while True:
            start = time.monotonic()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            _DATA_WAIT["seconds"] = time.monotonic() - start
            yield batch

    DataLoaderShard.__iter__ = timed_iter


def _patch_accumulation_contract() -> None:
    """Disable loader-end partial updates for the step-only official recipe."""

    import accelerate

    mode = os.environ.get("OPENWAM_ACCUMULATION_MODE", "continuous")
    if mode not in {"continuous", "native_epoch"}:
        raise ValueError(f"unsupported OPENWAM_ACCUMULATION_MODE={mode!r}")
    original_init = accelerate.Accelerator.__init__

    def init_with_declared_flush_mode(accelerator, *args, **kwargs) -> None:
        original_init(accelerator, *args, **kwargs)
        plugin_kwargs = accelerator.gradient_state.plugin_kwargs
        if mode == "continuous":
            plugin_kwargs["sync_with_dataloader"] = False
        elif not plugin_kwargs.get("sync_with_dataloader", True):
            raise RuntimeError(
                "native_epoch requires Accelerate's native loader-end accumulation flush"
            )

    accelerate.Accelerator.__init__ = init_with_declared_flush_mode


def _patch_optimizer_evidence() -> None:
    """Write one durable evidence row for every optimizer update."""

    from openwam.train import openwam_trainer as native

    OpenWAMTrainer = native.OpenWAMTrainer

    accumulation_mode = os.environ.get("OPENWAM_ACCUMULATION_MODE", "continuous")
    micro_steps_per_epoch = int(os.environ.get("OPENWAM_MICRO_STEPS_PER_EPOCH", "0"))
    optimizer_checkpoint_interval = int(os.environ.get("OPENWAM_OPT_CHECKPOINT_INTERVAL", "0"))
    dual_yam_stage = (
        "dualyam_sim_10epoch"
        if os.environ.get("OPENWAM_DUAL_YAM_SIM") == "1"
        else "dualyam_real_10epoch"
    )
    if os.environ.get("OPENWAM_DATASET_CONTRACT") == "dual_yam_sim_v1_2":
        if os.environ.get("OPENWAM_DUAL_YAM_SIM") != "1":
            raise ValueError("v1.2 training requires the explicit SIM identity")
        dual_yam_stage = "dualyam_sim_v12_10epoch"
    from resume_contract import epoch_steps

    if accumulation_mode == "native_epoch" and micro_steps_per_epoch <= 0:
        raise ValueError("native_epoch requires OPENWAM_MICRO_STEPS_PER_EPOCH > 0")
    if optimizer_checkpoint_interval not in {0, 2000} or (
        optimizer_checkpoint_interval and
        (accumulation_mode != "native_epoch" or micro_steps_per_epoch != epoch_steps(dual_yam_stage)[0])
    ):
        raise ValueError("2000-update weight checkpoints require formal dual_yam native epochs")
    if optimizer_checkpoint_interval:
        from resume_contract import micro_step_at_optimizer_step

    epoch_checkpoints = v12_epoch_checkpoint_mode()
    original_log_step = OpenWAMTrainer.log_step
    original_finish_training = OpenWAMTrainer.finish_training
    original_build_lr_scheduler = OpenWAMTrainer.build_lr_scheduler

    def build_lr_scheduler_with_official_horizon(self, optimizer, total_opt_steps, debug=False):
        horizon = int(os.environ.get("OPENWAM_SCHEDULER_HORIZON", "60000"))
        if horizon != 60000:
            raise ValueError(f"OpenWAM official scheduler requires 60000 steps, got {horizon}")
        return original_build_lr_scheduler(self, optimizer, horizon, debug=debug)

    def log_step_with_evidence(self, **kwargs):
        result = original_log_step(self, **kwargs)
        is_main = self.accelerator is None or self.accelerator.is_main_process
        rank = int(os.environ.get("RANK", "0"))

        steps_per_sec = float(kwargs["steps_per_sec"])
        if not math.isfinite(steps_per_sec) or steps_per_sec <= 0:
            raise RuntimeError(f"invalid native steps_per_sec: {steps_per_sec}")

        metrics = kwargs["metrics"]
        accumulator = getattr(self, "_xpl_optimizer_accumulator", None)
        if accumulator is None:
            accumulator = {
                "micro_steps": 0,
                "optimizer_seconds": 0.0,
                "loss_total": 0.0,
                "loss_video": 0.0,
                "loss_action": 0.0,
                "data_wait_seconds": 0.0,
            }
            self._xpl_optimizer_accumulator = accumulator
            if not hasattr(self, "_xpl_last_opt_step"):
                self._xpl_last_opt_step = 0

        accumulator["micro_steps"] += 1
        accumulator["optimizer_seconds"] += 1.0 / steps_per_sec
        wait = float(_DATA_WAIT["seconds"])
        if not math.isfinite(wait) or wait < 0:
            raise RuntimeError(f"invalid data wait on rank {rank}: {wait}")
        accumulator["data_wait_seconds"] += wait
        for key in ("loss_total", "loss_video", "loss_action"):
            value = float(metrics[key])
            if not math.isfinite(value):
                raise RuntimeError(
                    f"non-finite {key} at micro-step {kwargs['global_step']}: {value}"
                )
            accumulator[key] += value

        opt_step = int(kwargs["opt_step"])
        last_opt_step = int(self._xpl_last_opt_step)
        if opt_step == last_opt_step:
            return result
        if opt_step != last_opt_step + 1:
            raise RuntimeError(
                f"optimizer-step discontinuity: previous={last_opt_step}, current={opt_step}"
            )

        grad_accum = int(self.cfg.training.gradient_accumulation_steps)
        micro_steps = int(accumulator["micro_steps"])
        global_step = int(kwargs["global_step"])
        expected_micro_steps = grad_accum
        if accumulation_mode == "native_epoch":
            position_in_epoch = global_step % micro_steps_per_epoch
            if position_in_epoch == 0:
                expected_micro_steps = micro_steps_per_epoch % grad_accum or grad_accum
        if micro_steps != expected_micro_steps:
            raise RuntimeError(
                "partial optimizer update detected: "
                f"mode={accumulation_mode}, opt_step={opt_step}, "
                f"micro_steps={micro_steps}, expected={expected_micro_steps}"
            )
        if accumulation_mode == "continuous" and global_step != opt_step * grad_accum:
            raise RuntimeError(
                "micro/optimizer step mismatch for fresh bounded run: "
                f"global_step={global_step}, opt_step={opt_step}, accumulation={grad_accum}"
            )

        output_path = Path(kwargs["output_path"]).resolve(strict=True)
        wait_handle = getattr(self, "_xpl_data_wait_handle", None)
        if wait_handle is None:
            wait_path = output_path / f"data_wait_rank{rank}.csv"
            is_resume = bool(getattr(self, "_xpl_resume_from_full_state", False))
            wait_handle = wait_path.open("a" if is_resume else "x", newline="", encoding="utf-8")
            self._xpl_data_wait_handle = wait_handle
            self._xpl_data_wait_writer = csv.writer(wait_handle)
            if not is_resume or wait_path.stat().st_size == 0:
                self._xpl_data_wait_writer.writerow(
                    ["global_step", "opt_step", "rank", "micro_steps", "data_wait_seconds"]
                )
        self._xpl_data_wait_writer.writerow(
            [global_step, opt_step, rank, micro_steps, accumulator["data_wait_seconds"]]
        )
        wait_handle.flush()

        if not is_main:
            self._xpl_last_opt_step = opt_step
            self._xpl_optimizer_accumulator = None
            return result

        handle = getattr(self, "_xpl_optimizer_metrics_handle", None)
        if handle is None:
            metrics_path = output_path / "optimizer_metrics.csv"
            is_resume = bool(getattr(self, "_xpl_resume_from_full_state", False))
            handle = metrics_path.open("a" if is_resume else "x", newline="", encoding="utf-8")
            self._xpl_optimizer_metrics_handle = handle
            writer = csv.writer(handle)
            if not is_resume or metrics_path.stat().st_size == 0:
                writer.writerow(
                    [
                        "global_step", "opt_step", "epoch", "loss", "loss_video",
                        "loss_action", "grad_norm", "lr", "optimizer_seconds",
                        "data_wait_seconds", "micro_steps",
                    ]
                )
            self._xpl_optimizer_metrics_writer = writer

        writer = self._xpl_optimizer_metrics_writer
        writer.writerow(
            [
                global_step,
                opt_step,
                int(kwargs["epoch"]),
                accumulator["loss_total"] / micro_steps,
                accumulator["loss_video"] / micro_steps,
                accumulator["loss_action"] / micro_steps,
                float(metrics["grad_norm"]),
                float(kwargs["lr"]),
                accumulator["optimizer_seconds"],
                accumulator["data_wait_seconds"],
                micro_steps,
            ]
        )
        handle.flush()
        self._xpl_last_opt_step = opt_step
        self._xpl_optimizer_accumulator = {
            "micro_steps": 0,
            "optimizer_seconds": 0.0,
            "loss_total": 0.0,
            "loss_video": 0.0,
            "loss_action": 0.0,
            "data_wait_seconds": 0.0,
        }
        if optimizer_checkpoint_interval and opt_step % optimizer_checkpoint_interval == 0:
            expected_micro_step = micro_step_at_optimizer_step(opt_step, dual_yam_stage)
            if global_step != expected_micro_step:
                raise RuntimeError(
                    f"optimizer checkpoint position drift: opt={opt_step}, "
                    f"micro={global_step}, expected={expected_micro_step}"
                )
            # The native writer is rank-0 only and uses an atomic safetensors
            # publish. Other ranks may prefetch but cannot apply a new update
            # before the next distributed gradient synchronization.
            native.save_weights(
                self.accelerator, self.architecture, str(output_path), global_step,
                final=False,
            )
        return result

    def finish_training_with_evidence(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run):
        try:
            interval = final_save_interval(global_step, micro_steps_per_epoch * 10, save_steps,
                                           epoch_only=epoch_checkpoints)
            if epoch_checkpoints and save_steps and interval is None:
                # Native loop has already atomically saved both epoch-10 lines.
                # All ranks check the marker; no weights are reserialized here.
                base = Path(output_path)
                weights = base / f"checkpoint_step_{global_step}.safetensors"
                marker = base / f"accel_state_step_{global_step}/trainer_state.json"
                if not weights.is_file() or weights.stat().st_size == 0 or not marker.is_file():
                    raise ValueError("epoch-10 final model/full state was not committed")
            return original_finish_training(self, output_path, global_step, interval,
                                             keep_last_k, is_main, wandb_run)
        finally:
            handle = getattr(self, "_xpl_optimizer_metrics_handle", None)
            if handle is not None and not handle.closed:
                handle.flush()
                handle.close()
            wait_handle = getattr(self, "_xpl_data_wait_handle", None)
            if wait_handle is not None and not wait_handle.closed:
                wait_handle.flush()
                wait_handle.close()

    OpenWAMTrainer.build_lr_scheduler = build_lr_scheduler_with_official_horizon
    OpenWAMTrainer.log_step = log_step_with_evidence
    OpenWAMTrainer.finish_training = finish_training_with_evidence


def _patch_dual_yam_epoch_resume() -> None:
    """Keep native full states and restore the epoch-tail optimizer counter.

    Real TRAIN has a three-microstep loader-end flush; sim TRAIN divides evenly
    by accumulation 8. In both cases use the native state's recorded opt_step
    at strictly gated epoch boundaries.
    """

    from openwam.train import openwam_trainer as native

    micro_steps_per_epoch = int(os.environ["OPENWAM_MICRO_STEPS_PER_EPOCH"])
    optimizer_steps_per_epoch = int(os.environ["OPENWAM_OPT_STEPS_PER_EPOCH"])
    num_epochs = int(os.environ["OPENWAM_NUM_EPOCHS"])
    known_stages = {
        (15315, 1915, 10), (14648, 1831, 10), (42, 6, 1),
    }
    if os.environ.get("OPENWAM_DATASET_CONTRACT") == "dual_yam_sim_v1_2":
        known_stages = {(19586, 2449, 10)}
    elif os.environ.get("OPENWAM_DATASET_CONTRACT") == "arx-x5-real":
        known_stages = {(2407, 301, 10)}
    if (micro_steps_per_epoch, optimizer_steps_per_epoch, num_epochs) not in known_stages:
        raise ValueError("unsupported dual_yam epoch-resume stage")
    optimizer_checkpoint_interval = int(os.environ.get("OPENWAM_OPT_CHECKPOINT_INTERVAL", "0"))
    epoch_checkpoints = v12_epoch_checkpoint_mode()
    original_setup = native.OpenWAMTrainer.setup_output_dir
    original_prepare = native.OpenWAMTrainer.prepare_accelerate
    original_manage = native.manage_checkpoints

    def setup_output_dir(self, debug, resume_path):
        output_path, state_dir = original_setup(self, debug, resume_path)
        self._xpl_output_path = output_path
        self._xpl_fresh_run = state_dir is None
        return output_path, state_dir

    def prepare_accelerate(self, optimizer, dataloader, scheduler):
        prepared = original_prepare(self, optimizer, dataloader, scheduler)
        if self._xpl_fresh_run:
            # A fully initialized step-0 state makes even a first-epoch worker
            # interruption recoverable without silently warm-starting anew.
            native.save_full_state(self.accelerator, self._xpl_output_path, 0, 0, 0)
        return prepared

    def resume_if_configured(self, resume_state_dir, dataloader, grad_accum):
        meta = native.load_full_state(self.accelerator, resume_state_dir)
        global_step, opt_step, start_epoch, skip = native_epoch_resume_position(
            meta, len(dataloader), grad_accum,
            expected_micro_steps_per_epoch=micro_steps_per_epoch,
            optimizer_steps_per_epoch=optimizer_steps_per_epoch,
            num_epochs=num_epochs,
        )
        self._xpl_last_opt_step = opt_step
        self._xpl_resume_from_full_state = True
        native.logger.info(
            "[dual_yam resume] full state global_step=%d opt_step=%d next_epoch=%d",
            global_step, opt_step, start_epoch,
        )
        return global_step, opt_step, start_epoch, skip

    def manage_dual_yam_checkpoints(output_dir, keep_last_k):
        original_manage(output_dir, keep_last_k)
        if optimizer_checkpoint_interval != 2000 and not epoch_checkpoints:
            return
        # Keep every requested weight snapshot (keep_last_k=32), but only two
        # completed epoch-boundary DeepSpeed states for same-run recovery.
        prune_completed_full_states(output_dir, retain=2)

    def keep_resumable_state(output_dir, keep_last_k):
        # Native finish_training normally deletes every full state. Retain the
        # last two completed epoch states and every requested weight snapshot.
        native.manage_checkpoints(output_dir, keep_last_k)

    native.OpenWAMTrainer.setup_output_dir = setup_output_dir
    native.OpenWAMTrainer.prepare_accelerate = prepare_accelerate
    native.OpenWAMTrainer.resume_if_configured = resume_if_configured
    native.manage_checkpoints = manage_dual_yam_checkpoints
    native.finalize_keep_weights_only = keep_resumable_state


def _patch_dataloader_prefetch() -> None:
    """Add host-side queueing without changing OpenWAM sampling semantics."""

    import torch
    from openwam.dataloader.mixture import MixtureDataset
    from openwam.train.openwam_trainer import OpenWAMTrainer

    def build_dataloader_with_prefetch(self, batch_size: int):
        t = self.cfg.training
        shuffle = not isinstance(self.dataset, MixtureDataset)
        workers = int(t.dataset_num_workers)
        kwargs = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": workers,
            "collate_fn": list,
            "pin_memory": True,
        }
        if not shuffle:
            import logging

            logging.getLogger(__name__).info(
                "DataLoader shuffle disabled for MixtureDataset; native index map owns shuffling."
            )
        if workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = max(
                2, int(os.environ.get("OPENWAM_PREFETCH_FACTOR", "4"))
            )
        if self._run_seed is not None:
            from openwam.train.utils.seeding import (
                dataloader_worker_init_fn,
                make_dataloader_generator,
            )

            kwargs["generator"] = make_dataloader_generator(
                self._run_seed, rank=self._rank
            )
            kwargs["worker_init_fn"] = dataloader_worker_init_fn
        return torch.utils.data.DataLoader(self.dataset, **kwargs)

    OpenWAMTrainer.build_dataloader = build_dataloader_with_prefetch


def _patch_command_debug_full_state() -> None:
    """Retain one completed bounded debug state for an independent restore probe."""
    from openwam.train import openwam_trainer as native

    if os.environ.get("OPENWAM_GRIPPER_TARGET") != "dual_yam_command_v1":
        raise ValueError("command debug state capture requires the command target protocol")
    original_finish = native.OpenWAMTrainer.finish_training

    def finish_with_debug_state(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run):
        accumulation = int(self.cfg.training.gradient_accumulation_steps)
        if accumulation != 8 or global_step not in {16, 24, 32}:
            raise ValueError("command debug must finish at two to four complete optimizer updates")
        native.save_full_state(self.accelerator, output_path, global_step, global_step // accumulation, 0)
        return original_finish(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run)

    native.OpenWAMTrainer.finish_training = finish_with_debug_state
    native.finalize_keep_weights_only = native.manage_checkpoints


def main() -> None:
    bootstrap_command_kernel_caches()
    source_root = Path(os.environ["OPENWAM_SOURCE_ROOT"]).resolve(strict=True)
    native_entry = source_root / "scripts" / "train.py"
    if not native_entry.is_file():
        raise FileNotFoundError(f"OpenWAM train entry not found: {native_entry}")

    os.chdir(source_root)
    sys.path.insert(0, str(source_root))
    if os.environ.get("OPENWAM_DUAL_YAM_REAL") == "1":
        from native_real import enable_dual_yam_real

        enable_dual_yam_real()
    if os.environ.get("OPENWAM_GRIPPER_TARGET", "next_state") != "next_state":
        from native_real import enable_dual_yam_gripper_targets

        enable_dual_yam_gripper_targets()
    _patch_accumulation_contract()
    _patch_dataloader_prefetch()
    _patch_dataloader_wait()
    _patch_optimizer_evidence()
    if os.environ.get("OPENWAM_ACCUMULATION_MODE") == "native_epoch":
        _patch_dual_yam_epoch_resume()
    elif os.environ.get("OPENWAM_COMMAND_DEBUG_STATE") == "1":
        _patch_command_debug_full_state()
    sys.argv[0] = str(native_entry)
    runpy.run_path(str(native_entry), run_name="__main__")


if __name__ == "__main__":
    main()
