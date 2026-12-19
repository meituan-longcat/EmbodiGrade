"""Isolated full-command startup, reusing unchanged native trainer patches."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def bootstrap_full_command_kernel_caches(environ=None) -> dict[str, str]:
    """Reuse the proven local-cache layout without spoofing process protocol."""
    env = os.environ if environ is None else environ
    if env.get("OPENWAM_FULL_COMMAND_TARGET") != "dual_yam_full_command_v1":
        raise ValueError("full command entry requires explicit OPENWAM_FULL_COMMAND_TARGET=dual_yam_full_command_v1")
    if env.get("OPENWAM_GRIPPER_TARGET", "next_state") != "next_state":
        raise ValueError("full command entry cannot enable the legacy gripper-only patch")
    if env.get("OPENWAM_IDENTITY_MODE") != "metadata":
        raise ValueError("full command entry requires OPENWAM_IDENTITY_MODE=metadata")
    try:
        from .train_entry import bootstrap_command_kernel_caches
    except ImportError:
        from train_entry import bootstrap_command_kernel_caches
    # Only the helper's local argument has the legacy selector; the actual
    # process environment retains next_state and its explicit full protocol.
    cache_env = dict(env)
    cache_env["OPENWAM_GRIPPER_TARGET"] = "dual_yam_command_v1"
    updates = bootstrap_command_kernel_caches(cache_env)
    env.update(updates)
    return updates


def _patch_full_command_debug_full_state() -> None:
    from openwam.train import openwam_trainer as native

    if os.environ.get("OPENWAM_FULL_COMMAND_TARGET") != "dual_yam_full_command_v1":
        raise ValueError("full command debug state capture requires the full command protocol")
    original_finish = native.OpenWAMTrainer.finish_training

    def finish_with_debug_state(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run):
        accumulation = int(self.cfg.training.gradient_accumulation_steps)
        if accumulation != 8 or global_step not in {16, 24, 32}:
            raise ValueError("full command debug must finish at two to four complete optimizer updates")
        native.save_full_state(self.accelerator, output_path, global_step, global_step // accumulation, 0)
        return original_finish(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run)

    native.OpenWAMTrainer.finish_training = finish_with_debug_state
    native.finalize_keep_weights_only = native.manage_checkpoints


def main() -> None:
    bootstrap_full_command_kernel_caches()
    source_root = Path(os.environ["OPENWAM_SOURCE_ROOT"]).resolve(strict=True)
    native_entry = source_root / "scripts/train.py"
    if not native_entry.is_file():
        raise FileNotFoundError(f"OpenWAM train entry not found: {native_entry}")
    os.chdir(source_root)
    sys.path.insert(0, str(source_root))
    try:
        from .native_full_command import enable_dual_yam_full_command_targets
        from . import train_entry
    except ImportError:
        from native_full_command import enable_dual_yam_full_command_targets
        import train_entry

    enable_dual_yam_full_command_targets()
    train_entry._patch_accumulation_contract()
    train_entry._patch_dataloader_prefetch()
    train_entry._patch_dataloader_wait()
    train_entry._patch_optimizer_evidence()
    if os.environ.get("OPENWAM_ACCUMULATION_MODE") == "native_epoch":
        train_entry._patch_dual_yam_epoch_resume()
    elif os.environ.get("OPENWAM_COMMAND_DEBUG_STATE") == "1":
        _patch_full_command_debug_full_state()
    from v12_local_validation import enable_bounded_validation
    enable_bounded_validation()
    sys.argv[0] = str(native_entry)
    runpy.run_path(str(native_entry), run_name="__main__")


if __name__ == "__main__":
    main()
