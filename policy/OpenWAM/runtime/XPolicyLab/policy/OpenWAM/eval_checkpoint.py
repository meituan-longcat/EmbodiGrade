"""Resolve OpenWAM weights using the requested evaluation protocol."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root


POLICY_DIR = Path(__file__).resolve().parent
EPOCH_PROTOCOL = "dual_yam_v12_epoch_v1"
PROMPTFIX_EPOCH_PROTOCOL = "dual_yam_v12_promptfix_epoch_v1"
REAL_V14_PROTOCOL = "arx_x5_real_v14_epoch_full_command_v1"
FULL_COMMAND_TARGET = "dual_yam_full_command_v1"


def is_none_like(value):
    return value is None or (
        isinstance(value, str) and value.strip().lower() in {"", "none", "null"}
    )


def resolve_native_checkpoint_directory(config, *, allow_child=False):
    root = resolve_checkpoint_root(
        config, POLICY_DIR / "work_dirs", policy_dir=POLICY_DIR,
        explicit_keys=("checkpoint_path",),
    )
    if config.get("checkpoint_protocol") == REAL_V14_PROTOCOL and root.is_file():
        return root.parent
    if not allow_child:
        return root

    def complete(path):
        return (path / "config.yaml").is_file() and any(path.glob("checkpoint_step_*.safetensors"))

    if complete(root):
        return root
    candidates = sorted(path for path in root.iterdir() if path.is_dir() and complete(path))
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected one self-contained OpenWAM checkpoint under {root}, got {candidates}")
    return candidates[0]


def _arx_training_position(native, saved, epoch, step):
    """Read the training dataset, microstep and zero-based epoch for one optimizer update."""
    from .v12_epoch_eval_checkpoint import _regular

    path = native.parent / "run_config.json"
    if not path.exists() and not path.is_symlink():
        # The native full-command trainer records each update alongside the weights.
        from .sft.full_command_targets import validate_full_command_metadata

        train = Path(saved.dataloader.dataset_dir)
        summary_path = train / "meta/conversion_summary.json"
        _regular(summary_path)
        summary = json.loads(summary_path.read_text())
        if (
            summary.get("dataset_contract") != "arx-x5-real"
            or summary.get("action_target_protocol") != FULL_COMMAND_TARGET
            or saved.training.output_path != str(native.parent)
        ):
            raise ValueError("Expected a native ARX-X5 full-command training run")
        validate_full_command_metadata(summary)
        metrics = native / "optimizer_metrics.csv"
        _regular(metrics)
        with metrics.open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["opt_step"] == str(step)]
        if type(step) is not int or step < 1 or len(rows) != 1:
            raise ValueError("Expected one recorded ARX-X5 optimizer update")
        micro, index = int(rows[0]["global_step"]), int(rows[0]["epoch"])
        if micro < step or not 0 <= index < saved.training.num_epochs:
            raise ValueError("Invalid ARX-X5 training counters")
        if epoch is not None and (
            type(epoch) is not int or epoch != index + 1 or micro != 2407 * epoch or step != 301 * epoch
        ):
            raise ValueError("Requested epoch differs from the recorded ARX-X5 training update")
        return train, micro, index

    if (
        type(epoch) is not int or epoch not in (1, 2, 3)
        or type(step) is not int or step != 301 * epoch
    ):
        raise ValueError("ARX-X5 evaluation requires the recorded optimizer step for epoch 1, 2 or 3")
    _regular(path)
    run = json.loads(path.read_text())
    expected = dict(
        contract="dual_yam_real_v14_20261106", stage="formal", env_cfg_type="arx_x5",
        native_checkpoint_protocol=REAL_V14_PROTOCOL, source_reference_frame="per_arm_base_link",
        source_eef_link="link6", source_eef_is_tcp=False, position_unit="m", quaternion_order="wxyz",
        action_target_protocol=FULL_COMMAND_TARGET, state_input="measured_state[t]",
        action_target_alignment={"arm": "action[t+k]", "gripper": "action[t+k]"},
        model_input_color_order="bgr", image_transport_color_order="RGB",
        native_num_epochs=10, warmup_optimizer_steps=301,
    )
    if any(run.get(key) != value or type(run.get(key)) is not type(value) for key, value in expected.items()):
        raise ValueError("The OpenWAM ARX-X5 training run differs from the native end-effector configuration")
    return Path(run["dataset_root"]), 2407 * epoch, epoch - 1


def _select_real_v14_checkpoint(config, checkpoint_dir, normalization_stats_path):
    from omegaconf import OmegaConf

    from .v12_epoch_eval_checkpoint import TOKENIZER_FILES, _absolute, _regular, _weights_header

    epoch = config.get("checkpoint_epoch")
    step = config.get("checkpoint_optimizer_step")
    if (config["env_cfg_type"], config.get("full_command_target"), config.get("input_color_order")) != (
        "arx_x5", FULL_COMMAND_TARGET, "bgr",
    ):
        raise ValueError("Physical robot evaluation requires ARX-X5, full end-effector commands and BGR input as used in training")

    native = _absolute(checkpoint_dir, "OpenWAM ARX-X5 native directory")
    path = native / "config.yaml"
    _regular(path)
    saved = OmegaConf.load(path)
    train, micro, index = _arx_training_position(native, saved, epoch, step)
    weights = native / f"checkpoint_step_{micro}.safetensors"
    declared = _absolute(config["checkpoint_path"], "OpenWAM ARX-X5 checkpoint path")
    if declared not in (native, weights):
        raise ValueError("Checkpoint path disagrees with the recorded OpenWAM ARX-X5 update")
    if not is_none_like(config.get("ckpt_name")):
        name = _absolute(config["ckpt_name"], "OpenWAM ARX-X5 checkpoint name")
        if name not in (native, weights):
            raise ValueError("Checkpoint name disagrees with the recorded OpenWAM ARX-X5 update")
    state = native / f"accel_state_step_{micro}" / "trainer_state.json"
    _regular(state)
    if json.loads(state.read_text()) != {"global_step": micro, "opt_step": step, "epoch": index}:
        raise ValueError("The OpenWAM ARX-X5 microstep, optimizer step or epoch differs from the native trainer state")

    train_stats = train / "meta" / "robodojo_real_arx_x5_full_command_v1_normalization_stats.npy"
    if (
        saved.dataloader.variant != "real" or saved.dataloader.embodiment != "arx_x5"
        or saved.dataloader.action_mode != "eef" or saved.training.num_epochs != 10
        or saved.dataloader.dataset_dir != str(train)
        or saved.dataloader.normalization_stats_path != str(train_stats)
    ):
        raise ValueError("The OpenWAM checkpoint does not reference its native ARX-X5 training data")
    stats = native / "normalization_stats.npy"
    if normalization_stats_path != stats:
        raise ValueError("ARX-X5 evaluation requires the normalization file saved with the checkpoint")
    if (
        max(_regular(stats).st_size, _regular(train_stats).st_size) > 1024**2
        or stats.read_bytes() != train_stats.read_bytes()
    ):
        raise ValueError("The OpenWAM checkpoint and ARX-X5 training data use different normalization statistics")
    for name, size in TOKENIZER_FILES.items():
        if _regular(native / "tokenizer/google/umt5-xxl" / name).st_size != size:
            raise ValueError("The tokenizer saved with this ARX-X5 run is incomplete")
    _weights_header(weights)
    return {
        "weights": weights, "native_dir": native, "epoch": epoch, "optimizer_step": step,
        "native_micro_step": micro, "checkpoint_protocol": REAL_V14_PROTOCOL,
        "normalization_stats": stats,
    }


def select_evaluation_checkpoint(config, checkpoint_dir, normalization_stats_path, source_root):
    """Return selected checkpoint metadata, or None for native latest-weight loading."""
    full_command = config.get("full_command_target") == FULL_COMMAND_TARGET
    protocol = config.get("checkpoint_protocol")
    epoch = config.get("checkpoint_epoch")
    step = config.get("checkpoint_optimizer_step")
    if protocol == REAL_V14_PROTOCOL:
        return _select_real_v14_checkpoint(config, checkpoint_dir, normalization_stats_path)
    if is_none_like(protocol):
        if not is_none_like(epoch):
            raise ValueError("checkpoint_epoch requires explicit dual_yam_v12_epoch_v1")
        if full_command:
            from .full_command_eval_checkpoint import validate_full_command_checkpoint_bundle

            return validate_full_command_checkpoint_bundle(
                checkpoint_dir, optimizer_step=None if is_none_like(step) else step,
                normalization_stats_path=normalization_stats_path, source_root=source_root,
            )
        if is_none_like(step):
            return None
        if config["env_cfg_type"] != "dual_yam":
            raise ValueError("exact optimizer-step selection is only available for dual_yam")
        if normalization_stats_path.resolve() != (checkpoint_dir / "normalization_stats.npy").resolve():
            raise ValueError("exact checkpoint evaluation requires same-run normalization stats")
        weights = select_optimizer_checkpoint(checkpoint_dir, step)
        return {"weights": weights, "optimizer_step": int(step)}

    if protocol not in {EPOCH_PROTOCOL, PROMPTFIX_EPOCH_PROTOCOL}:
        raise ValueError("Unknown explicit OpenWAM checkpoint_protocol")
    if not full_command:
        raise ValueError("Epoch inference requires the Dual-YAM full-command contract")
    if is_none_like(epoch):
        raise ValueError("Set checkpoint_epoch for Dual-YAM epoch inference")

    if protocol == PROMPTFIX_EPOCH_PROTOCOL:
        from .portable_promptfix import select_portable_promptfix_e3

        selection = select_portable_promptfix_e3(
            checkpoint_dir, epoch=epoch,
            normalization_stats_path=normalization_stats_path, source_root=source_root,
        )
        open_loop_checkpoint = config.get("open_loop_checkpoint")
        if open_loop_checkpoint is not None and Path(open_loop_checkpoint).resolve() != selection["weights"]:
            raise ValueError("The open-loop checkpoint must match the verified epoch 3 weights in the portable bundle")
    else:
        from .v12_epoch_eval_checkpoint import select_v12_epoch_checkpoint

        selection = select_v12_epoch_checkpoint(
            checkpoint_dir, epoch=int(epoch),
            normalization_stats_path=normalization_stats_path, source_root=source_root,
        )
    if not is_none_like(step) and int(step) != selection["optimizer_step"]:
        raise ValueError("checkpoint_optimizer_step disagrees with the selected Dual-YAM epoch")
    return selection


def select_optimizer_checkpoint(checkpoint_dir: Path, optimizer_step: object) -> Path:
    """Return one same-run safetensors file or fail closed.

    ``checkpoint_dir`` is the native directory containing ``config.yaml`` and
    ``normalization_stats.npy``; its parent contains ``checkpoint_index.json``.
    The step is the *optimizer* counter, not OpenWAM's native micro-step.
    """
    text = str(optimizer_step).strip()
    if not text.isdecimal() or int(text) < 1:
        raise ValueError(f"checkpoint_optimizer_step must be positive, got {optimizer_step!r}")
    step = int(text)
    native = Path(checkpoint_dir).expanduser().resolve(strict=True)
    if not native.is_dir():
        raise NotADirectoryError(native)
    for name in ("config.yaml", "normalization_stats.npy"):
        if not (native / name).is_file():
            raise FileNotFoundError(f"same-run OpenWAM asset is missing: {native / name}")

    index_path = native.parent / "checkpoint_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("stage") not in {"dualyam_real_10epoch", "dualyam_sim_10epoch"} or index.get("optimizer_interval") != 2000:
        raise ValueError(f"not a completed dual_yam 2k inventory: {index_path}")
    entries = index.get("eval_milestones")
    if not isinstance(entries, list):
        raise ValueError(f"invalid OpenWAM checkpoint inventory: {index_path}")
    entries = [*entries, index.get("final")]
    matches = [row for row in entries if isinstance(row, dict) and row.get("optimizer_step") == step]
    if len(matches) != 1:
        raise ValueError(f"optimizer step {step} is absent or duplicated in {index_path}")

    row = matches[0]
    micro_step = row.get("native_micro_step")
    if not isinstance(micro_step, int) or micro_step < 1:
        raise ValueError(f"invalid native micro-step for optimizer step {step}")
    expected_name = f"checkpoint_step_{micro_step}.safetensors"
    declared = Path(str(row.get("weights", ""))).expanduser().resolve(strict=True)
    if declared.parent != native or declared.name != expected_name:
        raise ValueError(
            f"inventory weight is not the expected file in the selected native run: {declared}"
        )
    expected_bytes = row.get("bytes")
    if not isinstance(expected_bytes, int) or expected_bytes < 1 or declared.stat().st_size != expected_bytes:
        raise ValueError(f"OpenWAM checkpoint size differs from completed inventory: {declared}")
    return declared
