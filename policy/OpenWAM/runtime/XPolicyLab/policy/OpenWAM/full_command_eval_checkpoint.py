"""Self-contained, explicitly opted-in Dual-YAM full-command checkpoint gate.

No model/tensor payload, live TRAIN files, hashes or GPU are used. Legacy
OpenWAM selectors remain separate. The complete formal inventory is checked
semantically; only the selected weight must be present in an inference bundle.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping
from pathlib import Path

import numpy as np

NATIVE_TARGET = "next_state"
FULL_COMMAND_TARGET = "dual_yam_full_command_v1"
FULL_COMMAND_TRAINING_TARGET = "current_control_command.eef"
FULL_COMMAND_STATS_FILENAME = "robodojo_real_dual_yam_full_command_v1_normalization_stats.npy"
STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")
ACTION_TARGET_ALIGNMENT = {"arm": "action[t+k]", "gripper": "action[t+k]"}
ACTION_TARGET = "arm=action[t],gripper=action[t]"

MICRO_STEPS_PER_EPOCH = 15315
OPT_STEPS_PER_EPOCH = 1915
SIM_MICRO_STEPS_PER_EPOCH = 14648
SIM_OPT_STEPS_PER_EPOCH = 1831
NUM_EPOCHS = 10
REAL_STAGE = "dualyam_real_10epoch"
SIM_STAGE = "dualyam_sim_10epoch"
V12_SIM_STAGE = "dualyam_sim_v12_10epoch"

EXPECTED_WEIGHT_BYTES = 24813767464
SCHEMA = "openwam_full_command_checkpoint_index_v1"
DOMAINS = {
    "real_robot": ("real", "dualyam_real_10epoch", 1054, 491114, 490060),
    "eva_sim": ("sim", "dualyam_sim_10epoch", 969, 469699, 468730),
}


def epoch_steps(stage: str = REAL_STAGE) -> tuple[int, int]:
    if stage == REAL_STAGE:
        return MICRO_STEPS_PER_EPOCH, OPT_STEPS_PER_EPOCH
    if stage == SIM_STAGE:
        return SIM_MICRO_STEPS_PER_EPOCH, SIM_OPT_STEPS_PER_EPOCH
    if stage == V12_SIM_STAGE:
        # Excluding 950 terminal anchors from 627,702 Dual-YAM frames leaves 626,752 windows.
        # Native micro=4, 8 ranks, Accelerate epoch-tail accumulation flush.
        return 19586, 2449
    raise ValueError(f"unsupported dual_yam recovery stage: {stage!r}")


def micro_step_at_optimizer_step(opt_step: int, stage: str = REAL_STAGE) -> int:
    """Map the native optimizer counter to its exact micro-step after epoch flushes."""
    micro_per_epoch, opt_per_epoch = epoch_steps(stage)
    if not 1 <= opt_step <= NUM_EPOCHS * opt_per_epoch:
        raise ValueError(f"optimizer step is outside the 10-epoch contract: {opt_step}")
    epoch, within = divmod(opt_step - 1, opt_per_epoch)
    return epoch * micro_per_epoch + min((within + 1) * 8, micro_per_epoch)


def validate_dual_yam_full_metadata(summary: Mapping) -> None:
    if not isinstance(summary, Mapping):
        raise ValueError("full command targets require Dual-YAM conversion metadata")
    domain = summary.get("source_domain")
    split_root = Path(str(summary.get("source_split_root", "")))
    expected = {
        "env_cfg_type": "dual_yam", "variant": "real", "source_split": "train",
        "action_type": "ee", "action_dim": 16, "native_raw_eef_dim": 20,
        "native_unified_action_dim": 80, "pose_frame": "per_arm_robot_base",
        "position_unit": "m", "quaternion_order": "wxyz", "rgb_contract": True,
    }
    version = summary.get("dataset_contract", "dual_yam_generalization_v1")
    source_name_matches = split_root.name == "train_v1.2"
    if version == "dual_yam_sim_v1_2" and os.environ.get("XPOLICYLAB_V12_DATA_REVISION") == "promptfix_20261101":
        from XPolicyLab.utils.dual_yam_promptfix_v12 import validate_raw_root
        validate_raw_root(split_root)
        source_name_matches = True
    source_matches = (
        split_root.parts[-3:] == ("generalization_v1", domain, "dual_yam")
        if version == "dual_yam_generalization_v1" else
        version == "dual_yam_sim_v1_2" and domain == "eva_sim" and source_name_matches
        and summary.get("source_format") == "lerobot_v2.1_native_train"
        and summary.get("source_manifest_episodes") == 950
        and isinstance(summary.get("source_metadata"), Mapping)
        and set(summary["source_metadata"]) == {"info.json", "episodes.jsonl", "tasks.jsonl"}
    )
    if (domain not in {"eva_sim", "real_robot"}
            or not source_matches
            or any(summary.get(key) != value for key, value in expected.items())):
        raise ValueError("full command targets require verified Dual-YAM TRAIN per-arm-base/m/wxyz/RGB metadata")
    protocol = summary.get("action_target_protocol", summary.get("gripper_target_protocol", NATIVE_TARGET))
    if protocol not in {NATIVE_TARGET, FULL_COMMAND_TARGET}:
        raise ValueError("full command view cannot reuse a different target protocol, including a gripper-only view")
    if summary.get("gripper_target_protocol", protocol) != protocol:
        raise ValueError("action and gripper target protocols disagree")
    if protocol == FULL_COMMAND_TARGET:
        if (summary.get("training_target") != FULL_COMMAND_TRAINING_TARGET
                or summary.get("action_target_alignment") != ACTION_TARGET_ALIGNMENT
                or summary.get("state_input") != "measured_state[t]"
                or summary.get("normalization_stats") != f"meta/{FULL_COMMAND_STATS_FILENAME}"
                or summary.get("identity_mode") != "metadata"):
            raise ValueError("full command conversion target, alignment, state input or statistics identity disagree")
    elif summary.get("training_target") != "next_achieved_state.eef":
        raise ValueError("native conversion must retain its original next-state target identity")
    counts = tuple(summary.get(key) for key in ("episodes_converted", "frames_converted", "training_windows"))
    if any(type(value) is not int or value < 1 for value in counts):
        raise ValueError("Dual-YAM conversion requires positive integer episode/frame/window counts")
    episodes, frames, windows = counts
    if frames - episodes != windows or frames < 2 * episodes:
        raise ValueError("Dual-YAM conversion counts disagree with native T-1 windows")


def validate_full_command_stats_payload(payload: Mapping, summary: Mapping) -> None:
    validate_dual_yam_full_metadata(summary)
    _validate_full_command_statistics(payload, summary)


def _validate_full_command_statistics(payload: Mapping, summary: Mapping) -> None:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("metadata"), Mapping):
        raise ValueError("full command statistics require metadata")
    metadata = payload["metadata"]
    if (metadata.get("action_target_protocol") != FULL_COMMAND_TARGET
            or metadata.get("gripper_target_protocol") != FULL_COMMAND_TARGET
            or metadata.get("action_target") != ACTION_TARGET
            or metadata.get("identity_mode") != "metadata"
            or metadata.get("hashes_computed") is not False
            or metadata.get("pool") != "current_command_only"
            or metadata.get("state_normalization") != "unchanged_native_measured_state_pool"):
        raise ValueError("full command statistics use a different protocol, alignment or normalization pool")
    identities = {"mean": 0., "std": 1., "min": -1., "max": 1., "q01": -1., "q99": 1.}
    rot_dims = [*range(3, 9), *range(13, 19)]
    for name in ("eef", "eef_state"):
        block = payload.get(name)
        if not isinstance(block, Mapping):
            raise ValueError(f"full command statistics require {name}")
        for key in STAT_KEYS:
            vector = np.asarray(block.get(key))
            if vector.shape != (20,) or vector.dtype.kind not in "fiu" or not np.all(np.isfinite(vector)):
                raise ValueError(f"{name}.{key} must be finite raw EEF20 statistics")
            if not np.array_equal(vector[rot_dims], np.full(12, identities[key])):
                raise ValueError(f"{name}.{key} must preserve native identity rot6D statistics")
        if np.any(np.asarray(block["std"]) <= 0) or np.any(np.asarray(block["max"]) < np.asarray(block["min"])) or np.any(np.asarray(block["q99"]) < np.asarray(block["q01"])):
            raise ValueError(f"{name} statistics have invalid std or ranges")
    if (metadata.get("state_rows") != summary["frames_converted"]
            or metadata.get("action_rows") != summary["training_windows"]
            or metadata.get("episodes") != summary["episodes_converted"]
            or metadata.get("num_timesteps") != summary["training_windows"]
            or payload.get("num_timesteps") != summary["training_windows"]):
        raise ValueError("full command statistics row counts differ from conversion metadata")


def _absolute(value, label: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be an absolute, non-traversing path")
    return path


def _regular(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size < 1:
        raise ValueError(f"missing, empty or unsafe full-command asset: {path}")
    if path.resolve(strict=True) != path:
        raise ValueError(f"full-command asset path resolves through a symlink: {path}")


def _positive_step(value) -> int:
    if isinstance(value, bool) or (not isinstance(value, (str, int))):
        raise ValueError("checkpoint_optimizer_step must be a positive integer")
    text = str(value).strip()
    if not text.isascii() or not text.isdecimal() or int(text) < 1:
        raise ValueError("checkpoint_optimizer_step must be a positive integer")
    return int(text)


def _safetensors_header_count(path: Path) -> int:
    """Read only the bounded metadata header, never the tensor payload."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("selected full-command weights have a truncated header")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= 16 * 1024 * 1024:
            raise ValueError("selected full-command weights have an unsafe header length")
        raw = handle.read(length)
        if len(raw) != length:
            raise ValueError("selected full-command weights have a truncated header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError("selected full-command weights have invalid tensor metadata")
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    payload_size = path.stat().st_size - 8 - length
    if not tensors or payload_size < 0:
        raise ValueError("selected full-command weights have no tensor metadata")
    for value in tensors.values():
        if not isinstance(value, dict) or not {"dtype", "shape", "data_offsets"}.issubset(value):
            raise ValueError("selected full-command weights have invalid tensor metadata")
        offsets, shape = value["data_offsets"], value["shape"]
        if (not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape)
                or not isinstance(value["dtype"], str)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= payload_size):
            raise ValueError("selected full-command weights have invalid tensor shape or offsets")
    return len(tensors)


def validate_full_command_checkpoint_bundle(
    checkpoint_dir: Path, *, optimizer_step=None, normalization_stats_path=None, source_root=None,
) -> dict:
    """Return selected same-run weights after a full-command-only metadata gate.

The saved statistics embed the complete TRAIN conversion identity; serving
does not require the original dataset or compiler/checkpoint recovery states.
Bounded debug runs are accepted only for default final structural smoke, not
for explicit optimizer-step selection or a formal evaluation curve.
"""
    from omegaconf import OmegaConf

    declared_native = _absolute(checkpoint_dir, "checkpoint_dir")
    if declared_native.is_symlink() or not declared_native.is_dir():
        raise ValueError("full-command checkpoint must be a real native directory")
    native = declared_native.resolve(strict=True)
    if native != declared_native:
        raise ValueError("full-command checkpoint directory resolves through a symlink")
    if source_root is not None:
        # Check the selected runtime package, not the archived SH filesystem
        # spelling: inference bundles may be migrated to another cluster.
        runtime_source = _absolute(source_root, "source_root")
        if not (runtime_source / "openwam").is_dir():
            raise ValueError("selected full-command runtime source package is missing")
    index_path = native.parent / "checkpoint_index.json"
    run_path = native.parent / "run_config.json"
    native_config_path = native / "config.yaml"
    stats_path = native / "normalization_stats.npy"
    for path in (index_path, run_path, native_config_path, stats_path):
        _regular(path)
    if normalization_stats_path is not None and _absolute(normalization_stats_path, "normalization_stats_path") != stats_path:
        raise ValueError("full-command inference requires the same-run normalization_stats.npy")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    stats = np.load(stats_path, allow_pickle=True).item()
    if not isinstance(stats, dict) or not isinstance(stats.get("metadata"), dict):
        raise ValueError("full-command checkpoint statistics have no metadata")
    summary = stats["metadata"].get("dataset_summary_identity")
    validate_full_command_stats_payload(stats, summary)
    domain = summary.get("source_domain")
    if domain not in DOMAINS:
        raise ValueError("full-command checkpoint has an unsupported source domain")
    label, native_stage, episodes, frames, windows = DOMAINS[domain]
    frame_contract = {
        "variant": "real", "embodiment": "dual_yam",
        "contract_id": "robodojo-real-native-eef20-v1",
        "source_frame": "per_arm_robot_base_position_and_orientation_wxyz",
        "target_frame": "per_arm_robot_base", "gripper_convention": "zero_closed_one_open",
    }
    if any(stats["metadata"].get(key) != value for key, value in frame_contract.items()):
        raise ValueError("full-command checkpoint statistics have a different frame/gripper contract")
    if (summary["episodes_converted"], summary["frames_converted"], summary["training_windows"]) != (episodes, frames, windows):
        raise ValueError("full-command checkpoint statistics differ from the complete TRAIN corpus")
    if (
        run.get("status") != "complete" or run.get("exit_code") != 0
        or run.get("action_target_protocol") != FULL_COMMAND_TARGET
        or run.get("gripper_target_protocol") != FULL_COMMAND_TARGET
        or run.get("full_command_target_protocol") != FULL_COMMAND_TARGET
        or run.get("identity_mode") != "metadata" or run.get("source_domain") != domain
        or run.get("training_target") != FULL_COMMAND_TRAINING_TARGET
        or run.get("state_input") != "measured_state[t]"
        or run.get("action_target_alignment") != {"arm": "action[t+k]", "gripper": "action[t+k]"}
        or run.get("state_normalization_stats_block") != "eef_state"
        or run.get("action_normalization_stats_block") != "eef"
        or _absolute(run.get("checkpoint_dir"), "run checkpoint_dir") != native
        or run.get("env_cfg_type") != "dual_yam" or run.get("action_type") != "ee"
        or run.get("dataset_variant") != "real"
        or run.get("native_weights_bytes") != EXPECTED_WEIGHT_BYTES
    ):
        raise ValueError("not a complete same-run Dual-YAM full-command checkpoint")
    if (
        index.get("schema") != SCHEMA or index.get("stage") != run.get("stage")
        or index.get("action_target_protocol") != FULL_COMMAND_TARGET
        or index.get("identity_mode") != "metadata" or index.get("source_domain") != domain
    ):
        raise ValueError("full-command checkpoint inventory schema, protocol or domain differs")
    formal_stage = f"dualyam_{label}_full_command_10epoch"
    debug_stage = f"dualyam_{label}_full_command_2gpu_debug"
    formal = run.get("stage") == formal_stage
    debug = run.get("stage") == debug_stage
    if not formal and not debug:
        raise ValueError("unsupported full-command checkpoint stage")
    micro_per_epoch, opt_per_epoch = epoch_steps(native_stage)
    if formal:
        expected_opt, expected_micro = 10 * opt_per_epoch, 10 * micro_per_epoch
        expected_steps = {step: micro_step_at_optimizer_step(step, native_stage)
                          for step in range(2000, expected_opt, 2000)}
        expected_budget = {
            "world_size": 8, "global_batch_size": 256, "accumulation_mode": "native_epoch",
            "optimizer_checkpoint_interval": 2000, "native_num_epochs": 10,
            "native_epoch_stage": native_stage, "native_micro_steps_per_epoch": micro_per_epoch,
            "optimizer_steps_per_epoch": opt_per_epoch,
        }
    else:
        if optimizer_step is not None:
            raise ValueError("bounded debug checkpoints cannot be selected as formal optimizer-step evaluations")
        expected_opt, expected_micro = 4, 32
        expected_steps = {}
        expected_budget = {
            "world_size": 2, "global_batch_size": 64, "accumulation_mode": "continuous",
            "optimizer_checkpoint_interval": 0, "native_num_epochs": None, "gpu_ids": "0,1",
        }
    expected_budget.update(
        optimizer_steps=expected_opt, native_micro_steps=expected_micro,
        micro_batch_size=4, gradient_accumulation_steps=8,
    )
    if any(run.get(key) != value for key, value in expected_budget.items()):
        raise ValueError("full-command run budget differs from its stage")
    if index.get("optimizer_interval") != (2000 if formal else 0):
        raise ValueError("full-command checkpoint interval differs")
    entries = index.get("eval_milestones")
    if not isinstance(entries, list) or len(entries) != len(expected_steps):
        raise ValueError("full-command milestone inventory is incomplete")
    rows = {}
    for row in [*entries, index.get("final")]:
        if not isinstance(row, dict):
            raise ValueError("full-command inventory has an invalid row")
        opt, micro = row.get("optimizer_step"), row.get("native_micro_step")
        if type(opt) is not int or type(micro) is not int or opt < 1 or micro < 1 or opt in rows:
            raise ValueError("full-command inventory has invalid or duplicate counters")
        path = _absolute(row.get("weights"), "inventory weight")
        if path.parent != native or path.name != f"checkpoint_step_{micro}.safetensors":
            raise ValueError("full-command inventory weight is outside the exact native run")
        if type(row.get("bytes")) is not int or row["bytes"] != EXPECTED_WEIGHT_BYTES or type(row.get("tensor_count")) is not int or row["tensor_count"] < 1:
            raise ValueError("full-command inventory weight size/tensor count differs")
        if path.is_symlink():
            raise ValueError("full-command inventory cannot point to symlink weights")
        rows[opt] = row
    expected_steps[expected_opt] = expected_micro
    if {opt: row["native_micro_step"] for opt, row in rows.items()} != expected_steps:
        raise ValueError("full-command milestone/final optimizer-to-micro mapping differs")
    if index["final"]["optimizer_step"] != expected_opt or index["final"]["native_micro_step"] != expected_micro:
        raise ValueError("full-command final inventory counters differ")
    recovery = [micro_per_epoch * epoch for epoch in range(1, 11)] if formal else [32]
    if index.get("recovery_epoch_weight_micro_steps") != recovery or index.get("retained_full_state_micro_steps") != (recovery[-2:] if formal else recovery):
        raise ValueError("full-command archived recovery inventory differs")
    saved = OmegaConf.load(native_config_path)
    train, data = saved.get("training"), saved.get("dataloader")
    if train is None or data is None:
        raise ValueError("saved native full-command configuration is incomplete")
    declared_dataset = _absolute(run.get("dataset_root"), "archived dataset_root")
    declared_stats = _absolute(run.get("normalization_stats_path"), "archived normalization_stats_path")
    if declared_stats != declared_dataset / "meta" / FULL_COMMAND_STATS_FILENAME:
        raise ValueError("archived full-command statistics binding is not protocol-specific")
    expected_data = {
        "dataset_dir": str(declared_dataset), "normalization_stats_path": str(declared_stats),
        "variant": "real", "embodiment": "dual_yam", "action_mode": "eef", "normalize_mode": "min-max",
        "num_frames": 33, "video_stride": 4, "height": 384, "width": 320, "unify_action": True,
    }
    if any(data.get(key) != value for key, value in expected_data.items()) or list(data.get("unify_action_map", [])) != ["0-9", "34-43"]:
        raise ValueError("saved native full-command data/window configuration differs")
    if (train.get("num_epochs") != (10 if formal else None) or train.get("max_steps") != (None if formal else 32)
            or train.get("batch_size") != 4 or train.get("gradient_accumulation_steps") != 8
            or saved.get("project", {}).get("seed") != 42):
        raise ValueError("saved native full-command budget/seed differs")
    step = expected_opt if optimizer_step is None else _positive_step(optimizer_step)
    if step not in rows:
        raise ValueError(f"optimizer step {step} is not a completed full-command milestone or final")
    selected = _absolute(rows[step]["weights"], "selected weights")
    _regular(selected)
    if selected.stat().st_size != EXPECTED_WEIGHT_BYTES:
        raise ValueError("selected full-command weights are truncated")
    if _safetensors_header_count(selected) != rows[step]["tensor_count"]:
        raise ValueError("selected full-command tensor header differs from the completed inventory")
    return {
        "weights": selected, "optimizer_step": step, "native_micro_step": rows[step]["native_micro_step"],
        "source_domain": domain, "stage": run["stage"], "full_command_target": FULL_COMMAND_TARGET,
        "normalization_stats_path": stats_path, "self_contained_inference_bundle": True,
    }


def select_full_command_optimizer_checkpoint(checkpoint_dir: Path, optimizer_step: object) -> Path:
    return validate_full_command_checkpoint_bundle(checkpoint_dir, optimizer_step=optimizer_step)["weights"]
