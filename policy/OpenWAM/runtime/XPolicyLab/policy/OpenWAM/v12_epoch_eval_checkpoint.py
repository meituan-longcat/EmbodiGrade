"""Validate a Dual-YAM epoch checkpoint for inference, even during training.

This is not the legacy full-command/final-run validator. It selects only an
already stable, structurally complete epoch weight and its self-contained
TRAIN statistics/config/tokenizer. It never changes the training run, requires
no optimizer state and makes no final-training or numerical-inference claim.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import stat
import struct
import time

import numpy as np
from omegaconf import OmegaConf

from .full_command_eval_checkpoint import (
    ACTION_TARGET_ALIGNMENT, FULL_COMMAND_TARGET, FULL_COMMAND_TRAINING_TARGET,
    validate_full_command_stats_payload,
)

RUN_NAME = "dual_yam_sim_v12_epoch10_pro6000d_20261024_v2"
NATIVE_NAME = "2026-10-24_09-00-15"
MICRO_PER_EPOCH = 19586
OPTIMIZER_PER_EPOCH = 2449
EXPECTED_WEIGHT_BYTES = 24813767464
EXPECTED_TENSOR_COUNT = 2089
MIN_STABLE_SECONDS = 30
TOKENIZER_FILES = {
    "special_tokens_map.json": 6623, "spiece.model": 4548313,
    "tokenizer.json": 16837417, "tokenizer_config.json": 61728,
}
SCHEMA = "openwam_v12_epoch_inference_selection_v1"


def _absolute(path, label):
    result = Path(path)
    if not result.is_absolute() or ".." in result.parts:
        raise ValueError(label + " must be an absolute non-traversing path")
    # No directory or leaf symlinks: an inference bundle must not unexpectedly
    # follow a different checkpoint/run, including across regional mounts.
    if result.resolve(strict=True) != result or result.is_symlink():
        raise ValueError(label + " must not resolve through a symlink")
    return result


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size < 1:
        raise ValueError("Missing, empty or unsafe epoch inference asset: " + str(path))
    if path.resolve(strict=True) != path:
        raise ValueError("Epoch inference asset resolves through a symlink: " + str(path))
    return info


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _exact(actual, expected, label):
    for key, value in expected.items():
        if actual.get(key) != value or type(actual.get(key)) is not type(value):
            raise ValueError(f"{label} differs at {key}")


def _weights_header(path):
    """Read bounded metadata, proving complete contiguous BF16 tensor layout."""
    info = _regular(path)
    if info.st_size != EXPECTED_WEIGHT_BYTES:
        raise ValueError("Selected epoch safetensors size differs from native weights")
    with path.open("rb") as stream:
        if _identity(os.fstat(stream.fileno())) != _identity(info):
            raise ValueError("Selected epoch weights changed before opening")
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= 16 * 1024 * 1024 or size % 8:
            raise ValueError("Unsafe safetensors header size")
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("Truncated safetensors header")
        header = json.loads(raw)
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors header mapping")
        intervals = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(name, str) or not isinstance(tensor, dict):
                raise ValueError("Invalid safetensors tensor entry")
            shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
            if (tensor.get("dtype") != "BF16" or not isinstance(shape, list)
                    or any(type(dim) is not int or dim < 0 for dim in shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(offset) is not int for offset in offsets)
                    or offsets[0] < 0 or offsets[1] - offsets[0] != math.prod(shape) * 2):
                raise ValueError("Invalid BF16 tensor shape/offsets in selected epoch")
            intervals.append(tuple(offsets))
        if len(intervals) != EXPECTED_TENSOR_COUNT:
            raise ValueError("Selected epoch tensor count differs from native architecture")
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise ValueError("Selected epoch tensor payload has overlap or gaps")
            cursor = end
        if cursor != info.st_size - size - 8:
            raise ValueError("Selected epoch tensor payload is incomplete or has trailing bytes")
        if _identity(os.fstat(stream.fileno())) != _identity(info):
            raise ValueError("Selected epoch weights changed while reading metadata")
    return len(intervals)


def _validate_run(run):
    _exact(run, {
        "stage": "dualyam_sim_v12_full_command_10epoch", "source_domain": "eva_sim",
        "dataset_contract": "dual_yam_sim_v1_2", "checkpoint_protocol": "dual_yam_v12_epoch_v1",
        "checkpoint_unit": "epoch", "checkpoint_count": 10, "final_is_epoch": 10,
        "initial_full_state_role": "recovery_only_not_an_eval_model",
        "native_epoch_stage": "dualyam_sim_v12_10epoch", "native_micro_steps_per_epoch": MICRO_PER_EPOCH,
        "optimizer_steps_per_epoch": OPTIMIZER_PER_EPOCH, "native_num_epochs": 10,
        "optimizer_steps": 24490, "native_micro_steps": 195860, "world_size": 8,
        "micro_batch_size": 4, "gradient_accumulation_steps": 8, "global_batch_size": 256,
        "accumulation_mode": "native_epoch", "gradient_accumulation_sync_with_dataloader": True,
        "save_every_micro_steps": MICRO_PER_EPOCH, "optimizer_checkpoint_interval": 0,
        "scheduler_optimizer_steps": 60000, "warmup_optimizer_steps": 3000, "seed": 42,
        "action_type": "ee", "env_cfg_type": "dual_yam", "dataset_variant": "real",
        "identity_mode": "metadata", "action_target_protocol": FULL_COMMAND_TARGET,
        "gripper_target_protocol": FULL_COMMAND_TARGET, "full_command_target_protocol": FULL_COMMAND_TARGET,
        "training_target": FULL_COMMAND_TRAINING_TARGET, "state_input": "measured_state[t]",
        "action_target_alignment": ACTION_TARGET_ALIGNMENT, "state_normalization_stats_block": "eef_state",
        "action_normalization_stats_block": "eef", "episodes": 950, "frames": 627702,
        "unique_windows": 626752, "native_weights_bytes": EXPECTED_WEIGHT_BYTES,
        "native_tensor_count": EXPECTED_TENSOR_COUNT,
        "native_model_kind": "official foundation base checkpoint",
        "initialization": "official_native_base_cold_start",
    }, "Original Dual-YAM run settings")
    if run.get("status") not in {"running", "complete"}:
        raise ValueError("The selected Dual-YAM run must be running or complete")
    if run["status"] == "complete" and run.get("exit_code") != 0:
        raise ValueError("Completed training must retain native exit_code=0")
    archived = Path(str(run.get("output", "")))
    if not archived.is_absolute() or archived.name != RUN_NAME:
        raise ValueError("Run provenance names a different original experiment")
    roots = run.get("path_roots_identity", {})
    if (roots.get("path_contract") != "dual_yam_v12_hl_code_assets_v1"
            or roots.get("source_revision") != "437c594ad49ed52e38be78829b750ced89635bdf"
            or roots.get("source_dirty") != "false"):
        raise ValueError("The source revision or provenance differs from the original Dual-YAM run")


def _validate_config(config, run):
    data, training, model = config.get("dataloader", {}), config.get("training", {}), config.get("model", {})
    _exact(data, {"dataset_dir": run["dataset_root"], "normalization_stats_path": run["normalization_stats_path"],
        "variant": "real", "embodiment": "dual_yam", "action_mode": "eef", "unify_action": True,
        "unify_action_map": ["0-9", "34-43"], "unify_state_map": None, "num_frames": 33,
        "video_stride": 4, "window_stride": 1, "split": "train", "height": 384, "width": 320,
        "multiview": True, "camera_layout": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
        "target_camera": "cam_head", "normalize_mode": "min-max"}, "Saved Dual-YAM data loader")
    _exact(training, {"num_epochs": 10, "max_steps": None, "batch_size": 4,
        "gradient_accumulation_steps": 8, "mixed_precision": "bf16", "zero_stage": 2,
        "learning_rate": 0.0001, "lr_scheduler": "cosine", "warmup_ratio": 0.05,
        "save_steps": MICRO_PER_EPOCH, "keep_last_k_ckpts": 10,
        "finetune_ckpt_path": run["native_checkpoint"], "resume_ckpt_path": None}, "Saved Dual-YAM training configuration")
    _exact(config.get("project", {}), {"seed": 42}, "Saved Dual-YAM seed")
    _exact(model.get("architecture", {}), {"framework": "dual_system", "variant": "joint_self_attn",
        "action_dim": 80, "state_dim": 80, "use_proprioception": True}, "Saved native architecture")
    video = model.get("video_backbone", {})
    _exact(video, {"name": "wan22_ti2v_5b"}, "Saved video backbone")
    components = {item.get("attr"): item.get("model_class") for item in video.get("components", [])}
    _exact(components, {"dit": "openwam.model.video_backbone.wan.models.dit.WanModel",
        "vae": "openwam.model.video_backbone.wan.models.vae.WanVideoVAE38",
        "text_encoder": "openwam.model.video_backbone.wan.models.text_encoder.WanTextEncoder"}, "Self-contained model components")
    _exact(video.get("tokenizer", {}), {"subdir": "tokenizer/google/umt5-xxl"}, "Saved tokenizer")


def select_v12_epoch_checkpoint(checkpoint_root, *, epoch, normalization_stats_path=None, source_root=None):
    """Select one explicit epoch of this original run, locally or after copying.

    ``checkpoint_root`` is either the named run root (with run_config.json) or
    its exact native timestamp directory. Migration may change the regional
    prefix but not the native layout or archived original training identity.
    No original TRAIN files, final index, recovery state, GPU or hashes needed.
    """
    if type(epoch) is not int or not 1 <= epoch <= 10:
        raise ValueError("epoch must be an explicit integer in 1..10")
    root = _absolute(checkpoint_root, "checkpoint_root")
    native = root / NATIVE_NAME if root.name == RUN_NAME else root
    if native.name != NATIVE_NAME or native.parent.name != RUN_NAME:
        raise ValueError("Expected the original Dual-YAM run/native directory layout")
    native = _absolute(native, "native checkpoint directory")
    run_root = native.parent
    if source_root is not None:
        source = _absolute(source_root, "source_root")
        if not (source / "openwam").is_dir():
            raise ValueError("Selected native runtime source package is missing")
    stats = native / "normalization_stats.npy"
    if normalization_stats_path is not None and _absolute(normalization_stats_path, "normalization_stats_path") != stats:
        raise ValueError("Selected epoch requires the exact same-run normalization_stats.npy")
    weights = native / f"checkpoint_step_{epoch * MICRO_PER_EPOCH}.safetensors"
    config_path = native / "config.yaml"
    tokenizer = native / "tokenizer/google/umt5-xxl"
    assets = [weights, config_path, stats] + [tokenizer / name for name in TOKENIZER_FILES]
    before = {path: _regular(path) for path in assets}
    if any(time.time() - item.st_mtime < MIN_STABLE_SECONDS for item in before.values()):
        raise ValueError("Selected epoch assets are too recent to be considered stable")
    run_path = run_root / "run_config.json"
    run_before = _regular(run_path)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    _validate_run(run)
    if epoch == 10 and run["status"] != "complete":
        raise ValueError("Epoch 10 cannot be labelled final before native training completes")
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    _validate_config(cfg, run)
    payload = np.load(stats, allow_pickle=True).item()
    metadata = payload.get("metadata", {})
    summary = metadata.get("dataset_summary_identity", {})
    validate_full_command_stats_payload(payload, summary)
    _exact(summary, {"dataset_contract": "dual_yam_sim_v1_2", "source_domain": "eva_sim",
        "episodes_converted": 950, "frames_converted": 627702, "training_windows": 626752,
        "selected_manifest_index": None, "selected_manifest_limit": None}, "Embedded full TRAIN identity")
    _exact(metadata, {"variant": "real", "embodiment": "dual_yam",
        "contract_id": "robodojo-real-native-eef20-v1", "source_frame": "per_arm_robot_base_position_and_orientation_wxyz",
        "target_frame": "per_arm_robot_base", "endpoint": "recorded_ee_pose",
        "pose_transform": "identity_before_quaternion_to_rot6d", "gripper_convention": "zero_closed_one_open"}, "Saved EEF frame contract")
    if metadata.get("tasks") != [f"train_v1.2__ep{i:06d}" for i in range(950)]:
        raise ValueError("Saved TRAIN episode/task inventory differs")
    for name, size in TOKENIZER_FILES.items():
        if before[tokenizer / name].st_size != size:
            raise ValueError("Incomplete or different same-run tokenizer: " + name)
    tensors = _weights_header(weights)
    for path, old in before.items():
        if _identity(_regular(path)) != _identity(old):
            raise ValueError("Selected epoch assets changed during validation: " + str(path))
    if _identity(_regular(run_path)) != _identity(run_before):
        raise ValueError("Selected training run contract changed during validation")
    return {"schema": SCHEMA, "weights": weights, "config": config_path, "normalization_stats": stats,
        "tokenizer": tokenizer, "native_dir": native, "run_root": run_root,
        "epoch": epoch, "optimizer_step": epoch * OPTIMIZER_PER_EPOCH,
        "native_micro_step": epoch * MICRO_PER_EPOCH, "tensor_count": tensors,
        "weight_bytes": before[weights].st_size, "dataset_contract": "dual_yam_sim_v1_2",
        "full_command_target": FULL_COMMAND_TARGET, "training_status": run["status"],
        "training_complete": run["status"] == "complete", "is_final_checkpoint": epoch == 10,
        "checkpoint_stage": "final_epoch" if epoch == 10 else "intermediate_epoch",
        "validation_scope": "CPU metadata/structural completeness only; not numerical inference acceptance"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--source-root")
    args = parser.parse_args()
    print(json.dumps(select_v12_epoch_checkpoint(args.checkpoint_root, epoch=args.epoch,
        source_root=args.source_root), default=str, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
