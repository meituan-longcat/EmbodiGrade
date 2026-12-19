"""Validate the paired VPP2 action and video checkpoint used by EmbodiGrade."""

from __future__ import annotations

import hashlib
import json
import pickletools
from pathlib import Path
import zipfile


STEPS_PER_EPOCH = 2180
STATS_SHA256 = "562849ef241f321ae5187e390d81cd0f892cfe8d76b96b188f992bbc63bb5188"
MAX_METADATA_BYTES = 8 * 1024 * 1024
PICKLE_MEMO_OPS = {"BINPUT", "LONG_BINPUT", "MEMOIZE"}
PICKLE_INTEGER_OPS = {"BININT", "BININT1", "BININT2", "INT", "LONG1", "LONG4"}


def _metadata(path):
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size < MAX_METADATA_BYTES:
        raise ValueError(f"Expected bounded, regular metadata: {path}")
    return path.read_bytes()


def _tensor_header(path, expected_format, expected_bytes):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"VPP2 weight file is missing: {path}")
    stat = path.stat()
    if stat.st_size != expected_bytes:
        raise ValueError(f"VPP2 native bundle size differs: {path}")

    with zipfile.ZipFile(path) as container:
        members = [item for item in container.infolist() if item.filename.endswith("/data.pkl")]
        if len(members) != 1 or members[0].file_size >= MAX_METADATA_BYTES:
            raise ValueError(f"Expected one bounded tensor metadata header: {path}")
        header = container.read(members[0])
    operations = list(pickletools.genops(header))
    if not any(value == expected_format for _, value, _ in operations):
        raise ValueError(f"Unexpected VPP2 native export format: {path}")

    steps = set()
    for index, (_, value, _) in enumerate(operations):
        if value != "step":
            continue
        for operation, operand, _ in operations[index + 1:index + 5]:
            if operation.name in PICKLE_MEMO_OPS:
                continue
            if operation.name in PICKLE_INTEGER_OPS:
                steps.add(int(operand))
            break
    return {
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "pickle_header_bytes": len(header),
        "pickle_header_sha256": hashlib.sha256(header).hexdigest(),
        "steps": sorted(steps),
        "tensor_payload_read": False,
        "format": expected_format,
    }


def validate_checkpoint(job):
    """Read only headers and sidecars from the registry-bound E1–E3 bundle."""
    epoch = job["epoch"]
    step = job["optimizer_step"]
    if (job["policy"] != "VPP2" or type(epoch) is not int or epoch not in (1, 2, 3)
            or type(step) is not int or step != epoch * STEPS_PER_EPOCH):
        raise ValueError("VPP2 native step/epoch mismatch")
    action_path = Path(job["checkpoint"])
    if (not action_path.is_absolute() or action_path.name != "action.pt"
            or action_path != Path(job["canonical_checkpoint"])):
        raise ValueError("VPP2 requires the canonical action checkpoint for the selected epoch")
    run = Path(job["training_output"])
    if not run.is_absolute():
        raise ValueError("An absolute VPP2 training output is required")
    bundle = action_path.parent
    video_path = bundle / "video.pt"
    stats_path = bundle / "dataset_stats.json"
    action = _tensor_header(action_path, "vpp2_wan21_action_v1", 4057929427)
    video = _tensor_header(video_path, "wan21_video_v1", 32790175769)
    if action["steps"] != [step] or video["steps"] != [step]:
        raise ValueError("VPP2 action/video epochs are not paired")
    if hashlib.sha256(_metadata(stats_path)).hexdigest() != STATS_SHA256:
        raise ValueError("VPP2 original training normalization differs")

    receipt_path = None
    if epoch < 3:
        receipt_path = bundle / "export_acceptance.json"
        receipt = json.loads(_metadata(receipt_path))
        source_state = run / "checkpoints" / "state" / f"step_{step:06d}"
        if (receipt.get("status") != "已通过" or receipt.get("epoch") != epoch
                or receipt.get("step") != step or receipt.get("tensor_values_modified") is not False
                or receipt.get("gpu_used") is not False
                or receipt.get("source", {}).get("source_state") != str(source_state)):
            raise ValueError("VPP2 CPU export receipt does not match the selected training checkpoint")

    runtime = job.get("vpp2_runtime", {})
    native_source = Path(runtime.get("native_source") or run.parents[1] / "upstream" / "src")
    wan_model = Path(runtime.get("wan_model_dir") or run.parents[4] / "vpp2_v18_serve_r01" / "wan_480p")
    if not native_source.is_absolute() or not wan_model.is_absolute():
        raise ValueError("Absolute VPP2 source and Wan model directories are required")
    return {
        "status": "已通过",
        "policy": "VPP2",
        "epoch": epoch,
        "optimizer_step": step,
        "checkpoint": str(action_path),
        "run_root": str(run),
        "native_source": str(native_source),
        "wan_model_dir": str(wan_model),
        "normalization": str(stats_path),
        "video_checkpoint": str(video_path),
        "native_action_horizon": 32,
        "adapter_return_horizon": 24,
        "data_revision": "promptfix_20261101",
        "original_training_warmup": 500,
        "metadata": {"action": action, "video": video},
        "native_export_receipt": str(receipt_path) if receipt_path else None,
    }
