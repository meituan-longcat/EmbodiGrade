"""Verify the mounted OpenWAM epoch 3 bundle trained with corrected prompts."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml

from .full_command_eval_checkpoint import FULL_COMMAND_TARGET, _validate_full_command_statistics
from .v12_epoch_eval_checkpoint import _exact, _identity, _regular, _validate_config, _weights_header


PROTOCOL = "dual_yam_v12_promptfix_epoch_v1"
REFERENCE = Path(__file__).with_name("portable-promptfix-e3.json")
WEIGHTS = "checkpoint_step_58758.safetensors"
STATS = "normalization_stats.npy"
SAMPLE_SIZE = 8 * 1024**2


def _file_digest(path, size, method):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if method == "sha256":
            for block in iter(lambda: stream.read(SAMPLE_SIZE), b""):
                digest.update(block)
        elif method == "sha256-three-8MiB-windows":
            for offset in (0, (size - SAMPLE_SIZE) // 2, size - SAMPLE_SIZE):
                stream.seek(offset)
                digest.update(offset.to_bytes(8, "big"))
                digest.update(stream.read(SAMPLE_SIZE))
        else:
            raise ValueError(f"Unsupported OpenWAM verification method: {method}")
    return digest.hexdigest()


def select_portable_promptfix_e3(checkpoint_dir, *, epoch, normalization_stats_path, source_root):
    native = Path(checkpoint_dir).resolve(strict=True)
    source = Path(source_root).resolve(strict=True)
    if not (source / "openwam").is_dir():
        raise ValueError("The selected source does not contain the native OpenWAM package")
    reference = json.loads(REFERENCE.read_text())
    if type(epoch) is not int or epoch != reference["epoch"]:
        raise ValueError("The portable OpenWAM bundle requires epoch 3")
    stats = native / STATS
    if Path(normalization_stats_path).resolve(strict=True) != stats:
        raise ValueError("OpenWAM evaluation requires the exact same-run normalization file")

    receipt_path = native / "artifact-manifest.json"
    receipt_before = _regular(receipt_path)
    if receipt_before.st_size > 64 * 1024:
        raise ValueError("Unexpected size for OpenWAM migration receipt")
    receipt = json.loads(receipt_path.read_text())
    _exact(receipt, {key: reference[key] for key in ("model", "epoch", "optimizer_updates", "verification")},
           "OpenWAM migration receipt")
    original_files = reference["files"]
    release_files = {**original_files, **reference["release_files"]}
    files = release_files if receipt["files"] == release_files else original_files
    _exact(receipt["files"], files, "OpenWAM deployed artifact identities")

    before = {}
    for name, identity in files.items():
        path = native / name
        before[path] = _regular(path)
        if before[path].st_size != identity["size"] or _file_digest(
            path, identity["size"], identity["method"]
        ) != identity["digest"]:
            raise ValueError(f"Deployed OpenWAM artifact differs: {name}")

    run = json.loads((native / "run_config.json").read_text())
    _exact(run, {
        "stage": "dualyam_sim_v12_full_command_10epoch",
        "action_target_protocol": FULL_COMMAND_TARGET,
        "source_domain": "eva_sim", "dataset_contract": "dual_yam_sim_v1_2",
        "optimizer_steps_per_epoch": 2449, "native_micro_steps_per_epoch": 19586,
        "warmup_optimizer_steps": 3000, "episodes": 950, "frames": 627702,
    }, "OpenWAM historical training configuration")
    step, micro = reference["optimizer_updates"], reference["native_micro_step"]
    _exact(json.loads((native / "trainer_state.json").read_text()),
           {"global_step": micro, "opt_step": step, "epoch": epoch - 1},
           "OpenWAM paired E3 optimizer state")
    config_path = native / "config.yaml"
    _validate_config(yaml.safe_load(config_path.read_text()), run)

    # The native statistics have NumPy's object dtype. Deserialize the exact
    # approved bytes that passed the pinned digest, never a replacement file.
    stats_bytes = stats.read_bytes()
    if hashlib.sha256(stats_bytes).hexdigest() != files[STATS]["digest"]:
        raise ValueError("OpenWAM normalization changed during verification")
    payload = np.load(io.BytesIO(stats_bytes), allow_pickle=True).item()
    metadata = payload["metadata"]
    summary = metadata["dataset_summary_identity"]
    _exact(summary, {
        "source_split_root": run["prompt_revision"]["raw_root"],
        "dataset_contract": "dual_yam_sim_v1_2", "action_target_protocol": FULL_COMMAND_TARGET,
        "source_domain": "eva_sim", "source_split": "train", "episodes_converted": 950,
        "frames_converted": 627702, "training_windows": 626752,
        "position_unit": "m", "quaternion_order": "wxyz", "rgb_contract": True,
    }, "Saved OpenWAM training data with corrected prompts")
    _exact(metadata, {
        "source_frame": "per_arm_robot_base_position_and_orientation_wxyz",
        "target_frame": "per_arm_robot_base", "endpoint": "recorded_ee_pose",
        "pose_transform": "identity_before_quaternion_to_rot6d",
        "tasks": [f"train_v1.2__ep{index:06d}" for index in range(950)],
    }, "OpenWAM saved action/frame contract")
    _validate_full_command_statistics(payload, summary)

    weights = native / WEIGHTS
    tensor_count = _weights_header(weights)
    before[receipt_path] = receipt_before
    if any(_identity(_regular(path)) != _identity(original) for path, original in before.items()):
        raise ValueError("OpenWAM deployment artifacts changed during verification")
    return {
        "checkpoint_protocol": PROTOCOL, "weights": weights, "config": config_path,
        "normalization_stats": stats, "native_dir": native, "epoch": epoch,
        "optimizer_step": step, "native_micro_step": micro, "tensor_count": tensor_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--summary", action="store_true", help="print checkpoint counters only")
    args = parser.parse_args()
    try:
        selection = select_portable_promptfix_e3(
            args.bundle, epoch=3, normalization_stats_path=args.bundle / STATS,
            source_root=args.source_root,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")
    if args.summary:
        selection = {key: selection[key] for key in ("epoch", "optimizer_step", "native_micro_step", "tensor_count")}
    print(json.dumps(selection, indent=2, default=str))


if __name__ == "__main__":
    main()
