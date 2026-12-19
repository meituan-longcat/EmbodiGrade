"""Opt-in Dual-YAM command grippers without changing achieved arm targets.

The native recipe uses state[t+1] for every action dimension. This protocol
changes only EEF20 grippers 9/19 to command[t]. Proprio remains measured state[t].
Its action statistics retain native arm vectors and pool measured gripper rows
with valid current commands; the separate eef_state block preserves the native
measured-state transform for deployment and training inputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

try:
    from .identity_contract import file_metadata, identity_mode
except ImportError:
    from identity_contract import file_metadata, identity_mode

NATIVE_TARGET = "next_state"
COMMAND_TARGET = "dual_yam_command_v1"
COMMAND_TRAINING_TARGET = "next_achieved_state.eef_with_current_gripper_command"
COMMAND_STATS_FILENAME = "robodojo_real_dual_yam_command_v1_normalization_stats.npy"
NATIVE_STATS_FILENAME = "robodojo_real_dual_yam_normalization_stats.npy"
GRIPPER_DIMS = (9, 19)
STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")


def resolve_gripper_target(value: str | None = None, *, dual_yam_real: bool | None = None) -> str:
    protocol = value if value is not None else os.environ.get("OPENWAM_GRIPPER_TARGET", NATIVE_TARGET)
    if protocol not in {NATIVE_TARGET, COMMAND_TARGET}:
        raise ValueError(f"unsupported OPENWAM_GRIPPER_TARGET={protocol!r}")
    enabled = os.environ.get("OPENWAM_DUAL_YAM_REAL") == "1" if dual_yam_real is None else dual_yam_real
    if protocol == COMMAND_TARGET and not enabled:
        raise ValueError("dual_yam_command_v1 requires OPENWAM_DUAL_YAM_REAL=1")
    return protocol


def validate_dual_yam_metadata(summary: Mapping) -> None:
    domain = summary.get("source_domain")
    split_root = Path(str(summary.get("source_split_root", "")))
    if (
        domain not in {"eva_sim", "real_robot"}
        or summary.get("env_cfg_type") != "dual_yam"
        or summary.get("variant") != "real"
        or summary.get("source_split") != "train"
        or summary.get("action_type") != "ee"
        or summary.get("action_dim") != 16
        or split_root.parts[-3:] != ("generalization_v1", domain, "dual_yam")
        or summary.get("training_target") not in {"next_achieved_state.eef", COMMAND_TRAINING_TARGET}
    ):
        raise ValueError("command gripper targets require verified Dual-YAM TRAIN conversion metadata")
    recorded = summary.get("gripper_target_protocol", NATIVE_TARGET)
    if recorded not in {NATIVE_TARGET, COMMAND_TARGET}:
        raise ValueError(f"unknown Dual-YAM conversion target protocol {recorded!r}")
    expected_label = COMMAND_TRAINING_TARGET if recorded == COMMAND_TARGET else "next_achieved_state.eef"
    if summary.get("training_target") != expected_label:
        raise ValueError("Dual-YAM conversion target label and protocol disagree")


def command_stats_path(dataset_root: str | Path) -> Path:
    return Path(dataset_root) / "meta" / COMMAND_STATS_FILENAME


def _validated_commands(commands: np.ndarray) -> np.ndarray:
    values = np.asarray(commands)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] < 2:
        raise ValueError(f"Dual-YAM commands must have shape (T>=2, 2), got {values.shape}")
    if values.dtype.kind not in "fiu" or not np.all(np.isfinite(values)):
        raise ValueError("Dual-YAM commands must contain finite numeric values")
    if np.any((values < -0.05) | (values > 1.05)):
        raise ValueError("Dual-YAM command grippers exceed the real reader sensor tolerance")
    return np.clip(values, 0.0, 1.0).astype(np.float32)


def read_dual_yam_commands(handle, start: int = 0, stop: int | None = None) -> np.ndarray:
    values = []
    lengths = []
    for key in ("action/left_ee_joint_states", "action/right_ee_joint_states"):
        if key not in handle:
            raise ValueError(f"{handle.filename}: missing Dual-YAM command dataset {key}")
        dataset = handle[key]
        if dataset.ndim != 2 or dataset.shape[1] != 1:
            raise ValueError(f"{handle.filename}:{key} must have shape (T, 1)")
        lengths.append(dataset.shape[0])
        values.append(np.asarray(dataset[start:stop]))
    if lengths[0] != lengths[1] or lengths[0] != handle["state/left_ee_joint_states"].shape[0]:
        raise ValueError(f"{handle.filename}: state/command lengths differ")
    return _validated_commands(np.concatenate(values, axis=1))


def mixed_eef20_targets(
    states_window: np.ndarray,
    full_episode_commands: np.ndarray,
    *,
    start: int = 0,
    num_action_steps: int = 32,
) -> np.ndarray:
    """Build a native stride-1 chunk and repeat its last valid target at the tail.

    states_window contains the anchor state and subsequent achieved states.
    window_stride controls the caller's anchor; video_stride has no effect on
    actions. The terminal command is unused because it has no next state.
    """
    states = np.asarray(states_window)
    commands = _validated_commands(full_episode_commands)
    if states.ndim != 2 or states.shape[1] != 20 or states.shape[0] < 2:
        raise ValueError(f"states_window must have shape (F>=2, 20), got {states.shape}")
    if not np.all(np.isfinite(states)):
        raise ValueError("states_window must contain finite values")
    if start < 0 or num_action_steps < 1 or states.shape[0] > num_action_steps + 1:
        raise ValueError("invalid action anchor, horizon, or state window length")
    if start + states.shape[0] > commands.shape[0]:
        raise ValueError("state window extends beyond the command episode")
    valid_steps = states.shape[0] - 1
    targets = np.array(states[1:], dtype=np.float32, copy=True)
    targets[:, GRIPPER_DIMS] = commands[start : start + valid_steps]
    if valid_steps < num_action_steps:
        targets = np.concatenate(
            [targets, np.repeat(targets[-1:], num_action_steps - valid_steps, axis=0)], axis=0,
        )
    return targets


def _summary(dataset_root: Path) -> tuple[dict, str | None]:
    raw = (dataset_root / "meta/conversion_summary.json").read_bytes()
    summary = json.loads(raw)
    # Early real-v1 conversions predate the explicit domain field. Their
    # canonical split path supplies it without changing the original file.
    if "source_domain" not in summary and Path(str(summary.get("source_split_root", ""))).parts[-3:] == (
        "generalization_v1", "real_robot", "dual_yam",
    ):
        summary["source_domain"] = "real_robot"
    validate_dual_yam_metadata(summary)
    return summary, hashlib.sha256(raw).hexdigest() if identity_mode() == "sha256" else None


def validate_command_stats_identity(dataset_root: str | Path, payload: Mapping) -> None:
    """Check the stored protocol identity without inventing hash evidence."""
    root = Path(dataset_root).resolve(strict=True)
    metadata = payload["metadata"]
    mode = metadata.get("identity_mode", "sha256")
    summary_path = root / "meta/conversion_summary.json"
    baseline_path = root / "meta" / NATIVE_STATS_FILENAME
    if mode == "metadata":
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if metadata.get("dataset_summary_identity") != summary:
            raise ValueError("command statistics belong to different conversion metadata")
        if metadata.get("native_state_stats_identity") != file_metadata(baseline_path):
            raise ValueError("command statistics have different native measured-state statistics metadata")
    elif mode == "sha256":
        if identity_mode() == "metadata":
            raise ValueError("metadata-only run cannot validate a legacy hashed command view")
        if metadata.get("dataset_summary_sha256") != hashlib.sha256(summary_path.read_bytes()).hexdigest():
            raise ValueError("command statistics belong to different conversion metadata")
        if metadata.get("native_state_stats_sha256") != hashlib.sha256(baseline_path.read_bytes()).hexdigest():
            raise ValueError("command statistics have different native measured-state statistics identity")
    else:
        raise ValueError(f"unknown command statistics identity mode: {mode!r}")


def validate_command_stats_payload(payload: Mapping, summary: Mapping) -> None:
    validate_dual_yam_metadata(summary)
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping) or metadata.get("gripper_target_protocol") != COMMAND_TARGET:
        raise ValueError("command normalization stats lack the dual_yam_command_v1 identity")
    if metadata.get("action_target") != "arm=state[t+1],gripper=action[t]":
        raise ValueError("command normalization stats use a different target alignment")
    for name in ("eef", "eef_state"):
        block = payload.get(name)
        if not isinstance(block, Mapping):
            raise ValueError(f"command normalization stats require {name}")
        for key in STAT_KEYS:
            vector = np.asarray(block.get(key))
            if vector.shape != (20,) or vector.dtype.kind not in "fiu" or not np.all(np.isfinite(vector)):
                raise ValueError(f"{name}.{key} must be a finite raw EEF20 statistics vector")
        if np.any(np.asarray(block["std"]) <= 0):
            raise ValueError(f"{name}.std must be positive")
        if np.any(np.asarray(block["max"]) < np.asarray(block["min"])):
            raise ValueError(f"{name} min/max are inverted")
    arm_dims = [index for index in range(20) if index not in GRIPPER_DIMS]
    for key in STAT_KEYS:
        if not np.array_equal(np.asarray(payload["eef"][key])[arm_dims], np.asarray(payload["eef_state"][key])[arm_dims]):
            raise ValueError(f"command stats changed native arm statistics: {key}")
    if metadata.get("state_rows") != int(summary["frames_converted"]) or metadata.get("action_rows") != int(summary["training_windows"]):
        raise ValueError("command stats row counts differ from conversion metadata")


def build_command_stats_payload(dataset_root: str | Path) -> dict:
    """Read only command/state scalar arrays; retain all native arm statistics."""
    import h5py

    from openwam.dataloader.utils.stats_computation.robocoin_stats_computation import Accumulator

    root = Path(dataset_root).resolve(strict=True)
    summary, summary_digest = _summary(root)
    native_path = root / "meta" / NATIVE_STATS_FILENAME
    native_payload = np.load(native_path, allow_pickle=True).item()
    if not isinstance(native_payload, Mapping) or not isinstance(native_payload.get("eef"), Mapping):
        raise ValueError(f"invalid native EEF20 statistics: {native_path}")
    try:
        from .native_real import enable_dual_yam_real
    except ImportError:
        from native_real import enable_dual_yam_real

    enable_dual_yam_real()
    from openwam.dataloader.robodojo import _load_validated_stats

    native_stats = _load_validated_stats(native_path, None, variant="real", embodiment="dual_yam")
    accumulator = Accumulator(dim=2, reservoir_cap=1_000_000, seed=0)
    state_rows = action_rows = episodes = 0
    for path in sorted(root.glob("*/dual_yam/data/episode_*.hdf5")):
        with h5py.File(path, "r") as handle:
            commands = read_dual_yam_commands(handle)
            measured = _validated_commands(np.concatenate([
                np.asarray(handle["state/left_ee_joint_states"]),
                np.asarray(handle["state/right_ee_joint_states"]),
            ], axis=1))
            accumulator.update_batch(measured)
            accumulator.update_batch(commands[:-1])
            state_rows += len(measured)
            action_rows += len(commands) - 1
            episodes += 1
    if (episodes, state_rows, action_rows) != (
        int(summary["episodes_converted"]), int(summary["frames_converted"]), int(summary["training_windows"]),
    ):
        raise ValueError("command statistics corpus does not match the conversion summary")
    grip_stats = accumulator.finalize()
    action_stats = copy.deepcopy(native_payload["eef"])
    for key in STAT_KEYS:
        action_stats[key] = np.array(native_stats[key], copy=True)
        action_stats[key][list(GRIPPER_DIMS)] = np.asarray(grip_stats[key], dtype=np.float32)
    metadata = copy.deepcopy(native_payload["metadata"])
    metadata.update(
        gripper_target_protocol=COMMAND_TARGET,
        action_target="arm=state[t+1],gripper=action[t]",
        state_normalization="unchanged_native_measured_state_pool",
        action_gripper_normalization_pool="measured_state_rows_and_current_gripper_commands",
        state_rows=state_rows,
        action_rows=action_rows,
        num_timesteps=state_rows + action_rows,
    )
    if identity_mode() == "metadata":
        metadata.update(
            identity_mode="metadata",
            dataset_summary_identity=copy.deepcopy(summary),
            native_state_stats_identity=file_metadata(native_path),
        )
        metadata.pop("dataset_summary_sha256", None)
        metadata.pop("native_state_stats_sha256", None)
    else:
        metadata.update(
            dataset_summary_sha256=summary_digest,
            native_state_stats_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
        )
    action_stats.update(metadata)
    payload = {
        "eef": action_stats,
        "eef_state": copy.deepcopy(native_payload["eef"]),
        "metadata": metadata,
        "num_timesteps": state_rows + action_rows,
    }
    validate_command_stats_payload(payload, summary)
    return payload


def save_command_stats(dataset_root: str | Path, output: str | Path | None = None) -> Path:
    destination = Path(output) if output is not None else command_stats_path(dataset_root)
    if destination.exists():
        raise FileExistsError(f"refusing existing command statistics: {destination}")
    payload = build_command_stats_payload(dataset_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: this helper never rewrites a native or previous run file.
    with destination.open("xb") as handle:
        np.save(handle, payload, allow_pickle=True)
    return destination


def refresh_command_stats_identity(dataset_root: str | Path) -> Path:
    """Upgrade only an owned fresh view's missing small-file identity marker.

    This is a metadata-only migration for a view prepared during this change.
    It refuses native datasets and verifies every measured-state vector before
    publishing; no numeric statistic or source file is changed.
    """
    try:
        from .native_real import enable_dual_yam_real
    except ImportError:
        from native_real import enable_dual_yam_real

    root = Path(dataset_root).resolve(strict=True)
    summary, summary_digest = _summary(root)
    if summary.get("gripper_target_protocol") != COMMAND_TARGET or not summary.get("origin_dataset_root"):
        raise ValueError("identity refresh requires an explicitly owned command dataset view")
    destination = command_stats_path(root)
    payload = np.load(destination, allow_pickle=True).item()
    validate_command_stats_payload(payload, summary)
    if payload["metadata"].get("dataset_summary_sha256") != summary_digest:
        raise ValueError("cannot refresh statistics from different conversion metadata")
    enable_dual_yam_real()
    from openwam.dataloader.robodojo import _load_validated_stats

    baseline = root / "meta" / NATIVE_STATS_FILENAME
    state_stats = _load_validated_stats(baseline, None, variant="real", embodiment="dual_yam")
    _load_validated_stats(destination, None, variant="real", embodiment="dual_yam")
    for key in STAT_KEYS:
        if not np.array_equal(payload["eef_state"][key], state_stats[key]):
            raise ValueError(f"cannot refresh changed measured-state statistics: {key}")
    if payload["metadata"].get("identity_mode") == "metadata":
        validate_command_stats_identity(root, payload)
        return destination
    identity = hashlib.sha256(baseline.read_bytes()).hexdigest()
    existing = payload["metadata"].get("native_state_stats_sha256")
    if existing is not None:
        if existing != identity:
            raise ValueError("cannot replace a conflicting native statistics identity")
        return destination
    payload["metadata"]["native_state_stats_sha256"] = identity
    payload["eef"]["native_state_stats_sha256"] = identity
    with tempfile.NamedTemporaryFile(mode="wb", prefix="command_stats_identity.tmp.", dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        np.save(handle, payload, allow_pickle=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    return destination


def prepare_command_dataset(source_dataset: str | Path, output_dataset: str | Path) -> Path:
    """Create a fresh view; native HDF5 and native statistics remain unchanged."""
    source = Path(source_dataset).resolve(strict=True)
    output = Path(output_dataset).resolve(strict=False)
    summary, origin_digest = _summary(source)
    if summary.get("gripper_target_protocol", NATIVE_TARGET) != NATIVE_TARGET:
        raise ValueError("command dataset views must originate from an unchanged native conversion")
    if output.exists():
        raise FileExistsError(f"refusing existing command dataset view: {output}")
    if output.name != "OpenWAM" or "xpolicy" not in output.parts:
        raise ValueError("command dataset view must be datasets/xpolicy/<dataset_name>/OpenWAM")
    output.mkdir(parents=True)
    for child in sorted(source.iterdir()):
        if child.name == "meta":
            continue
        if not child.is_dir() or not (child / "dual_yam/data").is_dir():
            raise ValueError(f"unexpected native Dual-YAM dataset entry: {child}")
        (output / child.name).symlink_to(child, target_is_directory=True)
    shutil.copytree(source / "meta", output / "meta")
    summary.update(
        training_target=COMMAND_TRAINING_TARGET,
        gripper_target_protocol=COMMAND_TARGET,
        source_action_eef="gripper_commands_used_at_current_frame_arm_poses_retained_for_provenance",
        origin_dataset_root=str(source),
        normalization_stats=f"meta/{COMMAND_STATS_FILENAME}",
        action_target_alignment={"arm": "state[t+k+1]", "gripper": "action[t+k]"},
        state_input="measured_state[t]",
        episodes_discovered=int(summary["source_manifest_episodes"]),
        episodes_accepted=int(summary["episodes_converted"]),
        episodes_rejected=int(summary["source_manifest_episodes"]) - int(summary["episodes_converted"]),
        rejection_reasons=[],
    )
    if identity_mode() == "metadata":
        summary.update(
            identity_mode="metadata",
            origin_dataset_summary_identity=file_metadata(source / "meta/conversion_summary.json"),
        )
        summary.pop("origin_dataset_summary_sha256", None)
    else:
        summary["origin_dataset_summary_sha256"] = origin_digest
    (output / "meta/conversion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_command_stats(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", required=True, type=Path)
    parser.add_argument("--output-dataset", required=True, type=Path)
    parser.add_argument("--native-source-root", required=True, type=Path)
    parser.add_argument("--identity-mode", choices=("sha256", "metadata"), default=None)
    args = parser.parse_args()
    if args.identity_mode is not None:
        os.environ["OPENWAM_IDENTITY_MODE"] = args.identity_mode
    sys.path.insert(0, str(args.native_source_root.resolve(strict=True)))
    output = prepare_command_dataset(args.source_dataset, args.output_dataset)
    print(json.dumps({"dataset_root": str(output), "gripper_target_protocol": COMMAND_TARGET, "stats": str(command_stats_path(output))}))


if __name__ == "__main__":
    main()
