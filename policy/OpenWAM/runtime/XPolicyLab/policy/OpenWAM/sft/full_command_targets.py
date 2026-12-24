"""Isolated, explicit Dual-YAM EEF command supervision for OpenWAM.

Only ``dual_yam_full_command_v1`` uses all current ``action`` EEF values as
targets. Measured proprio, recorded videos, native masks, the next-state default,
and the existing gripper-only protocol are unchanged. Command normalization is
TRAIN-only and separate from the original measured-state normalization.

Fresh views reuse existing HDF5 (including videos) through directory symlinks.
Identity evidence is file metadata, never content hashing.
"""

from __future__ import annotations

import argparse
import copy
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
FULL_COMMAND_TARGET = "dual_yam_full_command_v1"
FULL_COMMAND_TRAINING_TARGET = "current_control_command.eef"
FULL_COMMAND_STATS_FILENAME = "robodojo_real_{robot}_full_command_v1_normalization_stats.npy"
NATIVE_STATS_FILENAME = "robodojo_real_{robot}_normalization_stats.npy"
STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")
ACTION_TARGET_ALIGNMENT = {"arm": "action[t+k]", "gripper": "action[t+k]"}
ACTION_TARGET = "arm=action[t],gripper=action[t]"


def resolve_full_command_target(value: str | None = None, *, dual_yam_real: bool | None = None) -> str:
    selected = value if value is not None else os.environ.get("OPENWAM_FULL_COMMAND_TARGET", NATIVE_TARGET)
    if selected not in {NATIVE_TARGET, FULL_COMMAND_TARGET}:
        raise ValueError(f"unsupported OPENWAM_FULL_COMMAND_TARGET={selected!r}")
    enabled = os.environ.get("OPENWAM_DUAL_YAM_REAL") == "1" if dual_yam_real is None else dual_yam_real
    if selected == FULL_COMMAND_TARGET and not enabled:
        raise ValueError("dual_yam_full_command_v1 requires OPENWAM_DUAL_YAM_REAL=1")
    return selected


def _require_full_command_optin() -> None:
    if resolve_full_command_target() != FULL_COMMAND_TARGET:
        raise ValueError("full command data preparation requires explicit OPENWAM_FULL_COMMAND_TARGET=dual_yam_full_command_v1")
    if identity_mode() != "metadata":
        raise ValueError("full command protocol requires OPENWAM_IDENTITY_MODE=metadata; no hashes are computed")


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
    if version == "arx-x5-real":
        expected.update(env_cfg_type="arx_x5", source_eef_link="link6", source_reference_frame="base_link")
        source_matches = (
            domain == "real_robot" and summary.get("source_format") == "lerobot_v2.1_native_train"
            and summary.get("source_manifest_episodes") == 210
            and set(summary.get("source_metadata", {})) == {"info.json", "episodes.jsonl", "tasks.jsonl"}
        )
    if (domain not in {"eva_sim", "real_robot"}
            or not source_matches
            or any(summary.get(key) != value for key, value in expected.items())):
        raise ValueError("full command targets require verified TRAIN per-arm-base/m/wxyz/RGB metadata")
    protocol = summary.get("action_target_protocol", summary.get("gripper_target_protocol", NATIVE_TARGET))
    if protocol not in {NATIVE_TARGET, FULL_COMMAND_TARGET}:
        raise ValueError("full command view cannot reuse a different target protocol, including a gripper-only view")
    if summary.get("gripper_target_protocol", protocol) != protocol:
        raise ValueError("action and gripper target protocols disagree")
    if protocol == FULL_COMMAND_TARGET:
        if (summary.get("training_target") != FULL_COMMAND_TRAINING_TARGET
                or summary.get("action_target_alignment") != ACTION_TARGET_ALIGNMENT
                or summary.get("state_input") != "measured_state[t]"
                or summary.get("normalization_stats") != "meta/" + FULL_COMMAND_STATS_FILENAME.format(robot=summary["env_cfg_type"])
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


validate_full_command_metadata = validate_dual_yam_full_metadata


def full_command_stats_path(dataset_root: str | Path) -> Path:
    return Path(dataset_root) / "meta" / FULL_COMMAND_STATS_FILENAME.format(robot=_summary(Path(dataset_root))["env_cfg_type"])


def _summary(dataset_root: Path) -> dict:
    result = json.loads((dataset_root / "meta/conversion_summary.json").read_text(encoding="utf-8"))
    # The earliest real conversion predates source_domain; its canonical path
    # supplies that one field without modifying the original conversion.
    if "source_domain" not in result and Path(str(result.get("source_split_root", ""))).parts[-3:] == (
        "generalization_v1", "real_robot", "dual_yam",
    ):
        result["source_domain"] = "real_robot"
    validate_dual_yam_full_metadata(result)
    return result


def _validated_eef20(values, name: str, *, min_rows: int = 2) -> np.ndarray:
    result = np.asarray(values)
    if (result.ndim != 2 or result.shape[1] != 20 or result.shape[0] < min_rows
            or result.dtype.kind not in "fiu" or not np.all(np.isfinite(result))):
        raise ValueError(f"{name} must be finite numeric (T>={min_rows}, 20), got {result.shape}")
    return result.astype(np.float32, copy=False)


def read_dual_yam_full_commands(handle, start: int = 0, stop: int | None = None) -> np.ndarray:
    """Use the exact native real per-arm xyz+wxyz-to-EEF20 conversion helpers."""
    from openwam.dataloader.robodojo import _sanitize_gripper
    from openwam.dataloader.utils.poses import arms_to_eef20

    keys = ("action/left_ee_poses", "action/left_ee_joint_states",
            "action/right_ee_poses", "action/right_ee_joint_states")
    widths = (7, 1, 7, 1)
    arrays = []
    lengths = []
    for key, width in zip(keys, widths):
        if key not in handle:
            raise ValueError(f"{handle.filename}: missing full command dataset {key}")
        dataset = handle[key]
        if dataset.ndim != 2 or dataset.shape[1] != width or dataset.shape[0] < 2:
            raise ValueError(f"{handle.filename}:{key} must have shape (T>=2, {width})")
        lengths.append(dataset.shape[0])
        arrays.append(np.asarray(dataset[start:stop]))
    for key in ("state/left_ee_poses", "state/right_ee_poses", "state/left_ee_joint_states", "state/right_ee_joint_states"):
        if key not in handle or handle[key].shape[0] != lengths[0]:
            raise ValueError(f"{handle.filename}: state/command lengths differ")
    if len(set(lengths)) != 1 or type(start) is not int or start < 0 or (stop is not None and (type(stop) is not int or stop <= start)):
        raise ValueError("invalid full command lengths or window bounds")
    left_pose, left_grip, right_pose, right_grip = arrays
    left_grip = _sanitize_gripper(left_grip, source=keys[1], variant="real")
    right_grip = _sanitize_gripper(right_grip, source=keys[3], variant="real")
    return _validated_eef20(arms_to_eef20(left_pose, left_grip, right_pose, right_grip), "full commands")


def full_eef20_targets(states_window: np.ndarray, full_episode_commands: np.ndarray, *,
                       start: int = 0, num_action_steps: int = 32) -> np.ndarray:
    """All 20 targets are command[t+k]; retain native T-1 tail/mask semantics.

    States are used only to check the actual window length. Their anchor row is
    still normalized independently by the native runtime as measured proprio.
    The terminal episode command has no future video/state frame; it is not
    promoted to a valid target. Padding repeats the last *valid* command.
    """
    states = _validated_eef20(states_window, "states_window")
    commands = _validated_eef20(full_episode_commands, "full_episode_commands")
    if (type(start) is not int or start < 0 or type(num_action_steps) is not int or num_action_steps < 1
            or len(states) > num_action_steps + 1 or start + len(states) > len(commands)):
        raise ValueError("invalid action anchor, horizon, or state window length")
    valid = len(states) - 1
    targets = np.array(commands[start:start + valid], dtype=np.float32, copy=True)
    if valid < num_action_steps:
        targets = np.concatenate((targets, np.repeat(targets[-1:], num_action_steps - valid, axis=0)), axis=0)
    return targets


def _episode_inventory(root: Path, summary: Mapping) -> list[tuple[Path, int]]:
    """Require exact provenance coverage, avoiding accidental extra/eval files."""
    records = [json.loads(line) for line in (root / "meta/source_episodes.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_path = {}
    for row in records:
        relative = Path(str(row.get("output_hdf5", "")))
        length = row.get("length")
        if (relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 4
                or relative.parts[1:3] != (summary["env_cfg_type"], "data")
                or not relative.name.startswith("episode_") or relative.suffix != ".hdf5"
                or str(relative) in by_path or type(length) is not int or length < 2):
            raise ValueError("invalid or duplicate TRAIN HDF5 provenance record")
        by_path[str(relative)] = length
    discovered = sorted(root.glob(f"*/{summary['env_cfg_type']}/data/episode_*.hdf5"))
    if set(by_path) != {str(path.relative_to(root)) for path in discovered}:
        raise ValueError("TRAIN HDF5 files differ from conversion provenance")
    if len(records) != summary["episodes_converted"] or sum(by_path.values()) != summary["frames_converted"]:
        raise ValueError("TRAIN provenance counts differ from conversion summary")
    return [(path, by_path[str(path.relative_to(root))]) for path in discovered]


def validate_full_command_stats_payload(payload: Mapping, summary: Mapping) -> None:
    validate_dual_yam_full_metadata(summary)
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


def validate_full_command_stats_identity(dataset_root: str | Path, payload: Mapping) -> None:
    root = Path(dataset_root).resolve(strict=True)
    summary = _summary(root)
    validate_full_command_stats_payload(payload, summary)
    metadata = payload["metadata"]
    if metadata.get("dataset_summary_identity") != json.loads((root / "meta/conversion_summary.json").read_text(encoding="utf-8")):
        raise ValueError("full command statistics belong to different conversion metadata")
    baseline = root / "meta" / NATIVE_STATS_FILENAME.format(robot=summary["env_cfg_type"])
    if metadata.get("native_state_stats_identity") != file_metadata(baseline):
        raise ValueError("full command statistics have different native measured-state statistics metadata")
    native_payload = np.load(baseline, allow_pickle=True).item()
    for key in STAT_KEYS:
        if not np.array_equal(np.asarray(payload["eef_state"][key]), np.asarray(native_payload["eef"][key])):
            raise ValueError(f"full command statistics changed measured-state normalization: {key}")
    inventory = _episode_inventory(root, summary)
    if metadata.get("source_episode_identities") != [file_metadata(path) for path, _ in inventory]:
        raise ValueError("full command statistics have different TRAIN HDF5 metadata")


def build_full_command_stats_payload(dataset_root: str | Path) -> dict:
    """Compute command-only TRAIN statistics; keep original eef_state exactly."""
    _require_full_command_optin()
    import h5py
    try:
        from .native_real import enable_dual_yam_real
    except ImportError:
        from native_real import enable_dual_yam_real
    enable_dual_yam_real()
    from openwam.dataloader.robodojo import _load_validated_stats
    from openwam.dataloader.utils.normalization import ROT6D_DIMS_EEF20, pin_rot6d_identity
    from openwam.dataloader.utils.stats_computation.robocoin_stats_computation import Accumulator

    root = Path(dataset_root).resolve(strict=True)
    summary = _summary(root)
    inventory = _episode_inventory(root, summary)
    baseline = root / "meta" / NATIVE_STATS_FILENAME.format(robot=summary["env_cfg_type"])
    native_payload = np.load(baseline, allow_pickle=True).item()
    _load_validated_stats(baseline, None, variant="real", embodiment=summary["env_cfg_type"],
                          expected_tasks=[path.relative_to(root).parts[0] for path, _ in inventory])
    before = [file_metadata(path) for path, _ in inventory]
    accumulator = Accumulator(dim=20, reservoir_cap=1_000_000, seed=0)
    state_rows = action_rows = 0
    for path, expected_length in inventory:
        with h5py.File(path, "r") as handle:
            commands = read_dual_yam_full_commands(handle)
            if len(commands) != expected_length:
                raise ValueError(f"{path}: command rows differ from TRAIN provenance")
            accumulator.update_batch(commands[:-1])
            state_rows += len(commands)
            action_rows += len(commands) - 1
    after = [file_metadata(path) for path, _ in inventory]
    if before != after:
        raise ValueError("TRAIN source metadata changed during full command statistics computation")
    action_stats = {key: np.asarray(value, dtype=np.float32) for key, value in accumulator.finalize().items() if key in STAT_KEYS}
    pin_rot6d_identity(action_stats, ROT6D_DIMS_EEF20)
    metadata = copy.deepcopy(native_payload["metadata"])
    metadata.update(
        action_target_protocol=FULL_COMMAND_TARGET, gripper_target_protocol=FULL_COMMAND_TARGET,
        action_target=ACTION_TARGET, pool="current_command_only", state_normalization="unchanged_native_measured_state_pool",
        state_rows=state_rows, action_rows=action_rows, episodes=len(inventory), num_timesteps=action_rows,
        reservoir_cap=1_000_000, reservoir_rows=min(action_rows, 1_000_000),
        identity_mode="metadata", hashes_computed=False,
        dataset_summary_identity=json.loads((root / "meta/conversion_summary.json").read_text(encoding="utf-8")),
        native_state_stats_identity=file_metadata(baseline), source_episode_identities=after,
    )
    action_stats.update(copy.deepcopy(metadata))
    payload = {"eef": action_stats, "eef_state": copy.deepcopy(native_payload["eef"]),
               "metadata": metadata, "num_timesteps": action_rows}
    validate_full_command_stats_payload(payload, summary)
    validate_full_command_stats_identity(root, payload)
    return payload


def save_full_command_stats(dataset_root: str | Path, output: str | Path | None = None) -> Path:
    destination = Path(output) if output is not None else full_command_stats_path(dataset_root)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing existing full command statistics: {destination}")
    payload = build_full_command_stats_payload(dataset_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        np.save(handle, payload, allow_pickle=True)
    return destination


def prepare_full_command_dataset(source_dataset: str | Path, output_dataset: str | Path) -> Path:
    """Publish a fresh atomic view, without reconverting images or modifying source."""
    _require_full_command_optin()
    source = Path(source_dataset).resolve(strict=True)
    output = Path(output_dataset).resolve(strict=False)
    summary = _summary(source)
    if summary.get("action_target_protocol", summary.get("gripper_target_protocol", NATIVE_TARGET)) != NATIVE_TARGET:
        raise ValueError("full command views must originate from an unchanged native conversion")
    _episode_inventory(source, summary)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing existing full command view: {output}")
    children = [child for child in sorted(source.iterdir()) if child.name != "meta"]
    if any(not child.is_dir() or not (child / summary["env_cfg_type"] / "data").is_dir() for child in children):
        raise ValueError("unexpected native Dual-YAM dataset entry")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".OpenWAM.full-command-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for child in children:
            (staging / child.name).symlink_to(child, target_is_directory=True)
        (staging / "meta").mkdir()
        for child in sorted((source / "meta").iterdir()):
            if child.name == "conversion_summary.json":
                continue
            if child.name == NATIVE_STATS_FILENAME.format(robot=summary["env_cfg_type"]):
                (staging / "meta" / child.name).symlink_to(child.resolve(strict=True))
            elif child.is_dir():
                shutil.copytree(child, staging / "meta" / child.name)
            else:
                shutil.copy2(child, staging / "meta" / child.name)
        summary.update(
            training_target=FULL_COMMAND_TRAINING_TARGET, action_target_protocol=FULL_COMMAND_TARGET,
            gripper_target_protocol=FULL_COMMAND_TARGET, source_action_eef="all_current_command_eef_values_used_as_training_targets",
            origin_dataset_root=str(source), origin_dataset_summary_identity=file_metadata(source / "meta/conversion_summary.json"),
            normalization_stats="meta/" + FULL_COMMAND_STATS_FILENAME.format(robot=summary["env_cfg_type"]), action_target_alignment=ACTION_TARGET_ALIGNMENT.copy(),
            state_input="measured_state[t]", video_target="unchanged_recorded_future_frames",
            identity_mode="metadata", hashes_computed=False,
        )
        (staging / "meta/conversion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        save_full_command_stats(staging)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"full command output appeared during preparation: {output}")
        os.rename(staging, output)
    validate_full_command_stats_identity(output, np.load(full_command_stats_path(output), allow_pickle=True).item())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", required=True, type=Path)
    parser.add_argument("--output-dataset", required=True, type=Path)
    parser.add_argument("--native-source-root", required=True, type=Path)
    parser.add_argument("--full-command-target", required=True, choices=(FULL_COMMAND_TARGET,))
    args = parser.parse_args()
    os.environ["OPENWAM_FULL_COMMAND_TARGET"] = args.full_command_target
    os.environ["OPENWAM_DUAL_YAM_REAL"] = "1"
    os.environ["OPENWAM_IDENTITY_MODE"] = "metadata"
    sys.path.insert(0, str(args.native_source_root.resolve(strict=True)))
    output = prepare_full_command_dataset(args.source_dataset, args.output_dataset)
    print(json.dumps({"dataset_root": str(output), "action_target_protocol": FULL_COMMAND_TARGET,
                      "stats": str(full_command_stats_path(output)), "hashes_computed": False}))


if __name__ == "__main__":
    main()
