#!/usr/bin/env python3
"""Convert selected Dual-YAM LeRobot demonstrations into native XR1 data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MODEL_ROOT.parents[1]
XPL_ROOT = MODEL_ROOT / "runtime/XPolicyLab"
XR1_ROOT = XPL_ROOT / "policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1"
sys.path[:0] = [str(REPO_ROOT), str(XPL_ROOT), str(XR1_ROOT)]

from XPolicyLab.policy.Xiaomi_Robotics_1.dual_yam_pose import load_dual_yam_reframe
from policy.common.prepare_data import CAMERAS, SCHEMA, dataset_robot, index_rows, payload, read_json, read_jsonl, trajectory_digest, write_json
from train_stats import statistics_from_trajectories

CAM_MAP = {"ego": CAMERAS[0], "wrist_left": CAMERAS[1], "wrist_right": CAMERAS[2]}


@dataclass(frozen=True)
class TrajectorySource:
    source_root: Path
    episode_index: int
    length: int
    prompt: str
    source_id: str


def _episode_paths(row: TrajectorySource) -> tuple[Path, dict[str, Path]]:
    info = read_json(row.source_root / "meta/info.json")
    parquet = payload(row.source_root, info, row.episode_index)
    return parquet, {
        name: payload(row.source_root, info, row.episode_index, camera=key)
        for name, key in CAM_MAP.items()
    }


def _split_eef(value: np.ndarray, field: str) -> dict[str, np.ndarray]:
    if value.ndim != 2 or value.shape[1] != 16 or not np.isfinite(value).all():
        raise ValueError(f"{field}: expected finite [T,16], got {value.shape}")
    parts = {
        "left_pose": value[:, 0:7],
        "left_gripper": value[:, 7:8],
        "right_pose": value[:, 8:15],
        "right_gripper": value[:, 15:16],
    }
    for side in ("left", "right"):
        quat = parts[f"{side}_pose"][:, 3:7]
        norms = np.linalg.norm(quat, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError(f"{field}.{side}: non-unit wxyz quaternion")
        grip = parts[f"{side}_gripper"]
        if (grip < -1e-4).any() or (grip > 1.0001).any():
            raise ValueError(f"{field}.{side}: gripper outside native [0,1] travel")
    return parts


def _source_arrays(row: TrajectorySource) -> tuple[dict[str, np.ndarray], dict[str, Path]]:
    import pyarrow.parquet as pq

    parquet, videos = _episode_paths(row)
    columns = (
        "episode_index", "observations.state.qpos", "observations.state.eef", "action.eef"
    )
    table = pq.read_table(parquet, columns=list(columns))
    if table.num_rows != row.length:
        raise ValueError(f"{parquet}: {table.num_rows} rows != manifest length {row.length}")
    if set(map(int, table["episode_index"].to_pylist())) != {row.episode_index}:
        raise ValueError(f"{parquet}: episode_index does not match manifest")
    qpos = np.asarray(table["observations.state.qpos"].to_pylist(), dtype=np.float64)
    if qpos.shape != (row.length, 14) or not np.isfinite(qpos).all():
        raise ValueError(f"{parquet}: expected finite qpos [T,14]")
    state = _split_eef(np.asarray(table["observations.state.eef"].to_pylist(), dtype=np.float64), "state.eef")
    action = _split_eef(np.asarray(table["action.eef"].to_pylist(), dtype=np.float64), "action.eef")
    if not np.allclose(qpos[:, 6], state["left_gripper"][:, 0], atol=1e-4) or not np.allclose(
        qpos[:, 13], state["right_gripper"][:, 0], atol=1e-4
    ):
        raise ValueError(f"{parquet}: qpos and EEF gripper state disagree")
    arrays = {
        "left_pose": state["left_pose"], "right_pose": state["right_pose"],
        "left_pose_action": action["left_pose"], "right_pose_action": action["right_pose"],
        "left_grip_state": state["left_gripper"], "right_grip_state": state["right_gripper"],
        "left_grip_action": action["left_gripper"], "right_grip_action": action["right_gripper"],
        "left_arm_state": qpos[:, :6], "right_arm_state": qpos[:, 7:13],
    }
    return arrays, videos


def build_trajectory(row: TrajectorySource, reframe: dict[str, np.ndarray]) -> dict:
    # Reuse the native MiBot pose/prompt logic, but use recorded dual_yam
    # action.eef rather than the different RoboDojo-simulation next-state shift.
    from scripts import process_data as native

    arrays, videos = _source_arrays(row)
    count = row.length
    zero1 = [[0.0] for _ in range(count)]
    zero3 = [[0.0, 0.0, 0.0] for _ in range(count)]
    state: dict[str, list] = {}
    action: dict[str, list] = {}
    for side in ("left", "right"):
        state[f"{side}_ee_pos"], state[f"{side}_ee_rotm"] = native.build_ee_arrays(
            arrays[f"{side}_pose"], reframe[side]
        )
        action[f"{side}_ee_pos"], action[f"{side}_ee_rotm"] = native.build_ee_arrays(
            arrays[f"{side}_pose_action"], reframe[side]
        )
        state[f"{side}_arm_joint"] = arrays[f"{side}_arm_state"].tolist()
        state[f"{side}_gripper_pos"] = arrays[f"{side}_grip_state"].tolist()
        action[f"{side}_gripper_pos"] = arrays[f"{side}_grip_action"].tolist()
    state["waist_pos"] = zero1
    action["waist_pos"] = zero1
    action["base_vel"] = zero3
    observations = {
        name: [{"path": str(path.resolve(strict=True)), "start": 0, "crop_bbox": None}]
        for name, path in videos.items()
    }
    return {
        "num_frames": count,
        "trajectory_type": "success",
        "time": f"dual_yam:train:episode_{row.episode_index}",
        "source": {"split": "train", "source_id": row.source_id, "episode_index": row.episode_index},
        "instruction": {"general": native.build_general_prompt(native.normalize_instruction(row.prompt))},
        "observations": observations,
        "proprios": state,
        "actions": action,
    }


def select_rows(source: Path, manifest: dict) -> list[TrajectorySource]:
    info = read_json(source / "meta/info.json")
    if (info.get("codebase_version") != "v2.1" or info.get("robot_type") != dataset_robot(manifest["dataset_version"])
            or info.get("fps") != 30 or set(info.get("splits", {})) != {"train"}):
        raise ValueError("Expected a separate 30 FPS training export matching the selection")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Expected a EmbodiGrade Few-Shot selection manifest")
    source_rows = index_rows(read_jsonl(source / "meta/episodes.jsonl"), "training data")
    selected = index_rows(manifest["episodes"], "selection manifest")
    if not selected or len(selected) != manifest["selected_episodes"]:
        raise ValueError("Selection episode count differs from the manifest")
    result = []
    for index, item in sorted(selected.items()):
        row = source_rows[index]
        if row["length"] != item["length"] or row["tasks"] != [item["prompt"]]:
            raise ValueError(f"Selection metadata differs for episode {index}")
        if trajectory_digest(payload(source, info, index), row["length"], info["robot_type"]) != item["trajectory_sha256"]:
            raise ValueError(f"Selection trajectory differs for episode {index}")
        result.append(TrajectorySource(source, index, row["length"], item["prompt"], item["source_id"]))
    if sum(row.length for row in result) != manifest["selected_frames"]:
        raise ValueError("Selection frame count differs from the manifest")
    return result


def convert(source: Path, output: Path, manifest_path: Path) -> dict:
    from scripts import process_data as native

    source = source.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError("Output cannot be written into TRAIN")
    manifest_bytes = manifest_path.read_bytes()
    selection = json.loads(manifest_bytes)
    rows = select_rows(source, selection)
    real = dataset_robot(selection["dataset_version"]) == "arx_x5"
    identity = load_dual_yam_reframe("identity")
    frames = sum(row.length for row in rows)
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(manifest_bytes)

    def converted_trajectories():
        for index, row in enumerate(rows):
            dst = output / "data" / f"chunk-{index // 1000:04d}" / f"episode_{index:07d}.json"
            trajectory = build_trajectory(row, identity)
            if real:
                trajectory["time"] = f"arx_x5:train:episode_{row.episode_index}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(trajectory, ensure_ascii=False, separators=(",", ":")).encode()
            dst.write_bytes(data)
            digest.update(data)
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(f"[Xiaomi TRAIN] converted {index + 1}/{len(rows)} episodes", flush=True)
            yield trajectory

    mean, std, q01, q99, report = statistics_from_trajectories(converted_trajectories())
    config = output / "config/data" / ("arx_x5_train.yaml" if real else "dual_yam_sim_train.yaml")
    yaml_text = f"""# @package _global_
data:
  type: BaseDataModule
  params:
    type: json
    max_steps: ${{trainer.max_steps}}
    train_datasets:
      batch_size: 8
      action_length: 30
      color_jitter: true
      paths:
      - {json.dumps(str(output / 'data'))}
      mean:
{native.format_matrix(mean, '      ')}
      std:
{native.format_matrix(std, '      ')}
      q01:
{native.format_matrix(q01, '      ')}
      q99:
{native.format_matrix(q99, '      ')}
"""
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml_text, encoding="utf-8")
    digest.update(yaml_text.encode())
    source_metadata = {}
    for name in ("info.json", "episodes.jsonl", "tasks.jsonl"):
        stat = (source / "meta" / name).stat()
        source_metadata[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    write_json(output / "train_provenance.json", {
        "dataset_contract": "arx-x5-real" if real else "dual_yam_sim_v1_2",
        "domain": "real_robot" if real else "eva_sim",
        "split": "train",
        "source_root": str(source),
        "source_format": "lerobot_v2.1_native_train",
        "source_metadata": source_metadata,
        "selected_episodes": len(rows),
        "selected_frames": frames,
        "complete_train_split": len(rows) == read_json(source / "meta/info.json")["total_episodes"],
        "conversion_complete": True,
        "eef_reframe": "identity",
        **({"eef_semantics": {
            "robot_type": "arx_x5", "position_unit": "metre", "quaternion_order": "wxyz",
            "reference_frame": "each_arm_base_link", "endpoint": "link6_gripper_end",
            "tcp": False, "transform": "identity", "source_eef_consumed": True,
        }} if real else {}),
        "eef_matrices": {side: value.tolist() for side, value in identity.items()},
        "stats": report,
    })
    result = {
        "schema": "embodigrade-native-training-data/1",
        "model": "Xiaomi_Robotics_1",
        "dataset_path": ".",
        "dataset_id": "sha256:" + digest.hexdigest(),
        "selection_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "episodes": len(rows),
        "frames": frames,
    }
    write_json(output / "native_dataset.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.train_root, args.output, args.manifest), indent=2))


if __name__ == "__main__":
    main()
