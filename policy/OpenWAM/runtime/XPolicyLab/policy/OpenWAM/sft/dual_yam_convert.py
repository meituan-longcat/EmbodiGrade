#!/usr/bin/env python3
"""Convert selected ARX X5 or Dual-YAM demonstrations to native OpenWAM HDF5.

The source is a collection of LeRobot v2.1 subset leaves.  OpenWAM's native
label is the next achieved EEF state; source ``action.eef`` is retained in the
HDF5 for provenance but is not used by its RoboDojo reader.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
# Prefer this checkout's XPolicyLab.py package shim over an older workspace
# sibling that may not contain the dual_yam split validator.
sys.path = [entry for entry in sys.path if entry != str(REPO_ROOT)]
sys.path.insert(0, str(REPO_ROOT))

from XPolicyLab.utils.dual_yam_split import (  # noqa: E402
    LEGACY_SPLIT_CONTRACT,
    V12_TRAIN_CONTRACT,
    SplitEpisode,
    read_split_episodes,
    read_v12_train_episodes,
    validate_split_disjoint,
)
from XPolicyLab.utils.process_data import (  # noqa: E402
    get_robot_action_dim_info,
    images_encoding,
    unpack_robot_state,
)

from native_real import enable_dual_yam_real  # noqa: E402

CAMERAS = {
    "cam_head": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}
_VLE_UINT8 = h5py.vlen_dtype(np.dtype("uint8"))


def _episode_values(row: SplitEpisode) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    source = row.source_root
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    chunk = row.episode_index // int(info["chunks_size"])
    path = source / str(info["data_path"]).format(
        episode_chunk=chunk, episode_index=row.episode_index
    )
    table = pq.read_table(path)
    required = {
        "observations.state.qpos",
        "observations.state.eef",
        "action.eef",
        "task_index",
    }
    if missing := sorted(required - set(table.column_names)):
        raise ValueError(f"{path}: missing columns {missing}")
    if table.num_rows != row.length or table.num_rows < 2:
        raise ValueError(f"{path}: {table.num_rows} rows, manifest requires {row.length}")
    task_indices = set(table["task_index"].to_pylist())
    if len(task_indices) != 1:
        raise ValueError(f"{path}: episode has multiple task_index values")
    source_tasks = {
        int(item["task_index"]): str(item["task"])
        for line in (source / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line
        for item in [json.loads(line)]
    }
    if source_tasks.get(int(next(iter(task_indices)))) != row.prompt:
        raise ValueError(f"{path}: task_index text differs from TRAIN manifest prompt")

    qpos = np.asarray(table["observations.state.qpos"].to_pylist(), dtype=np.float32)
    state = np.asarray(table["observations.state.eef"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action.eef"].to_pylist(), dtype=np.float32)
    if qpos.shape != (row.length, 14) or state.shape != (row.length, 16) or action.shape != (row.length, 16):
        raise ValueError(f"{path}: unexpected qpos/state/action shapes {qpos.shape}/{state.shape}/{action.shape}")
    if not all(np.isfinite(values).all() for values in (qpos, state, action)):
        raise ValueError(f"{path}: non-finite robot values")
    for name, values in (("state", state), ("action", action)):
        for start in (3, 11):
            norms = np.linalg.norm(values[:, start : start + 4].astype(np.float64), axis=1)
            if not np.all(np.isclose(norms, 1.0, rtol=0.0, atol=1e-6)):
                raise ValueError(f"{path}: {name} has non-unit wxyz quaternions")
        gripper = values[:, [7, 15]]
        if np.any(gripper < -0.05) or np.any(gripper > 1.05):
            raise ValueError(f"{path}: {name} grippers exceed native real sensor tolerance")
    return qpos, state, action, info


def _write_video(dataset: h5py.Dataset, path: Path, expected_frames: int) -> None:
    count = 0
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if count >= expected_frames:
                raise ValueError(f"{path}: video has more than {expected_frames} frames")
            rgb = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
            encoded = images_encoding([rgb])[0][0]
            dataset[count] = np.frombuffer(encoded, dtype=np.uint8)
            count += 1
    if count != expected_frames:
        raise ValueError(f"{path}: video has {count} frames, expected {expected_frames}")


def _convert_episode(row: SplitEpisode, root: Path, robot_info: dict) -> dict:
    qpos, state_values, action_values, info = _episode_values(row)
    leaf = Path(row.dataset_path).name
    task_name = f"{leaf}__ep{row.episode_index:06d}"
    relative = Path(task_name) / info["robot_type"] / "data" / "episode_000000.hdf5"
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=False)
    joint_state = unpack_robot_state(qpos, "joint", robot_info, source_type="dataset")

    with h5py.File(target, "x") as handle:
        for group_name, values in (("state", state_values), ("action", action_values)):
            group = handle.create_group(group_name)
            group.create_dataset("left_ee_poses", data=values[:, 0:7])
            group.create_dataset("left_ee_joint_states", data=values[:, 7:8])
            group.create_dataset("right_ee_poses", data=values[:, 8:15])
            group.create_dataset("right_ee_joint_states", data=values[:, 15:16])
        state = handle["state"]
        state.create_dataset("left_arm_joint_states", data=joint_state["left_arm_joint_states"])
        state.create_dataset("right_arm_joint_states", data=joint_state["right_arm_joint_states"])
        vision = handle.create_group("vision")
        chunk = row.episode_index // int(info["chunks_size"])
        for camera, source_key in CAMERAS.items():
            source_video = row.source_root / str(info["video_path"]).format(
                episode_chunk=chunk,
                video_key=source_key,
                episode_index=row.episode_index,
            )
            colors = vision.create_group(camera).create_dataset(
                "colors", shape=(row.length,), dtype=_VLE_UINT8
            )
            _write_video(colors, source_video, row.length)
        handle.create_dataset("instruction", data=row.prompt, dtype=h5py.string_dtype("utf-8"))
        handle.create_group("additional_info").create_dataset("frequency", data=np.int64(30))

    return {
        "dataset_path": row.dataset_path,
        "source_dataset_path": row.source_dataset_path,
        "episode_index": row.episode_index,
        "prompt": row.prompt,
        "length": row.length,
        "output_hdf5": str(relative),
    }


def _validate_native(root: Path, count: int, frames: int, robot: str) -> tuple[str, int, list[dict]]:
    enable_dual_yam_real()
    from openwam.dataloader.robodojo import (  # noqa: PLC0415
        MultiTaskRoboDojoDataset,
        ensure_robodojo_stats,
        validate_robodojo_episode,
    )

    paths = sorted(root.glob(f"*/{robot}/data/episode_*.hdf5"))
    if len(paths) != count:
        raise ValueError(f"native HDF5 count {len(paths)} != selected TRAIN count {count}")
    actual_frames = sum(validate_robodojo_episode(path, variant="real")["length"] for path in paths)
    if actual_frames != frames:
        raise ValueError(f"native HDF5 frames {actual_frames} != selected TRAIN frames {frames}")
    stats = ensure_robodojo_stats(root, variant="real", embodiment=robot)
    dataset = MultiTaskRoboDojoDataset(
        root,
        split="train",
        embodiment=robot,
        variant="real",
        action_mode="eef",
        normalize_mode="min-max",
        num_frames=33,
        video_stride=4,
        window_stride=1,
        multiview=True,
        camera_layout=list(CAMERAS),
        unify_action=True,
        unify_action_map=["0-9", "34-43"],
        unify_state_map=None,
        color_jitter={"enabled": False},
    )
    windows = frames - count
    if len(dataset) != windows:
        raise ValueError(f"native windows {len(dataset)} != {windows}")
    samples = []
    for index in sorted({0, windows // 2, windows - 1}):
        sample = dataset[index]
        if tuple(sample["action"].shape) != (32, 80) or tuple(sample["proprio"].shape) != (1, 80):
            raise ValueError(f"native sample {index} has unexpected state/action dimensions")
        if not sample["action"].isfinite().all() or not sample["proprio"].isfinite().all():
            raise ValueError(f"native sample {index} has non-finite values")
        if len(sample["video"]) != 9 or any(image.mode != "RGB" for image in sample["video"]):
            raise ValueError(f"native sample {index} has invalid RGB video frames")
        samples.append({"index": index, "task_name": sample["task_name"], "episode_length": sample["episode_length"]})
    return str(stats.relative_to(root)), windows, samples


def read_selected_episodes(root, manifest, robot, domain):
    from policy.common.prepare_data import (
        SCHEMA, check_split, dataset_robot, index_rows, payload, read_json, read_jsonl, trajectory_digest,
    )

    info = read_json(root / "meta/info.json")
    rows = index_rows(read_jsonl(root / "meta/episodes.jsonl"), "TRAIN")
    check_split(info, rows, robot, "train")
    entries = []
    if manifest:
        selection = read_json(manifest)
        selected = index_rows(selection["episodes"], "selection")
        if (selection["schema"] != SCHEMA or dataset_robot(selection["dataset_version"]) != robot
                or selection["training_episodes"] != len(rows) or not selected
                or selection["selected_episodes"] != len(selected)
                or selection["selected_frames"] != sum(row["length"] for row in selected.values())):
            raise ValueError("Training selection does not match this split")
    else:
        selected = rows
    for index, row in sorted(selected.items()):
        original = rows[index]
        prompt = original["tasks"][0]
        if manifest and (original["length"] != row["length"] or row["prompt"] != prompt
                or trajectory_digest(payload(root, info, index), row["length"], robot) != row["trajectory_sha256"]):
            raise ValueError(f"Training episode {index} changed after selection")
        entries.append(SplitEpisode(root, index, prompt, original["length"], root.name, domain, root.name))
    return entries, len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Select episodes from the training split")
    parser.add_argument("--split-root", "--train-root", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=["train"])
    parser.add_argument("--output-root", "--output", required=True, type=Path)
    parser.add_argument("--native-source-root", required=True, type=Path)
    parser.add_argument("--manifest-index", type=int, help="one TRAIN manifest row for a bounded probe")
    parser.add_argument("--manifest-limit", type=int, help="first N TRAIN rows for a bounded parallel probe")
    parser.add_argument("--workers", type=int, default=1, help="CPU episode converters, 1–4 (default: 1)")
    parser.add_argument("--check-only", action="store_true", help="validate the split and exit without writing")
    parser.add_argument("--dataset-contract", choices=(LEGACY_SPLIT_CONTRACT, V12_TRAIN_CONTRACT),
                        default=LEGACY_SPLIT_CONTRACT)
    args = parser.parse_args()

    split_root = args.split_root.resolve(strict=True)
    output_root = args.output_root.resolve(strict=False)
    native_source = args.native_source_root.resolve(strict=True)
    if not (native_source / "openwam/dataloader/robodojo.py").is_file():
        raise FileNotFoundError(f"native OpenWAM source is incomplete: {native_source}")
    if str(native_source) not in sys.path:
        sys.path.insert(0, str(native_source))
    domain = "eva_sim" if args.dataset_contract == V12_TRAIN_CONTRACT else split_root.parent.name
    robot = "dual_yam"
    if args.dataset_contract == V12_TRAIN_CONTRACT:
        robot = json.loads((split_root / "meta/info.json").read_text())["robot_type"]
        if robot == "arx_x5":
            domain = "real_robot"
            args.dataset_contract = "arx-x5-real"
        elif robot != "dual_yam":
            raise ValueError(f"Unsupported robot_type {robot!r}")
    if args.dataset_contract == LEGACY_SPLIT_CONTRACT and (
            split_root.name != "dual_yam" or domain not in {"real_robot", "eva_sim"}
            or split_root.parent.parent.name != "generalization_v1"):
        raise ValueError(f"expected generalization_v1/{{real_robot,eva_sim}}/dual_yam: {split_root}")
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    if args.manifest_index is not None and args.manifest_limit is not None:
        raise ValueError("manifest-index and manifest-limit are mutually exclusive")
    if robot == "arx_x5" or args.manifest:
        train, source_count = read_selected_episodes(split_root, args.manifest, robot, domain)
    elif args.dataset_contract == V12_TRAIN_CONTRACT:
        train = read_v12_train_episodes(split_root)
        source_count = len(train)
    else:
        train = read_split_episodes(split_root, "train", check_files=True)
        validate_split_disjoint(split_root)
        source_count = len(train)
    if args.manifest_index is not None:
        if not 0 <= args.manifest_index < len(train):
            raise ValueError("manifest-index must select a TRAIN row")
        selected = [train[args.manifest_index]]
    elif args.manifest_limit is not None:
        if not 1 <= args.manifest_limit <= len(train):
            raise ValueError("manifest-limit must select 1..N TRAIN rows")
        selected = train[: args.manifest_limit]
    else:
        selected = train
    if args.check_only:
        print(json.dumps({"domain": domain, "split": "train", "source_episodes": len(train), "selected_episodes": len(selected)}))
        return 0

    if output_root.exists():
        raise FileExistsError(f"refusing existing output: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    robot_info = get_robot_action_dim_info(robot)
    if robot_info != {"arm_dim": [6, 6], "ee_dim": [1, 1]}:
        raise ValueError(f"{robot} robot dimensions changed: {robot_info}")

    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}.staging-", dir=output_root.parent) as staging:
        stage = Path(staging)
        provenance = []
        if args.workers == 1:
            converted = (_convert_episode(row, stage, robot_info) for row in selected)
            for count, item in enumerate(converted, start=1):
                provenance.append(item)
                if count == 1 or count % 25 == 0 or count == len(selected):
                    print(f"[OpenWAM convert] {count}/{len(selected)} TRAIN episodes", flush=True)
        else:
            # Spawn avoids sharing an open PyAV/HDF5/Arrow process state. map()
            # returns in manifest order even when episode workers finish out of order.
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
            ) as executor:
                converted = executor.map(_convert_episode, selected, repeat(stage), repeat(robot_info))
                for count, item in enumerate(converted, start=1):
                    provenance.append(item)
                    if count == 1 or count % 25 == 0 or count == len(selected):
                        print(f"[OpenWAM convert] {count}/{len(selected)} TRAIN episodes", flush=True)
        frames = sum(row.length for row in selected)
        stats, windows, samples = _validate_native(stage, len(selected), frames, robot)
        meta = stage / "meta"
        meta.mkdir(exist_ok=True)
        (meta / "source_episodes.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in provenance),
            encoding="utf-8",
        )
        summary = {
            "source_split_root": str(split_root),
            "source_domain": domain,
            "source_split": "train",
            "source_manifest_episodes": source_count,
            "selected_manifest_index": args.manifest_index,
            "selected_manifest_limit": args.manifest_limit,
            "conversion_workers": args.workers,
            "episodes_converted": len(selected),
            "frames_converted": frames,
            "tasks_converted": len(selected),
            "training_windows": windows,
            "env_cfg_type": robot,
            # Native `real` selects the per-arm-base xyz+wxyz EEF contract,
            # not the physical data-collection domain.
            "variant": "real",
            "action_type": "ee",
            "action_dim": 16,
            "native_raw_eef_dim": 20,
            "native_unified_action_dim": 80,
            "training_target": "next_achieved_state.eef",
            "source_action_eef": "retained_for_provenance_not_native_training_label",
            "pose_frame": "per_arm_robot_base",
            "position_unit": "m",
            "quaternion_order": "wxyz",
            "normalization_stats": stats,
            "camera_layout": list(CAMERAS),
            "rgb_contract": True,
            "validated_samples": samples,
        }
        if robot == "arx_x5":
            summary.update(source_reference_frame="base_link", source_eef_link="link6")
        if args.dataset_contract in (V12_TRAIN_CONTRACT, "arx-x5-real"):
            summary.update(dataset_contract=args.dataset_contract,
                source_format="lerobot_v2.1_native_train",
                source_metadata={name: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                    for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
                    for path in [split_root / "meta" / name]})
        (meta / "conversion_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output_root.exists():
            raise FileExistsError(f"output appeared during conversion: {output_root}")
        os.rename(stage, output_root)
    print(json.dumps({**summary, "output_dataset": str(output_root)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
