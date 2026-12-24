#!/usr/bin/env python3
"""Convert selected Dual-YAM or ARX X5 training episodes to native Hy-VLA HDF5.

Preserve the native command/state alignment, RGB views and EEF normalization
from the archived XPolicyLab conversion.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

MODEL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MODEL_ROOT.parents[1]
XPL_ROOT = MODEL_ROOT / "runtime/XPolicyLab"
NATIVE_ROOT = XPL_ROOT / "policy/Hy_Embodied_05_VLA/native_hy"
sys.path[:0] = [str(REPO_ROOT), str(XPL_ROOT), str(NATIVE_ROOT)]

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
from policy.common.prepare_data import SCHEMA, check_split, dataset_robot, index_rows, payload, read_json, read_jsonl, trajectory_digest, write_json
from XPolicyLab.utils.process_data import decode_image_bit, get_robot_action_dim_info
from hy_vla.data.dual_yam_eef import read_eef, all_command_targets, command_targets
from hy_vla.utils.transform_utils import convert_PosQuat2PosRotationMatrix_batch

SIGNALS = ("observations.state.qpos", "action.qpos", "observations.state.eef", "action.eef")
CAMERAS = (("cam_head", "observation.images.cam_high"), ("cam_left_wrist", "observation.images.cam_left_wrist"), ("cam_right_wrist", "observation.images.cam_right_wrist"))


def episode_path(root, robot, index):
    task = "real_v14" if robot == "arx_x5" else "dual_yam"
    return root / task / robot / "data" / f"episode_{index:07d}.hdf5"


def convert_episode(payload):
    source, destination, index, length, prompt = payload
    source, destination = Path(source), Path(destination)
    cv2.setNumThreads(1)
    info = json.loads((source / "meta/info.json").read_text())
    values = {"episode_chunk": index // info["chunks_size"], "episode_index": index}
    table = pq.read_table(source / info["data_path"].format(**values), columns=list(SIGNALS))
    arrays = {name: np.asarray(table[name].to_pylist(), dtype=np.float32) for name in SIGNALS}
    robot = info["robot_type"]
    dimensions = get_robot_action_dim_info(robot)
    joint_dim = sum(dimensions["arm_dim"]) + sum(dimensions["ee_dim"])
    eef_dim = 7 * len(dimensions["arm_dim"]) + sum(dimensions["ee_dim"])
    for name, array in arrays.items():
        width = eef_dim if name.endswith("eef") else joint_dim
        if array.shape != (length, width) or not np.isfinite(array).all():
            raise ValueError(f"Bad source values: episode={index} {name} {array.shape}")
        if name.endswith("eef"):
            for start in (3, 11):
                if not np.allclose(np.linalg.norm(array[:, start:start + 4], axis=1), 1.0, atol=1e-4):
                    raise ValueError(f"Invalid quaternion in {name} for episode {index}")
    output = episode_path(destination, robot, index)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_suffix(".partial.hdf5")
    if partial.exists():
        raise FileExistsError(partial)
    with h5py.File(partial, "w") as f:
        real = robot == "arx_x5"
        f.attrs.update(dataset_contract="arx-x5-real" if real else "dual_yam_sim",
                       source_episode=index, source_root=str(source),
                       temporal_mapping="state[t],action[t],image[t]", eef_quaternion_order="wxyz",
                       eef_reference_frame="base_link_per_arm" if real else "arm_base",
                       eef_link="link6" if real else "tcp", image_color_order="RGB")
        if real:
            f.attrs.update(source_robot=robot, eef_position_unit="metre")
        for group_name, prefix in (("state", "observations.state"), ("action", "action")):
            group = f.create_group(group_name)
            qpos, eef = arrays[f"{prefix}.qpos"], arrays[f"{prefix}.eef"]
            arm_width, grip_width = dimensions["arm_dim"], dimensions["ee_dim"]
            joint_start, eef_start = 0, 0
            for arm, aw, gw in zip(("left", "right"), arm_width, grip_width):
                group.create_dataset(f"{arm}_arm_joint_states", data=qpos[:, joint_start:joint_start+aw])
                group.create_dataset(f"{arm}_qpos_gripper", data=qpos[:, joint_start+aw:joint_start+aw+gw])
                group.create_dataset(f"{arm}_ee_poses", data=eef[:, eef_start:eef_start+7])
                group.create_dataset(f"{arm}_ee_joint_states", data=eef[:, eef_start+7:eef_start+7+gw])
                joint_start += aw + gw
                eef_start += 7 + gw
        f.create_dataset("instruction", data=prompt, dtype=h5py.string_dtype("utf-8"))
        f.create_dataset("additional_info/frequency", data=30)
        for target_cam, source_cam in CAMERAS:
            path = source / info["video_path"].format(**values, video_key=source_cam)
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open {path}")
            colors = f.create_dataset(f"vision/{target_cam}/colors", (length,), dtype=h5py.vlen_dtype(np.uint8))
            decoded_count = 0
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if decoded_count >= length or rgb.shape != (480, 640, 3):
                    raise ValueError(f"Video shape/count mismatch {path}")
                ok, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                colors[decoded_count] = encoded.reshape(-1)
                if decoded_count in {0, length // 2, length - 1}:
                    decoded = decode_image_bit(colors[decoded_count])
                    if decoded.shape != rgb.shape or np.abs(decoded.astype(float)-rgb).mean() > 10:
                        raise ValueError("RGB JPEG roundtrip mismatch")
                decoded_count += 1
            capture.release()
            if decoded_count != length:
                raise ValueError(f"Incomplete video {path}: {decoded_count}/{length}")
        # Prove same implementation for train-time and statistics-time targets.
        state, commands = read_eef(f["state"]), read_eef(f["action"])
        relative, absolute = all_command_targets(state, commands, 25)
        for step in (0, length // 2, length - 1):
            rel_check, abs_check = command_targets(state, commands, step, 25)
            np.testing.assert_allclose(relative[step], rel_check, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(absolute[step], abs_check, atol=2e-5, rtol=2e-5)
        f.attrs["complete"] = True
    os.replace(partial, output)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"episode": index, "frames": length, "bytes": output.stat().st_size, "sha256": digest}


class Moments:
    def __init__(self):
        self.count, self.mean, self.m2 = 0, None, None

    def update(self, values):
        values = values.astype(np.float64)
        count = len(values)
        mean = values.mean(axis=0)
        m2 = np.square(values - mean).sum(axis=0)
        if self.count == 0:
            self.count, self.mean, self.m2 = count, mean, m2
            return
        delta = mean - self.mean
        total = self.count + count
        self.m2 += m2 + delta * delta * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def finish(self, floor):
        return self.mean.astype(np.float32), np.maximum(np.sqrt(self.m2/(self.count-1)), floor).astype(np.float32)


def get_selection(source: Path, manifest: dict) -> list[dict]:
    info = read_json(source / "meta/info.json")
    robot = dataset_robot(manifest["dataset_version"])
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Expected a EmbodiGrade Few-Shot selection manifest")
    rows = index_rows(read_jsonl(source / "meta/episodes.jsonl"), "training data")
    check_split(info, rows, robot, "train")
    selected = index_rows(manifest["episodes"], "selection manifest")
    if not selected or len(selected) != manifest["selected_episodes"]:
        raise ValueError("Selection episode count does not match the manifest")
    for index, episode in selected.items():
        row = rows[index]
        if row["length"] != episode["length"] or row["tasks"] != [episode["prompt"]]:
            raise ValueError(f"Selection metadata differs for episode {index}")
        if trajectory_digest(payload(source, info, index), episode["length"], robot) != episode["trajectory_sha256"]:
            raise ValueError(f"Selection trajectory differs for episode {index}")
    if sum(e["length"] for e in selected.values()) != manifest["selected_frames"]:
        raise ValueError("Selection frame count does not match the manifest")
    return [episode for _, episode in sorted(selected.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source = args.train_root.resolve(strict=True)
    output = args.output.absolute()
    selection_bytes = args.manifest.read_bytes()
    manifest = json.loads(selection_bytes)
    robot = dataset_robot(manifest["dataset_version"])
    episodes = get_selection(source, manifest)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    payloads = [(str(source), str(output), ep["episode_index"], ep["length"], ep["prompt"])
                for ep in episodes]
    outputs = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(convert_episode, payloads, chunksize=1):
            outputs.append(result)
            print(json.dumps({"event": "episode", "completed": len(outputs),
                              "total": len(episodes), **result}), flush=True)

    state_moments, relative_moments, absolute_moments = Moments(), Moments(), Moments()
    for ep in episodes:
        path = episode_path(output, robot, ep["episode_index"])
        with h5py.File(path, "r") as episode_file:
            state, commands = read_eef(episode_file["state"]), read_eef(episode_file["action"])
            relative, absolute = all_command_targets(state, commands, 25)
            state_moments.update(convert_PosQuat2PosRotationMatrix_batch(state, quat_order="xyzw"))
            relative_moments.update(relative)
            absolute_moments.update(absolute)
    qm, qs = state_moments.finish(1e-4)
    am, ast = relative_moments.finish(1e-5)
    aa, aas = absolute_moments.finish(1e-5)
    norm = output / "norm_stats.pkl"
    with norm.open("wb") as stream:
        pickle.dump(dict(qpos_mean=qm, qpos_std=qs, action_mean=am, action_std=ast,
                         action_mean_abs=aa, action_std_abs=aas, first_frame=None), stream)
    content = {"episode_outputs": outputs, "normalization_sha256": hashlib.sha256(norm.read_bytes()).hexdigest()}
    dataset_id = "sha256:" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    receipt = {
        "schema": "embodigrade-native-training-data/1",
        "model": "Hy_Embodied_05_VLA",
        "dataset_path": ".",
        "dataset_id": dataset_id,
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "episodes": len(episodes),
        "frames": sum(ep["length"] for ep in episodes),
    }
    write_json(output / "conversion_summary.json", {**receipt, **content, "elapsed_s": time.time() - started})
    write_json(output / "native_dataset.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
