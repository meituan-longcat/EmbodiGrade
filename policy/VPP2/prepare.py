"""Convert selected Dual-YAM or ARX X5 LeRobot v2.1 train manifests for VPP2.

Usage: python prepare.py --source ROOT --manifest SELECTION_JSON --output FRESH_ROOT
Preserves absolute EE16, native 30 Hz, episode membership and manifest prompts.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# The documented conversion entry runs this file directly in the native Python 3.10 environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.common.prepare_data import SCHEMA, check_split, dataset_robot, index_rows, payload, read_jsonl, trajectory_digest  # noqa: E402

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
EE_NAMES = [f"{arm}.{axis}" for arm in ("left", "right")
            for axis in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def load_episodes(source: Path, manifest: Path) -> list[dict]:
    return selected_episodes(source, json.loads(manifest.read_bytes()))


def selected_episodes(source: Path, selection: dict) -> list[dict]:
    source = source.resolve(strict=True)
    if selection.get("schema") != SCHEMA:
        raise ValueError("Expected a EmbodiGrade Few-Shot selection manifest")
    rows = selection["episodes"]
    if not rows or len(rows) != selection["selected_episodes"]:
        raise ValueError("Selected episode count differs from its manifest")
    info = json.loads((source / "meta/info.json").read_text())
    robot = dataset_robot(selection["dataset_version"])
    for column in ("action.eef", "observations.state.eef"):
        feature = info["features"][column]
        if (feature["dtype"], feature["shape"], feature["names"]) != ("float32", [16], EE_NAMES):
            raise ValueError(f"Expected absolute EE16 [xyz, qwxyz, gripper]: {column}")
    metadata = index_rows(read_jsonl(source / "meta/episodes.jsonl"), "training")
    count = len(metadata)
    check_split(info, metadata, robot, "train")
    if selection.get("training_episodes") != count:
        raise ValueError("Expected the complete training split used for selection")
    prompts = {entry["task"] for entry in read_jsonl(source / "meta/tasks.jsonl")}
    episodes = []
    for index, row in index_rows(rows, "selection").items():
        original = metadata.get(index)
        if (not original or not row["prompt"].strip() or row["prompt"] not in prompts
                or original["tasks"] != [row["prompt"]] or original["length"] != row["length"]):
            raise ValueError(f"Episode {index} metadata or prompt changed since selection")
        length = original["length"]
        data = payload(source, info, index)
        videos = [payload(source, info, index, camera=f"observation.images.{camera}") for camera in CAMERAS]
        for path in (data, *videos):
            if not path.resolve(strict=True).is_relative_to(source):
                raise ValueError(f"Episode asset escapes the training export: {path}")
        if trajectory_digest(data, length, robot) != row.get("trajectory_sha256"):
            raise ValueError(f"Episode {index} trajectory changed since selection")
        for video in videos:
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if stream.average_rate != 30 or stream.frames != length:
                    raise ValueError(f"Expected exactly {length} frames at 30 Hz: {video}")
        episodes.append(dict(
            dataset=robot, index=index, length=length, data=data, videos=videos,
            prompt=row["prompt"], task_id=row["task_id"], scene_id=original.get("scene_id", ""),
            task_name=robot if robot == "arx_x5" else row["task_id"],
        ))
    if sum(episode["length"] for episode in episodes) != selection["selected_frames"]:
        raise ValueError("Selected frame count differs from its manifest")
    return episodes


def convert_episode(episode: dict, output: Path) -> tuple[dict, dict]:
    stem = f"{episode['dataset']}/episode_{episode['index']:06d}"
    parquet_path, video_path = f"data/{stem}.parquet", f"videos/{stem}.mp4"
    parquet, video = output / parquet_path, output / video_path
    parquet.parent.mkdir(parents=True, exist_ok=True)
    video.parent.mkdir(parents=True, exist_ok=True)
    length = episode["length"]
    table = pq.read_table(episode["data"], columns=[
        "frame_index", "episode_index", "action.eef", "observations.state.eef"])
    if (len(table) != length or
            not np.array_equal(table["frame_index"].to_numpy(), np.arange(length)) or
            not np.all(table["episode_index"].to_numpy() == episode["index"])):
        raise ValueError(f"Episode identity/frame alignment mismatch: {episode['data']}")
    values = {}
    for name, column in (("action", "action.eef"), ("observation.state", "observations.state.eef")):
        values[name] = np.asarray(table[column].to_pylist(), dtype=np.float32)
        if values[name].shape != (length, 16) or not np.isfinite(values[name]).all():
            raise ValueError(f"Invalid {column}: {episode['data']}")
    pq.write_table(pa.table({
        "frame_index": np.arange(length), "raw_frame_index": np.arange(length),
        **{name: pa.array(value.tolist(), type=pa.list_(pa.float32()))
           for name, value in values.items()},
    }), parquet, compression="zstd")

    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
               "-filter_complex_threads", "1"]
    filters = []
    for index, path in enumerate(episode["videos"]):
        command += ["-threads", "1", "-i", str(path)]
        # Keep the released RoboDojo T layout: high view beside stacked wrists.
        scale = ("scale=640:480" if index == 0 else
                 "crop=w='min(iw,ih*4/3)':h='min(ih,iw*3/4)',scale=240:240")
        filters.append(f"[{index}:v]{scale},setsar=1,setpts=N/(30*TB)[v{index}]")
    filters += ["[v1][v2]vstack=inputs=2[side]",
                "[v0][side]hstack=inputs=2,scale=416:240[v]"]
    partial = video.with_suffix(".partial.mp4")
    command += ["-filter_complex", ";".join(filters), "-map", "[v]", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-r", "30", "-threads", "1", str(partial)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg failed for {episode['data']}: {result.stderr}")
    with av.open(str(partial)) as container:
        stream = container.streams.video[0]
        if (stream.width, stream.height, stream.average_rate, stream.frames) != (416, 240, 30, length):
            raise ValueError(f"Output video disagrees with episode frame contract: {partial}")
    partial.replace(video)
    row = dict(episode_index=episode["index"], source_dataset=episode["dataset"],
               task_name=episode["task_name"], task_id=episode["task_id"], scene_id=episode["scene_id"],
               video_path=video_path, parquet_path=parquet_path, fps=30,
               trim_start=0, trim_end=length, num_frames=length,
               high_level_instruction=episode["prompt"], training_prompt=PROMPT.format(task=episode["prompt"]))
    return row, values


def convert(source: Path, manifest: Path, output: Path, workers: int) -> dict:
    started = time.monotonic()
    manifest_bytes = manifest.read_bytes()
    episodes = selected_episodes(source, json.loads(manifest_bytes))
    output.mkdir(parents=True, exist_ok=False)
    rows, all_values = [], {"action": [], "observation.state": []}
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for row, values in pool.map(convert_episode, episodes, [output] * len(episodes)):
            rows.append(row)
            for name, value in values.items():
                all_values[name].append(value)
            if len(rows) % 25 == 0 or len(rows) == len(episodes):
                print(f"Converted {len(rows)}/{len(episodes)} episodes in {time.monotonic() - started:.1f}s", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    statistics = dict(num_episodes=len(rows), num_transition=sum(row["num_frames"] for row in rows))
    for group, column in (("action", "action"), ("state", "observation.state")):
        array = np.concatenate(all_values.pop(column)).astype(np.float64)
        metrics = dict(min=array.min(0), max=array.max(0), mean=array.mean(0),
                       std=array.std(0, ddof=1), q01=np.quantile(array, .01, axis=0),
                       q99=np.quantile(array, .99, axis=0))
        fields = {f"global_{key}": value.tolist() for key, value in metrics.items()}
        statistics[group] = {"default": fields}
    prompts = {prompt: f"text_embeds/prompt_{index:05d}.pt" for index, prompt in
               enumerate(dict.fromkeys(row["training_prompt"] for row in rows))}
    for row in rows:
        row["text_embedding_path"] = prompts[row["training_prompt"]]
    (output / "dataset_stats.json").write_text(json.dumps(statistics, indent=2) + "\n")
    (output / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")
    summary = dict(episodes=len(rows), frames=statistics["num_transition"], fps=30,
                   video_size=[240, 416], source=str(source), manifest=str(manifest),
                   elapsed_seconds=time.monotonic() - started,
                   absolute_ee16_names=EE_NAMES, action_horizon=32)
    (output / "conversion.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Expose consumer metadata only after every output and train statistic is ready.
    with (output / "train.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selection_hash = hashlib.sha256(manifest_bytes).hexdigest()
    artifact_hash = hashlib.sha256()
    for member in sorted(output.rglob("*")):
        if member.is_file() and member.name != "conversion.json":
            artifact_hash.update(str(member.relative_to(output)).encode() + bytes([0]))
            with member.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    artifact_hash.update(block)
    receipt = {
        "schema": "embodigrade-native-training-data/1",
        "model": "VPP2",
        "dataset_id": f"sha256:{artifact_hash.hexdigest()}",
        "dataset_path": ".",
        "selection_sha256": selection_hash,
        "episodes": summary["episodes"],
        "frames": summary["frames"],
    }
    (output / "dataset-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", "--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    print(json.dumps(convert(args.source.resolve(), args.manifest.resolve(), args.output.resolve(),
                             args.workers), indent=2))
