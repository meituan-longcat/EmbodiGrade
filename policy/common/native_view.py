"""Make a compact LeRobot v2.1 training export for a native joint policy."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .launch import sha
from .native import DATASET_SCHEMA
from .prepare_data import (
    CAMERAS,
    check_split,
    dataset_robot,
    SCHEMA,
    index_rows,
    json_bytes,
    payload,
    read_json,
    read_jsonl,
    trajectory_digest,
    write_json,
)
from .split_view import write_jsonl


def _checked_source(root, info, selected):
    episodes = index_rows(read_jsonl(root / "meta/episodes.jsonl"), "training")
    check_split(info, episodes, dataset_robot(selected["dataset_version"]), "train")
    if selected["schema"] != SCHEMA or selected["training_episodes"] != len(episodes):
        raise ValueError("Expected the complete TRAIN export used for selection")
    rows = index_rows(selected["episodes"], "selection")
    if not rows or len(rows) != selected["selected_episodes"] or list(rows) != sorted(rows):
        raise ValueError("Expected selected episodes in source order")
    for index, row in rows.items():
        original = episodes[index]
        if original["length"] != row["length"] or original["tasks"] != [row["prompt"]]:
            raise ValueError(f"Episode {index} metadata changed after selection")
    return rows


def _source_file(root, info, index, camera=None):
    path = payload(root, info, index, camera=camera).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Episode {index} payload escapes the training split")
    return path


def prepare(source, manifest, output, adapter, copy_videos):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = source.resolve(strict=True)
    if output.resolve().is_relative_to(source):
        raise ValueError("Choose a new output directory outside TRAIN")
    raw_manifest = manifest.read_bytes()
    selection = json.loads(raw_manifest)
    info = read_json(source / "meta/info.json")
    selected = _checked_source(source, info, selection)
    tasks = read_jsonl(source / "meta/tasks.jsonl")
    prompts = {row["task_index"]: row["task"] for row in tasks}
    if len(prompts) != len(tasks) or len(tasks) != info["total_tasks"]:
        raise ValueError("Invalid source task lookup")
    stats = index_rows(read_jsonl(source / "meta/episodes_stats.jsonl"), "training statistics")
    output.mkdir(parents=True)
    adapter.robot_type = info["robot_type"]
    subdirectory = adapter.subdirectory
    if adapter.robot_type == "arx_x5":
        subdirectory = getattr(adapter, "real_subdirectory", subdirectory)
    dataset = output / "dataset" / subdirectory
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    episodes, statistics = [], []
    digest = hashlib.sha256(raw_manifest)
    frames = 0
    for new, (index, row) in enumerate(selected.items()):
        path = _source_file(source, info, index)
        length = row["length"]
        table = pq.read_table(path, use_threads=False)
        task_ids = table["task_index"].unique().to_pylist()
        if (
            len(task_ids) != 1
            or prompts[task_ids[0]] != row["prompt"]
            or table["episode_index"].unique().to_pylist() != [index]
            or table["frame_index"].to_pylist() != list(range(length))
        ):
            raise ValueError(f"Parquet indices or prompt disagree for episode {index}")

        # Native readers use contiguous episode and global frame numbers even for K < 10.
        per_episode = stats[index]["stats"]
        for name, values in (
            ("episode_index", np.full(length, new)),
            ("index", np.arange(frames, frames + length)),
        ):
            table = table.set_column(
                table.schema.get_field_index(name), name, pa.array(values, type=pa.int64())
            )
            per_episode[name] = {
                "min": [int(values.min())],
                "max": [int(values.max())],
                "mean": [float(values.mean())],
                "std": [float(values.std())],
                "count": [length],
            }
        table = adapter.convert(table, per_episode)
        chunk = f"chunk-{new // info['chunks_size']:03d}"
        data = dataset / "data" / chunk / f"episode_{new:06d}.parquet"
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data, compression="zstd")
        if trajectory_digest(data, length, info["robot_type"]) != row["trajectory_sha256"]:
            raise ValueError(f"Episode {index} trajectory changed after selection")
        digest.update(bytes.fromhex(sha(data)))
        for camera in CAMERAS:
            video = _source_file(source, info, index, camera)
            if not video.stat().st_size:
                raise ValueError(f"Empty video for episode {index}, {camera}")
            target = dataset / "videos" / chunk / camera / f"episode_{new:06d}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            if copy_videos:
                shutil.copyfile(video, target)
            else:
                target.symlink_to(video)
            digest.update(bytes.fromhex(sha(target)))
        episodes.append({"episode_index": new, "length": len(table), "tasks": [row["prompt"]]})
        statistics.append({"episode_index": new, "stats": per_episode})
        frames += len(table)
        if (new + 1) % 50 == 0:
            print(f"Prepared {new + 1}/{len(selected)} episodes", flush=True)

    if frames != selection["selected_frames"]:
        raise ValueError("Measured frame count differs from selection")
    count = len(episodes)
    info.update(
        total_episodes=count,
        total_frames=frames,
        total_videos=count * len(CAMERAS),
        total_chunks=(count - 1) // info["chunks_size"] + 1,
        splits={"train": f"0:{count}"},
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    adapter.finish(output, meta, info, frames)
    write_json(meta / "info.json", info)
    write_jsonl(meta / "episodes.jsonl", episodes)
    write_jsonl(meta / "episodes_stats.jsonl", statistics)
    write_jsonl(meta / "tasks.jsonl", tasks)
    for path in sorted([*meta.iterdir(), *output.glob("*.json")]):
        digest.update(json_bytes([str(path.relative_to(output)), sha(path)]))
    receipt = {
        "schema": DATASET_SCHEMA,
        "model": adapter.model,
        "dataset_id": "sha256:" + digest.hexdigest(),
        "selection_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "dataset_path": "dataset",
        "episodes": count,
        "frames": frames,
    }
    write_json(output / "native_dataset.json", receipt)
    print(json.dumps(receipt, indent=2))


def main(adapter_class):
    parser = argparse.ArgumentParser(
        description=f"Prepare selected TRAIN demonstrations for {adapter_class.model}"
    )
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--copy-videos", action="store_true", help="Copy videos instead of linking to TRAIN"
    )
    args = parser.parse_args()
    try:
        prepare(args.train_root, args.manifest, args.output, adapter_class(), args.copy_videos)
    except (ImportError, ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")
