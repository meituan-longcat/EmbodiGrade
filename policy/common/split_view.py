"""Expose selected LeRobot episodes to native converters without copying videos."""

import json

from .prepare_data import (
    CAMERAS,
    check_split,
    dataset_robot,
    index_rows,
    payload,
    read_json,
    read_jsonl,
    trajectory_digest,
    write_json,
)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_split_view(source, selected, destination, *, version="dual-yam-sim"):
    """Pass original source indexes to the native converter without copying videos."""
    info = read_json(source / "meta/info.json")
    originals = index_rows(read_jsonl(source / "meta/episodes.jsonl"), "training")
    robot = dataset_robot(version)
    check_split(info, originals, robot, "train")
    stats = index_rows(read_jsonl(source / "meta/episodes_stats.jsonl"), "training statistics")
    ids = [row["episode_index"] for row in selected]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Selected episode indexes are duplicate or empty")
    leaf = destination / "train" / "selected"
    meta = leaf / "meta"
    meta.mkdir(parents=True)
    native_rows, sim_metadata = [], []
    total_frames = 0
    for row in selected:
        index = row["episode_index"]
        length = row["length"]
        original = originals[index]
        prompt = row["prompt"]
        if original["length"] != length or original["tasks"] != [prompt]:
            raise ValueError(f"Episode {index} metadata changed since selection")
        data = payload(source, info, index)
        if trajectory_digest(data, length, robot) != row["trajectory_sha256"]:
            raise ValueError(f"Episode {index} trajectory changed since selection")
        for path in [data, *(payload(source, info, index, camera=key) for key in CAMERAS)]:
            target = leaf / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path.resolve())
        native_rows.append(
            {
                "split": "train",
                "dataset_path": "train/selected",
                "episode_index": index,
                "prompt": prompt,
                "length": length,
                "source_dataset_path": "source/train",
            }
        )
        sim_metadata.append({"episode_index": index, "sim_metadata": {"task_item": {"prompt": prompt}}})
        total_frames += length

    write_jsonl(meta / "episodes.jsonl", (originals[index] for index in ids))
    write_jsonl(meta / "episodes_stats.jsonl", (stats[index] for index in ids))
    write_jsonl(meta / "sim_metadata.jsonl", sim_metadata)
    write_jsonl(meta / "tasks.jsonl", read_jsonl(source / "meta/tasks.jsonl"))
    write_json(
        meta / "info.json",
        {
            **info,
            "total_episodes": len(ids),
            "total_frames": total_frames,
            "total_videos": len(ids) * len(CAMERAS),
        },
    )
    write_json(
        destination / "summary.json",
        {
            "format": "lerobot_v2.1_subset_view",
            "domain": "real_robot" if robot == "arx_x5" else "eva_sim",
            "totals": {"train": {"episodes": len(ids), "frames": total_frames}},
        },
    )
    write_jsonl(destination / "train.episodes.jsonl", native_rows)
