#!/usr/bin/env python3
"""Convert compatible LeRobot v2.1 datasets to Pi0's video-backed training schema."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from XPolicyLab.utils.process_data import get_robot_action_dim_info
from XPolicyLab.utils.dual_yam_split import (
    V12_TRAIN_CONTRACT,
    read_split_episodes,
    read_v12_train_episodes,
)
from XPolicyLab.utils.video import reencode_video_gop30


SIGNAL_ALIASES = {
    "observation.state": ("observations.state.qpos", "observation.state"),
    "action": ("action.qpos", "action"),
}
VIDEOS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def stats(values: np.ndarray, quantiles: bool = False) -> dict[str, list]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    result = {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [len(values)],
    }
    if quantiles:
        for name, q in (("q01", 0.01), ("q99", 0.99), ("q02", 0.02), ("q98", 0.98)):
            result[name] = np.quantile(values, q, axis=0).tolist()
    return result


def validate(
    root: Path, expected_features: dict | None, env_cfg_type: str
) -> tuple[dict, int, dict[str, str]]:
    info = read_json(root / "meta/info.json")
    features = info.get("features", {})
    dimensions = get_robot_action_dim_info(env_cfg_type)
    action_dim = sum(dimensions["arm_dim"]) + sum(dimensions["ee_dim"])
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"not LeRobot v2.1: {root}")
    signals = {
        target: next((alias for alias in aliases if alias in features), "")
        for target, aliases in SIGNAL_ALIASES.items()
    }
    missing_signals = [target for target, source in signals.items() if not source]
    if missing_signals:
        raise ValueError(f"{root}: missing state/action signals {missing_signals}")
    for key in (*signals.values(), *VIDEOS):
        if key not in features:
            raise ValueError(f"{root}: missing feature {key}")
    for key in signals.values():
        if features[key].get("shape") != [action_dim]:
            raise ValueError(f"{root}: {key} must have shape [{action_dim}]")
    if expected_features is not None and features != expected_features:
        raise ValueError(f"{root}: feature schema differs from first source")
    for name in ("episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl"):
        if not (root / "meta" / name).is_file():
            raise ValueError(f"{root}: missing meta/{name}")
    return info, int(info["total_episodes"]), signals


def replace(table: pa.Table, key: str, values: np.ndarray) -> pa.Table:
    index = table.schema.get_field_index(key)
    if index < 0:
        raise ValueError(f"episode parquet missing {key}")
    return table.set_column(
        index,
        table.schema.field(index),
        pa.array(values, type=table.schema.field(index).type),
    )


def episode_stats(
    source: dict[str, Any], table: pa.Table, index: int
) -> dict[str, Any]:
    row = dict(source)
    row["episode_index"] = index
    values = dict(row.get("stats", {}))
    for key in table.column_names:
        if key in VIDEOS:
            continue
        array = np.asarray(table[key].to_pylist())
        if np.issubdtype(array.dtype, np.number):
            values[key] = stats(array)
    row["stats"] = values
    return row


def encode_video(pair: tuple[Path, Path]) -> None:
    source, destination = pair
    reencode_video_gop30(source, destination)


def link_or_copy(source: Path, destination: Path) -> None:
    # Split views contain relative symlinks. Link the actual video payload so
    # the converted dataset never inherits a link relative to the old leaf.
    source = source.resolve(strict=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def convert(
    sources: list[Path],
    target: Path,
    selected: list[int] | None,
    env_cfg_type: str,
    preserve_videos: bool,
    split_root: Path | None = None,
    split: str = "train",
    max_episodes: int | None = None,
    dataset_kind: str = "custom",
    train_root: Path | None = None,
) -> dict[str, Any]:
    split_entries = None
    entries_by_source: dict[Path, list[Any]] = {}
    if train_root is not None:
        if sources or selected is not None or split_root is not None:
            raise ValueError("--train-root cannot be combined with sources, --episode or --split-root")
        if dataset_kind != V12_TRAIN_CONTRACT or env_cfg_type != "dual_yam" or split != "train":
            raise ValueError("Specify the training dataset kind, the dual_yam robot and the train split")
        if not preserve_videos:
            raise ValueError("Use --preserve-videos to keep the original Dual-YAM RGB videos without re-encoding")
        split_entries = read_v12_train_episodes(train_root)
    elif dataset_kind == V12_TRAIN_CONTRACT:
        raise ValueError("Specify --train-root for the Dual-YAM training dataset")
    elif split_root is not None:
        if sources or selected is not None:
            raise ValueError("--split-root cannot be combined with sources or --episode")
        expected_robot = "arx_x5" if dataset_kind == "arx-x5-real" else "dual_yam"
        if env_cfg_type != expected_robot:
            raise ValueError(f"{dataset_kind} conversion requires --env-cfg-type {expected_robot}")
        split_entries = read_split_episodes(split_root, split, robot_type=env_cfg_type)
    elif not sources:
        raise ValueError("provide LeRobot sources, --split-root or --train-root")
    elif max_episodes is not None:
        raise ValueError("--max-episodes requires --split-root or --train-root")
    if split_entries is not None:
        if max_episodes is not None:
            if max_episodes < 1:
                raise ValueError("--max-episodes must be positive")
            split_entries = split_entries[:max_episodes]
        for entry in split_entries:
            entries_by_source.setdefault(entry.source_root, []).append(entry)
        sources = list(entries_by_source)
    if selected is not None and len(sources) != 1:
        raise ValueError("--episode requires exactly one source")
    if selected is not None and len(set(selected)) != len(selected):
        raise ValueError("--episode values must be unique")
    dimensions = get_robot_action_dim_info(env_cfg_type)
    action_dim = sum(dimensions["arm_dim"]) + sum(dimensions["ee_dim"])
    if target.exists():
        raise FileExistsError(f"refusing to overwrite output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    (staging / "meta").mkdir()
    episodes: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    task_ids: dict[str, int] = {}
    chunks: dict[str, list[np.ndarray]] = {key: [] for key in SIGNAL_ALIASES}
    expected_features = None
    expected_signals = None
    first_info = None
    source_episode_rows: list[dict[str, Any]] = []
    discovered = 0
    frame_offset = 0
    try:
        for source in sources:
            info, count, signals = validate(source, expected_features, env_cfg_type)
            if expected_signals is not None and signals != expected_signals:
                raise ValueError(f"{source}: signal schema differs from first source")
            expected_signals = signals
            discovered += count
            expected_features = info["features"]
            first_info = first_info or info
            source_tasks = {
                int(row["task_index"]): str(row["task"])
                for row in read_jsonl(source / "meta/tasks.jsonl")
            }
            source_episodes = {
                int(row["episode_index"]): row
                for row in read_jsonl(source / "meta/episodes.jsonl")
            }
            if len(source_episodes) != count:
                raise ValueError(f"{source}: episode metadata count differs from info.json ({count})")
            source_stats = {
                int(row["episode_index"]): row
                for row in read_jsonl(source / "meta/episodes_stats.jsonl")
            }
            manifest_by_index = {
                entry.episode_index: entry for entry in entries_by_source.get(source, [])
            }
            episode_ids = (
                list(manifest_by_index) if split_entries is not None
                else selected if selected is not None else sorted(source_episodes)
            )
            missing = sorted(set(episode_ids) - set(source_episodes))
            if missing:
                raise ValueError(f"episodes do not exist in {source}: {missing}")
            for source_position, old_index in enumerate(episode_ids, start=1):
                new_index = len(episodes)
                old_chunk, new_chunk = old_index // 1000, new_index // 1000
                src_pq = (
                    source
                    / f"data/chunk-{old_chunk:03d}/episode_{old_index:06d}.parquet"
                )
                table = pq.read_table(src_pq)
                rows = table.num_rows
                manifest_entry = manifest_by_index.get(old_index)
                if manifest_entry is not None and rows != manifest_entry.length:
                    raise ValueError(
                        f"{source} episode {old_index}: manifest length {manifest_entry.length} != parquet rows {rows}"
                    )
                old_tasks = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
                if manifest_entry is not None:
                    new_tasks = np.full(
                        rows, task_ids.setdefault(manifest_entry.prompt, len(task_ids)), dtype=np.int64
                    )
                else:
                    new_tasks = np.asarray(
                        [
                            task_ids.setdefault(source_tasks[int(value)], len(task_ids))
                            for value in old_tasks
                        ],
                        dtype=np.int64,
                    )
                identity_episode = (
                    len(sources) == 1
                    and selected is None
                    and new_index == old_index
                    and all(output_key == input_key for output_key, input_key in signals.items())
                    and np.array_equal(old_tasks, new_tasks)
                    and np.all(
                        np.asarray(table["episode_index"].to_pylist()) == old_index
                    )
                    and np.array_equal(
                        np.asarray(table["index"].to_pylist()),
                        np.arange(frame_offset, frame_offset + rows),
                    )
                )
                if not identity_episode:
                    for output_key, input_key in signals.items():
                        if output_key in table.column_names:
                            table = replace(
                                table, output_key, table[input_key].to_pylist()
                            )
                        else:
                            table = table.append_column(output_key, table[input_key])
                    table = replace(table, "episode_index", np.full(rows, new_index))
                    table = replace(
                        table, "index", np.arange(frame_offset, frame_offset + rows)
                    )
                    table = replace(table, "task_index", new_tasks)
                if split_entries is not None:
                    table = table.select([
                        key for key in table.column_names
                        if key in {"timestamp", "frame_index", "episode_index", "index", "task_index"}
                        or key in SIGNAL_ALIASES
                    ])
                data_dir = staging / f"data/chunk-{new_chunk:03d}"
                data_dir.mkdir(parents=True, exist_ok=True)
                output_parquet = data_dir / f"episode_{new_index:06d}.parquet"
                # Always rewrite parquet instead of hard-linking an identity
                # episode.  Some RoboTwin exports were written by a newer
                # HuggingFace datasets release and embed a ``List`` feature in
                # the Arrow schema metadata.  Pi0's pinned datasets release
                # only recognizes the older ``Sequence`` spelling.  Dropping
                # the version-specific metadata lets datasets infer the same
                # fixed-size list from Arrow while preserving every value.
                table = table.replace_schema_metadata(None)
                pq.write_table(table, output_parquet, compression="zstd")
                for key in SIGNAL_ALIASES:
                    chunks[key].append(
                        np.asarray(table[key].to_pylist(), dtype=np.float32)
                    )
                row = dict(source_episodes[old_index])
                row.update(episode_index=new_index, length=rows)
                if manifest_entry is not None:
                    row["tasks"] = [manifest_entry.prompt]
                episodes.append(row)
                source_episode_stats = source_stats[old_index]
                if train_root is not None:
                    # Conversion drops the EEF and capture columns. Do not retain
                    # statistics for signals absent from the output schema.
                    source_episode_stats = dict(source_episode_stats, stats={})
                episode_stats_rows.append(
                    episode_stats(source_episode_stats, table, new_index)
                )
                if manifest_entry is not None:
                    source_episode_rows.append({
                        "episode_index": new_index,
                        "source_dataset_path": manifest_entry.dataset_path,
                        "source_episode_index": old_index,
                        "prompt": manifest_entry.prompt,
                        "split": split,
                    })
                video_pairs = []
                for key in VIDEOS:
                    source_video = (
                        source
                        / f"videos/chunk-{old_chunk:03d}/{key}/episode_{old_index:06d}.mp4"
                    )
                    if not source_video.is_file():
                        raise FileNotFoundError(source_video)
                    video_dir = staging / f"videos/chunk-{new_chunk:03d}/{key}"
                    video_dir.mkdir(parents=True, exist_ok=True)
                    video_pairs.append(
                        (source_video, video_dir / f"episode_{new_index:06d}.mp4")
                    )
                if preserve_videos:
                    for source_video, destination in video_pairs:
                        link_or_copy(source_video, destination)
                else:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=len(VIDEOS)
                    ) as executor:
                        list(executor.map(encode_video, video_pairs))
                frame_offset += rows
                if (
                    source_position == 1
                    or source_position % 10 == 0
                    or source_position == len(episode_ids)
                ):
                    print(
                        f"[Pi_0] converted {source_position}/{len(episode_ids)} "
                        f"source episodes ({len(episodes)} total)",
                        flush=True,
                    )
        if split_entries is not None:
            expected_frames = sum(entry.length for entry in split_entries)
            if len(episodes) != len(split_entries) or frame_offset != expected_frames:
                raise ValueError(
                    f"split coverage differs from manifest: episodes {len(episodes)}/{len(split_entries)}, "
                    f"frames {frame_offset}/{expected_frames}"
                )
        tasks = [
            {"task_index": index, "task": task}
            for task, index in sorted(task_ids.items(), key=lambda item: item[1])
        ]
        features = {
            key: value
            for key, value in first_info["features"].items()
            if (value.get("dtype") != "video" or key in VIDEOS)
            and (
                split_entries is None
                or key in VIDEOS
                or key in {"timestamp", "frame_index", "episode_index", "index", "task_index"}
            )
        }
        assert expected_signals is not None
        for output_key, input_key in expected_signals.items():
            features[output_key] = dict(first_info["features"][input_key])
        info = dict(first_info)
        info.update(
            features=features,
            total_episodes=len(episodes),
            total_frames=frame_offset,
            total_tasks=len(tasks),
            total_videos=len(episodes) * len(VIDEOS),
            total_chunks=(len(episodes) + 999) // 1000,
            splits={split if split_entries is not None else "train": f"0:{len(episodes)}"},
        )
        aggregate = {
            key: stats(np.concatenate(parts), quantiles=True)
            for key, parts in chunks.items()
        }
        summary = {
            "sources": len(sources),
            "discovered": discovered,
            "selected": len(episodes),
            "converted": len(episodes),
            "rejected": 0,
            "frames": frame_offset,
            "tasks": len(tasks),
            "env_cfg_type": env_cfg_type,
            "action_dim": action_dim,
            "output": str(target),
        }
        if split_entries is not None:
            summary.update(
                dataset_kind=dataset_kind,
                split=split,
                probe=max_episodes is not None,
            )
            if train_root is not None:
                summary.update(
                    train_contract=V12_TRAIN_CONTRACT,
                    train_root=str(train_root.resolve(strict=True)),
                    source_format="standalone_lerobot_v2.1",
                    source_episodes=len(split_entries),
                    video_mode="hardlink_or_byte_copy",
                )
            else:
                summary.update(split_root=str(split_root), manifest_episodes=len(split_entries))
        write_json(staging / "meta/info.json", info)
        write_json(staging / "meta/stats.json", aggregate)
        write_json(staging / "meta/conversion_summary.json", summary)
        write_jsonl(staging / "meta/episodes.jsonl", episodes)
        write_jsonl(staging / "meta/episodes_stats.jsonl", episode_stats_rows)
        write_jsonl(staging / "meta/tasks.jsonl", tasks)
        if split_entries is not None:
            write_jsonl(staging / "meta/source_episodes.jsonl", source_episode_rows)
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging)
        raise
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--episode",
        type=int,
        action="append",
        help="source episode to convert; repeat to select several, omit for all episodes",
    )
    parser.add_argument("--env-cfg-type", default="arx_x5")
    parser.add_argument("--split-root", type=Path, help="Root of the selected LeRobot split")
    parser.add_argument("--train-root", type=Path, help="Root of the standalone Dual-YAM LeRobot training dataset")
    parser.add_argument(
        "--dataset-kind", choices=("custom", "dual_yam_generalization_v1", "arx-x5-real", V12_TRAIN_CONTRACT), default="custom",
    )
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--max-episodes", type=int, help="bounded split fixture; never use for formal training")
    parser.add_argument(
        "--preserve-videos",
        action="store_true",
        help="keep source video codec/GOP and hard-link when possible",
    )
    args = parser.parse_args()
    sources = [source.resolve(strict=True) for source in args.sources]
    result = convert(
        sources,
        args.output.absolute(),
        args.episode,
        args.env_cfg_type,
        args.preserve_videos,
        args.split_root.resolve(strict=True) if args.split_root is not None else None,
        args.split,
        args.max_episodes,
        args.dataset_kind,
        args.train_root.resolve(strict=True) if args.train_root is not None else None,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
