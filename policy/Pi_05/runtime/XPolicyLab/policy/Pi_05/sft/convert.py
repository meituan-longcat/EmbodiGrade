#!/usr/bin/env python3
"""Materialize RoboDojo/RoboTwin LeRobot v2.1 data for native Pi05.

The benchmark exports already use the canonical ``observation.state`` and
``action`` fields. Older EVA exports used ``observations.state.qpos`` and
``action.qpos``; those aliases are accepted for compatibility, but the output
always contains the canonical fields consumed by the native OpenPI config.

Videos are copied byte-for-byte by default. This is intentional for the
RoboDojo paper baseline: re-encoding would silently change the old snapshot's
decoded frames. ``--reencode-gop30`` is available for a new dataset when a
GOP30 materialization is explicitly desired.
"""

from __future__ import annotations

import argparse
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
from XPolicyLab.utils.video import reencode_video_gop30
from XPolicyLab.utils.dual_yam_split import (
    V12_TRAIN_CONTRACT,
    read_split_episodes,
    read_v12_train_episodes,
)


CANONICAL_SIGNALS = {
    "observation.state": ("observation.state", "observations.state.qpos"),
    "action": ("action", "action.qpos"),
}
VIDEOS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
STANDARD_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def signal_column(features: dict[str, Any], table: pa.Table, output_key: str) -> str:
    for candidate in CANONICAL_SIGNALS[output_key]:
        if candidate in features and candidate in table.column_names:
            return candidate
    raise ValueError(f"missing {output_key} (accepted aliases: {CANONICAL_SIGNALS[output_key]})")


def feature_signature(features: dict[str, Any]) -> tuple:
    """Compare only fields that must be shared across merged sources."""
    signature = []
    for key in (*CANONICAL_SIGNALS, *VIDEOS):
        spec = features.get(key)
        if spec is None:
            continue
        info = spec.get("info", {})
        signature.append(
            (
                key,
                spec.get("dtype"),
                tuple(spec.get("shape", [])),
                tuple(spec.get("names", [])) if isinstance(spec.get("names"), list) else spec.get("names"),
                info.get("video.height"),
                info.get("video.width"),
                info.get("video.channels"),
                info.get("video.fps"),
            )
        )
    return tuple(signature)


def validate_source(root: Path, expected_signature: tuple | None) -> tuple[dict[str, Any], int, tuple]:
    info = read_json(root / "meta/info.json")
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"not LeRobot v2.1: {root}")
    features = info.get("features", {})
    for output_key, aliases in CANONICAL_SIGNALS.items():
        source_key = next((key for key in aliases if key in features), None)
        if source_key is None:
            raise ValueError(f"{root}: missing {output_key}; accepted aliases={aliases}")
        if features[source_key].get("shape") != [14]:
            raise ValueError(f"{root}: {source_key} must have shape [14]")
    for key in VIDEOS:
        spec = features.get(key)
        if spec is None or spec.get("dtype") != "video":
            raise ValueError(f"{root}: missing RGB video feature {key}")
    for name in ("episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl"):
        if not (root / "meta" / name).is_file():
            raise ValueError(f"{root}: missing meta/{name}")
    count = int(info.get("total_episodes", -1))
    episodes = read_jsonl(root / "meta/episodes.jsonl")
    if count < 1 or len(episodes) != count:
        raise ValueError(f"{root}: episode metadata count differs from info.json ({count}/{len(episodes)})")
    signature = feature_signature(features)
    if expected_signature is not None and signature != expected_signature:
        raise ValueError(f"{root}: required feature schema differs from the first source")
    return info, count, signature


def replace_column(table: pa.Table, key: str, values: Any) -> pa.Table:
    index = table.schema.get_field_index(key)
    array = pa.array(values, type=table.schema.field(index).type if index >= 0 else None)
    if index < 0:
        return table.append_column(key, array)
    return table.set_column(index, table.schema.field(index), array)


def normalize_huggingface_metadata(table: pa.Table) -> pa.Table:
    """Keep fixed-size vectors compatible with the pinned datasets version.

    Some RoboTwin exports label fixed-length 14-vectors as the newer ``List``
    feature type in Parquet metadata.  The OpenPI environment pins a datasets
    version that accepts the equivalent ``Sequence`` representation (used by
    the RoboDojo exports), so normalize only the canonical state/action fields
    while preserving all other source metadata.
    """
    metadata = table.schema.metadata
    if not metadata or b"huggingface" not in metadata:
        return table
    payload = json.loads(metadata[b"huggingface"])
    features = payload.get("info", {}).get("features", {})
    changed = False
    for key in CANONICAL_SIGNALS:
        feature = features.get(key)
        if isinstance(feature, dict) and feature.get("_type") == "List":
            feature["_type"] = "Sequence"
            changed = True
    if not changed:
        return table
    updated = dict(metadata)
    updated[b"huggingface"] = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return table.replace_schema_metadata(updated)


def episode_stats(source: dict[str, Any], table: pa.Table, index: int) -> dict[str, Any]:
    row = dict(source)
    row["episode_index"] = index
    values: dict[str, Any] = {}
    for key in table.column_names:
        if key in VIDEOS or key in STANDARD_COLUMNS:
            continue
        array = np.asarray(table[key].to_pylist())
        if np.issubdtype(array.dtype, np.number):
            values[key] = stats(array)
    row["stats"] = values
    return row


def normalized_video_feature(spec: dict[str, Any]) -> dict[str, Any]:
    """Expose video metadata in the HWC convention expected by LeRobot/OpenPI."""
    result = dict(spec)
    info = dict(spec.get("info", {}))
    shape = spec.get("shape", [3, 480, 640])
    height = int(info.get("video.height", shape[-2]))
    width = int(info.get("video.width", shape[-1]))
    channels = int(info.get("video.channels", 3))
    result["shape"] = [height, width, channels]
    result["names"] = ["height", "width", "channels"]
    result["info"] = info
    return result


def source_video_path(source: Path, info: dict[str, Any], key: str, episode_index: int) -> Path:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    template = info.get(
        "video_path",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    return source / template.format(episode_chunk=chunk, video_key=key, episode_index=episode_index)


def copy_video(source: Path, target: Path, reencode: bool, *, prefer_link: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if reencode:
        reencode_video_gop30(source, target)
    elif prefer_link:
        source = source.resolve(strict=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    else:
        shutil.copy2(source, target)


def task_texts(source_tasks: dict[int, str], episode_row: dict[str, Any], table: pa.Table) -> list[str]:
    tasks = episode_row.get("tasks")
    if isinstance(tasks, list) and tasks and all(isinstance(task, str) for task in tasks):
        return [str(task) for task in tasks]
    values = sorted({int(value) for value in table["task_index"].to_pylist()})
    texts = [source_tasks[value] for value in values if value in source_tasks]
    if texts:
        return texts
    raise ValueError(f"episode {episode_row.get('episode_index')} has no resolvable task text")


def convert(
    sources: list[Path],
    target: Path,
    selected: int | None,
    dataset_kind: str,
    reencode: bool,
    max_episodes: int | None = None,
    split_root: Path | None = None,
    split: str = "train",
    env_cfg_type: str = "arx_x5",
    train_root: Path | None = None,
) -> dict[str, Any]:
    split_entries = None
    entries_by_source: dict[Path, list[Any]] = {}
    if train_root is not None:
        if sources or selected is not None or split_root is not None:
            raise ValueError("--train-root cannot be combined with sources, --episode or --split-root")
        if dataset_kind != V12_TRAIN_CONTRACT or env_cfg_type != "dual_yam" or split != "train":
            raise ValueError("Specify the training dataset kind, the dual_yam robot and the train split")
        if reencode:
            raise ValueError("Keep the original Dual-YAM RGB videos without re-encoding")
        split_entries = read_v12_train_episodes(train_root)
    elif dataset_kind == V12_TRAIN_CONTRACT:
        raise ValueError("Specify --train-root for the Dual-YAM training dataset")
    elif split_root is not None:
        if sources or selected is not None:
            raise ValueError("--split-root cannot be combined with sources or --episode")
        expected_robot = "arx_x5" if dataset_kind == "arx-x5-real" else "dual_yam"
        if dataset_kind not in {"arx-x5-real", "dual_yam_generalization_v1"} or env_cfg_type != expected_robot:
            raise ValueError(f"{dataset_kind} conversion requires --env-cfg-type {expected_robot}")
        split_entries = read_split_episodes(split_root, split, robot_type=env_cfg_type)
    elif not sources:
        raise ValueError("provide LeRobot sources, --split-root or --train-root")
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
    if target.exists():
        raise FileExistsError(f"refusing to overwrite output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    (staging / "meta").mkdir(parents=True)
    episodes: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    task_ids: dict[str, int] = {}
    chunks: dict[str, list[np.ndarray]] = {key: [] for key in CANONICAL_SIGNALS}
    expected_signature = None
    first_info: dict[str, Any] | None = None
    source_records: list[dict[str, Any]] = []
    source_episode_rows: list[dict[str, Any]] = []
    discovered = 0
    frame_offset = 0
    try:
        for source in sources:
            info, count, signature = validate_source(source, expected_signature)
            expected_signature = signature
            first_info = first_info or info
            discovered += count
            source_records.append(
                {
                    "root": str(source),
                    "episodes": count,
                    "frames": int(info.get("total_frames", -1)),
                    "robot_type": info.get("robot_type"),
                    "fps": info.get("fps"),
                }
            )
            source_tasks = {
                int(row["task_index"]): str(row["task"])
                for row in read_jsonl(source / "meta/tasks.jsonl")
            }
            source_episodes = {
                int(row["episode_index"]): row
                for row in read_jsonl(source / "meta/episodes.jsonl")
            }
            source_stats = {
                int(row["episode_index"]): row
                for row in read_jsonl(source / "meta/episodes_stats.jsonl")
            }
            manifest_by_index = {
                entry.episode_index: entry for entry in entries_by_source.get(source, [])
            }
            episode_ids = (
                list(manifest_by_index) if split_entries is not None
                else [selected] if selected is not None else sorted(source_episodes)
            )
            if max_episodes is not None and split_entries is None:
                if max_episodes < 1:
                    raise ValueError("--max-episodes must be positive")
                episode_ids = episode_ids[:max_episodes]
            if selected is not None and selected not in source_episodes:
                raise ValueError(f"episode {selected} does not exist in {source}")
            for old_index in episode_ids:
                new_index = len(episodes)
                old_chunk = old_index // int(info.get("chunks_size", 1000))
                data_template = info.get(
                    "data_path",
                    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                )
                table = pq.read_table(
                    source / data_template.format(episode_chunk=old_chunk, episode_index=old_index)
                )
                rows = table.num_rows
                source_row = source_episodes[old_index]
                expected_length = int(source_row.get("length", rows))
                if expected_length != rows:
                    raise ValueError(
                        f"{source} episode {old_index}: metadata length {expected_length} != parquet rows {rows}"
                    )
                manifest_entry = manifest_by_index.get(old_index)
                if manifest_entry is not None and rows != manifest_entry.length:
                    raise ValueError(
                        f"{source} episode {old_index}: manifest length {manifest_entry.length} != parquet rows {rows}"
                    )
                texts = (
                    [manifest_entry.prompt] if manifest_entry is not None
                    else task_texts(source_tasks, source_row, table)
                )
                for text in texts:
                    task_ids.setdefault(text, len(task_ids))
                frame_task_texts = (
                    [manifest_entry.prompt] * rows if manifest_entry is not None else [
                        source_tasks.get(int(value), texts[0]) for value in table["task_index"].to_pylist()
                    ]
                )
                remapped_tasks = np.asarray(
                    [task_ids.setdefault(text, len(task_ids)) for text in frame_task_texts], dtype=np.int64
                )
                for output_key in CANONICAL_SIGNALS:
                    input_key = signal_column(info["features"], table, output_key)
                    if output_key not in table.column_names:
                        table = table.append_column(output_key, table[input_key])
                table = replace_column(table, "episode_index", np.full(rows, new_index, dtype=np.int64))
                table = replace_column(table, "index", np.arange(frame_offset, frame_offset + rows, dtype=np.int64))
                table = replace_column(table, "frame_index", np.arange(rows, dtype=np.int64))
                table = replace_column(table, "task_index", remapped_tasks)
                table = normalize_huggingface_metadata(table)

                # The dual_yam adapter consumes 14D joint signals only. Do not
                # leak 16D EE columns into its LeRobot feature schema.
                if split_entries is not None:
                    keep = [
                        key for key in table.column_names
                        if key in STANDARD_COLUMNS or key in CANONICAL_SIGNALS
                    ]
                else:
                    aliases = {alias for values in CANONICAL_SIGNALS.values() for alias in values}
                    keep = [
                        key
                        for key in table.column_names
                        if key in STANDARD_COLUMNS or key in CANONICAL_SIGNALS or key not in aliases
                    ]
                table = table.select([key for key in keep if key in table.column_names])
                if split_entries is not None:
                    # The subset Parquet metadata describes the source qpos/EE
                    # columns, which no longer matches the canonical projection.
                    table = table.replace_schema_metadata(None)
                new_chunk = new_index // 1000
                data_dir = staging / f"data/chunk-{new_chunk:03d}"
                data_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, data_dir / f"episode_{new_index:06d}.parquet", compression="zstd")
                for key in CANONICAL_SIGNALS:
                    chunks[key].append(np.asarray(table[key].to_pylist(), dtype=np.float32))

                episode_row = dict(source_row)
                episode_row.update(
                    episode_index=new_index,
                    length=rows,
                    tasks=sorted(set(texts), key=lambda text: task_ids[text]),
                )
                episodes.append(episode_row)
                episode_stats_rows.append(episode_stats(source_stats[old_index], table, new_index))
                if manifest_entry is not None:
                    source_episode_rows.append({
                        "episode_index": new_index,
                        "source_dataset_path": manifest_entry.dataset_path,
                        "source_episode_index": old_index,
                        "prompt": manifest_entry.prompt,
                        "split": split,
                    })

                for key in VIDEOS:
                    source_video = source_video_path(source, info, key, old_index)
                    if not source_video.is_file():
                        raise FileNotFoundError(source_video)
                    target_video = staging / f"videos/chunk-{new_chunk:03d}/{key}/episode_{new_index:06d}.mp4"
                    copy_video(source_video, target_video, reencode, prefer_link=train_root is not None)
                frame_offset += rows
                if len(episodes) == 1 or len(episodes) % 100 == 0:
                    print(f"[Pi_05][convert] episodes={len(episodes)} frames={frame_offset}", flush=True)

        assert first_info is not None
        if split_entries is not None:
            expected_frames = sum(entry.length for entry in split_entries)
            if len(episodes) != len(split_entries) or frame_offset != expected_frames:
                raise ValueError(
                    f"split coverage differs from manifest: episodes {len(episodes)}/{len(split_entries)}, "
                    f"frames {frame_offset}/{expected_frames}"
                )
        source_features = first_info["features"]
        features: dict[str, Any] = {}
        for key, spec in source_features.items():
            if key in CANONICAL_SIGNALS or key in VIDEOS or key in STANDARD_COLUMNS:
                features[key] = normalized_video_feature(spec) if key in VIDEOS else dict(spec)
        for output_key, aliases in CANONICAL_SIGNALS.items():
            if output_key not in features:
                input_key = next(key for key in aliases if key in source_features)
                features[output_key] = dict(source_features[input_key])

        tasks = [
            {"task_index": index, "task": task}
            for task, index in sorted(task_ids.items(), key=lambda item: item[1])
        ]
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
            "dataset_kind": dataset_kind,
            "sources": len(sources),
            "source_records": source_records,
            "discovered": discovered,
            "selected": len(episodes),
            "converted": len(episodes),
            "rejected": 0,
            "frames": frame_offset,
            "tasks": len(tasks),
            "videos": len(episodes) * len(VIDEOS),
            "source_episode_index": selected,
            "env_cfg_type": env_cfg_type,
            "action_type": "joint",
            "action_dim": 14,
            "codebase_version": "v2.1",
            "video_mode": ("reencode_gop30" if reencode else
                           "hardlink_or_byte_copy" if train_root is not None else "byte_copy"),
            "paper_baseline": dataset_kind == "robodojo_paper_old",
            "output": str(target),
        }
        if split_entries is not None:
            summary.update(
                split=split,
                probe=max_episodes is not None,
            )
            if train_root is not None:
                summary.update(
                    train_contract=V12_TRAIN_CONTRACT,
                    train_root=str(train_root.resolve(strict=True)),
                    source_format="standalone_lerobot_v2.1",
                    source_episodes=len(split_entries),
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
        write_json(
            staging / "meta/modality.json",
            {
                "action": {
                    "left_joints": {"start": 0, "end": 6},
                    "left_gripper": {"start": 6, "end": 7},
                    "right_joints": {"start": 7, "end": 13},
                    "right_gripper": {"start": 13, "end": 14},
                },
                "state": {
                    "left_joints": {"start": 0, "end": 6},
                    "left_gripper": {"start": 6, "end": 7},
                    "right_joints": {"start": 7, "end": 13},
                    "right_gripper": {"start": 13, "end": 14},
                },
                "video": {
                    "cam_high": {"original_key": "observation.images.cam_high"},
                    "cam_left_wrist": {"original_key": "observation.images.cam_left_wrist"},
                    "cam_right_wrist": {"original_key": "observation.images.cam_right_wrist"},
                },
            },
        )
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--episode", type=int)
    parser.add_argument(
        "--dataset-kind",
        default="custom",
        choices=("robodojo_paper_old", "robotwin_clean", "dual_yam_generalization_v1", "arx-x5-real", V12_TRAIN_CONTRACT, "custom"),
    )
    parser.add_argument("--split-root", type=Path, help="Root of the selected LeRobot split")
    parser.add_argument("--train-root", type=Path, help="Root of the standalone Dual-YAM LeRobot training dataset")
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--env-cfg-type", default="arx_x5")
    parser.add_argument("--reencode-gop30", action="store_true")
    parser.add_argument("--max-episodes", type=int)
    args = parser.parse_args()
    sources = [source.resolve(strict=True) for source in args.sources]
    result = convert(
        sources,
        args.output.absolute(),
        args.episode,
        args.dataset_kind,
        args.reencode_gop30,
        args.max_episodes,
        args.split_root.resolve(strict=True) if args.split_root is not None else None,
        args.split,
        args.env_cfg_type,
        args.train_root.resolve(strict=True) if args.train_root is not None else None,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
