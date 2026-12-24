#!/usr/bin/env python3
"""Convert selected demonstrations to native GR00T LeRobot data."""

from __future__ import annotations

import argparse
import hashlib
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.common.prepare_data import SCHEMA, dataset_robot, index_rows, payload, trajectory_digest

SIGNAL_ALIASES = {
    "observation.state": ("observations.state.qpos", "observation.state"),
    "action": ("action.qpos", "action"),
    "observations.state.eef": ("observations.state.eef",),
    "action.eef": ("action.eef",),
}
REQUIRED_SIGNAL_KEYS = ("observation.state", "action")
VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
SEGMENTS = {
    "left_arm": (0, 7),
    "right_arm": (7, 14),
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def array_stats(values: np.ndarray, quantiles: bool = False) -> dict[str, list]:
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
        for name, value in (("q01", 0.01), ("q99", 0.99), ("q02", 0.02), ("q98", 0.98)):
            result[name] = np.quantile(values, value, axis=0).tolist()
    return result


def modality() -> dict[str, Any]:
    segments = {
        name: {"original_key": "observation.state", "start": start, "end": end}
        for name, (start, end) in SEGMENTS.items()
    }
    actions = {
        name: {"original_key": "action", "start": start, "end": end}
        for name, (start, end) in SEGMENTS.items()
    }
    videos = {
        "front": {"original_key": VIDEO_KEYS[0]},
        "left_wrist": {"original_key": VIDEO_KEYS[1]},
        "right_wrist": {"original_key": VIDEO_KEYS[2]},
    }
    return {
        "state": segments,
        "action": actions,
        "video": videos,
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def resolve_signal_sources(features: dict[str, Any]) -> dict[str, str]:
    """Resolve standard LeRobot signals and optional EVA EEF extensions."""
    resolved = {
        target: next((alias for alias in aliases if alias in features), "")
        for target, aliases in SIGNAL_ALIASES.items()
    }
    missing = [key for key in REQUIRED_SIGNAL_KEYS if not resolved[key]]
    if missing:
        raise ValueError(f"missing required state/action signals: {missing}")
    has_eef_state = bool(resolved["observations.state.eef"])
    has_eef_action = bool(resolved["action.eef"])
    if has_eef_state != has_eef_action:
        raise ValueError("EEF state/action extensions must either both exist or both be absent")
    return {target: source for target, source in resolved.items() if source}


def validate_source(
    root: Path, expected_features: dict | None
) -> tuple[dict, dict[str, str]]:
    info = read_json(root / "meta/info.json")
    features = info.get("features", {})
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"not a LeRobot v2.1 dataset: {root}")
    signal_sources = resolve_signal_sources(features)
    for target in REQUIRED_SIGNAL_KEYS:
        source = signal_sources[target]
        if features.get(source, {}).get("shape") != [14]:
            raise ValueError(f"{root}: {source} must have shape [14]")
    for key in (*signal_sources.values(), *VIDEO_KEYS):
        if key not in features:
            raise ValueError(f"{root}: missing feature {key}")
    if expected_features is not None and features != expected_features:
        raise ValueError(f"feature schema differs from the first dataset: {root}")
    for name in ("episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl"):
        if not (root / "meta" / name).is_file():
            raise ValueError(f"{root}: missing meta/{name}")
    return info, signal_sources


def replace_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise ValueError(f"episode parquet is missing {name}")
    field = table.schema.field(index)
    return table.set_column(index, field, pa.array(values, type=field.type))


def update_episode_stats(source: dict[str, Any], table: pa.Table, episode_index: int) -> dict[str, Any]:
    row = dict(source)
    row["episode_index"] = episode_index
    stats = dict(row.get("stats", {}))
    for key in table.column_names:
        if key in VIDEO_KEYS:
            continue
        values = np.asarray(table[key].to_pylist())
        if np.issubdtype(values.dtype, np.number):
            stats[key] = array_stats(values)
    row["stats"] = stats
    return row


def build_stats(chunks: dict[str, list[np.ndarray]]) -> dict[str, Any]:
    values = {key: np.concatenate(parts) for key, parts in chunks.items()}
    stats = {
        key: array_stats(value, quantiles=key in ("observation.state", "action"))
        for key, value in values.items()
    }
    norm_stats = {}
    indices = {
        "arm.position": [*range(6), *range(7, 13)],
        "effector.position": [6, 13],
    }
    for source_key in ("observation.state", "action"):
        for suffix, selected in indices.items():
            norm_stats[f"{source_key}.{suffix}"] = {
                name: [stats[source_key][name][index] for index in selected]
                for name in ("mean", "std", "q01", "q99", "q02", "q98")
            }
    stats["norm_stats"] = norm_stats
    return stats


def merge(
    sources: list[Path],
    target: Path,
    manifest_path: Path,
) -> dict[str, int]:
    if len(sources) != 1:
        raise ValueError("Provide one aligned training export")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Expected a EmbodiGrade Few-Shot selection manifest")
    selected = index_rows(manifest["episodes"], "selection manifest")
    if not selected or len(selected) != manifest["selected_episodes"]:
        raise ValueError("Selection episode count differs from the manifest")
    if target.exists():
        raise FileExistsError(f"refusing to overwrite output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    (staging / "meta").mkdir()
    episodes_out: list[dict[str, Any]] = []
    episode_stats_out: list[dict[str, Any]] = []
    tasks_out: list[dict[str, Any]] = []
    task_ids: dict[str, int] = {}
    signal_chunks: dict[str, list[np.ndarray]] | None = None
    expected_signal_sources: dict[str, str] | None = None
    expected_features = None
    first_info = None
    frame_offset = 0
    try:
        for source in sources:
            info, signal_sources = validate_source(source, expected_features)
            if (info.get("robot_type") != dataset_robot(manifest["dataset_version"]) or info.get("fps") != 30
                    or set(info.get("splits", {})) != {"train"}):
                raise ValueError("Expected a separate 30 FPS training export matching the selection")
            if expected_signal_sources is not None and signal_sources != expected_signal_sources:
                raise ValueError(f"signal schema differs from the first dataset: {source}")
            expected_signal_sources = signal_sources
            if signal_chunks is None:
                signal_chunks = {key: [] for key in signal_sources}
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
            source_stats = {
                int(row["episode_index"]): row
                for row in read_jsonl(source / "meta/episodes_stats.jsonl")
            }
            for old_episode, selection in sorted(selected.items()):
                source_row = source_episodes[old_episode]
                if source_row["length"] != selection["length"] or source_row["tasks"] != [selection["prompt"]]:
                    raise ValueError(f"Selection metadata differs for episode {old_episode}")
                new_episode = len(episodes_out)
                new_chunk = new_episode // 1000
                parquet = payload(source, info, old_episode)
                if trajectory_digest(parquet, selection["length"], info["robot_type"]) != selection["trajectory_sha256"]:
                    raise ValueError(f"Selection trajectory differs for episode {old_episode}")
                table = pq.read_table(parquet)
                rows = table.num_rows
                old_tasks = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
                new_tasks = np.asarray(
                    [
                        task_ids.setdefault(source_tasks[int(value)], len(task_ids))
                        for value in old_tasks
                    ],
                    dtype=np.int64,
                )
                for target_key, source_key in signal_sources.items():
                    if target_key != source_key:
                        if target_key in table.column_names:
                            table = replace_column(table, target_key, table[source_key].to_pylist())
                        else:
                            table = table.append_column(target_key, table[source_key])
                table = replace_column(
                    table, "episode_index", np.full(rows, new_episode)
                )
                table = replace_column(
                    table, "index", np.arange(frame_offset, frame_offset + rows)
                )
                table = replace_column(table, "task_index", new_tasks)
                data_dir = staging / f"data/chunk-{new_chunk:03d}"
                data_dir.mkdir(parents=True, exist_ok=True)
                # Source datasets produced by newer Hugging Face `datasets`
                # versions can embed a JSON feature descriptor using the
                # newer `List` feature name.  LingBot-VLA pins an older
                # LeRobot/datasets stack which infers the physical Arrow
                # schema correctly but rejects that optional descriptor
                # before reading any rows.  Drop only the file-level Arrow
                # metadata; the columns, Arrow types, and values are kept
                # unchanged and LeRobot's canonical schema remains in
                # meta/info.json.
                table = table.replace_schema_metadata(None)
                pq.write_table(
                    table,
                    data_dir / f"episode_{new_episode:06d}.parquet",
                    compression="zstd",
                )
                for key in signal_sources:
                    assert signal_chunks is not None
                    signal_chunks[key].append(
                        np.asarray(table[key].to_pylist(), dtype=np.float32)
                    )
                episode_row = dict(source_episodes[old_episode])
                episode_row["episode_index"] = new_episode
                episode_row["length"] = rows
                episode_row["source_episode_index"] = old_episode
                episode_row["source_id"] = selection["source_id"]
                episodes_out.append(episode_row)
                episode_stats_out.append(
                    update_episode_stats(source_stats[old_episode], table, new_episode)
                )
                for key in VIDEO_KEYS:
                    source_video = payload(source, info, old_episode, camera=key)
                    video_dir = staging / f"videos/chunk-{new_chunk:03d}/{key}"
                    video_dir.mkdir(parents=True, exist_ok=True)
                    target_video = video_dir / f"episode_{new_episode:06d}.mp4"
                    try:
                        os.link(source_video, target_video)
                    except OSError:
                        shutil.copy2(source_video, target_video)
                frame_offset += rows
        for task, task_index in sorted(task_ids.items(), key=lambda item: item[1]):
            tasks_out.append({"task_index": task_index, "task": task})
        info_out = dict(first_info or {})
        features_out = {
            key: value
            for key, value in info_out["features"].items()
            if value.get("dtype") != "video" or key in VIDEO_KEYS
        }
        assert expected_signal_sources is not None
        for target_key, source_key in expected_signal_sources.items():
            features_out[target_key] = dict(features_out[source_key])
        info_out.update(
            features=features_out,
            total_episodes=len(episodes_out),
            total_frames=frame_offset,
            total_tasks=len(tasks_out),
            total_videos=len(episodes_out) * len(VIDEO_KEYS),
            total_chunks=(len(episodes_out) + 999) // 1000,
            splits={"train": f"0:{len(episodes_out)}"},
        )
        write_json(staging / "meta/info.json", info_out)
        write_json(staging / "meta/modality.json", modality())
        assert signal_chunks is not None
        write_json(staging / "meta/stats.json", build_stats(signal_chunks))
        write_jsonl(staging / "meta/episodes.jsonl", episodes_out)
        write_jsonl(staging / "meta/episodes_stats.jsonl", episode_stats_out)
        write_jsonl(staging / "meta/tasks.jsonl", tasks_out)
        if frame_offset != manifest["selected_frames"]:
            raise ValueError("Converted frame count differs from the selection")
        digest = hashlib.sha256(manifest_bytes)
        for output_file in sorted(staging.rglob("*")):
            if output_file.is_file():
                digest.update(str(output_file.relative_to(staging)).encode() + b"\0")
                with output_file.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
        write_json(staging / "native_dataset.json", {
            "schema": "embodigrade-native-training-data/1",
            "model": "GR00T_N17",
            "dataset_path": ".",
            "dataset_id": "sha256:" + digest.hexdigest(),
            "selection_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "episodes": len(episodes_out),
            "frames": frame_offset,
        })
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging)
        raise
    return {
        "sources": len(sources),
        "episodes": len(episodes_out),
        "frames": frame_offset,
        "tasks": len(tasks_out),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    args = parser.parse_args()
    source = args.train_root.resolve(strict=True)
    output = args.output.absolute()
    result = merge([source], output, args.manifest)
    print(json.dumps({"output": str(output), **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
