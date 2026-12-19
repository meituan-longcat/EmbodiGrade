#!/usr/bin/env python3
"""Convert a selected Dual-YAM training view to InternVLA's native v3 layout."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from XPolicyLab.utils.dual_yam_split import read_split_episodes
from XPolicyLab.utils.process_data import get_robot_action_dim_info
from lerobot.datasets.v30 import convert_dataset_v21_to_v30
from merge_lerobot_v21 import merge
from monotonic_video_concat import concatenate_video_files_monotonic
from source_episode_map import expected_source_episodes, write_source_episodes
from v12_episode_metadata import NATIVE_EPISODE_FIELDS, project_staged_episode_metadata

REPO_ROOT = Path(__file__).resolve().parents[3]


def validate_and_annotate(
    staged: Path,
    final_output: Path,
    source_argument: Path,
    source: Path,
    selected_episode: int | None,
    merge_result: dict,
    source_stats: dict,
    env_cfg_type: str,
    split: str | None = None,
    domain: str | None = None,
) -> dict:
    """Validate a staged conversion before its atomic move into the dataset tree."""
    info_path = staged / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["robot_type"] = "unified_robot"
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    if split != "eval":
        external_stats = staged / "meta/stats_unified_robot.json"
        external_stats.write_text(
            json.dumps({"unified_robot": source_stats}, indent=2) + "\n",
            encoding="utf-8",
        )

    data_files = sorted(staged.glob("data/**/*.parquet"))
    if not data_files:
        raise ValueError(f"expected v3 data parquet, got {data_files}")
    tables = [pq.read_table(path) for path in data_files]
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    robot_info = get_robot_action_dim_info(env_cfg_type)
    action_dim = sum(robot_info["arm_dim"]) + sum(robot_info["ee_dim"])
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    expected_shape = (table.num_rows, action_dim)
    if state.shape != expected_shape or action.shape != expected_shape:
        raise ValueError(
            f"expected state/action {expected_shape}, got {state.shape}/{action.shape}"
        )
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("converted InternVLA state/action contains non-finite values")

    video_files = sorted(staged.glob("videos/**/*.mp4"))
    camera_names = {
        path.relative_to(staged / "videos").parts[0] for path in video_files
    }
    if len(video_files) < 3 or len(camera_names) < 3:
        raise ValueError(
            "expected at least one RGB video for each of the three cameras, "
            f"got {len(video_files)} files across {sorted(camera_names)}"
        )

    summary = {
        "source_argument": str(source_argument),
        "source_dataset": str(source),
        "output_dataset": str(final_output),
        "source_episode_index": selected_episode,
        "episodes_converted": merge_result["episodes"],
        "frames_converted": merge_result["frames"],
        "training_rows": table.num_rows,
        "codebase_version": info.get("codebase_version"),
        "robot_type": info.get("robot_type"),
        "env_cfg_type": env_cfg_type,
        "action_type": "joint",
        "action_mode": "abs",
        "action_dim": action_dim,
        "external_stats": (
            str(final_output / "meta/stats_delta_unified_robot.json")
            if split == "train"
            else None if split == "eval"
            else str(final_output / "meta/stats_unified_robot.json")
        ),
        "rgb_video_contract": True,
        "camera_video_count": len(video_files),
    }
    if split is not None:
        summary.update(split=split, domain=domain)
    (staged / "meta/conversion_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _rewrite_and_verify_merged_split(staged: Path, selected: list) -> None:
    """Assign task ids from episode prompts, never from reused source task_index."""
    episodes = [
        json.loads(line)
        for line in (staged / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    expected = [
        row
        for source in sorted({row.source_root for row in selected})
        for row in sorted(
            (item for item in selected if item.source_root == source),
            key=lambda item: item.episode_index,
        )
    ]
    if len(episodes) != len(expected):
        raise ValueError(f"merged episodes {len(episodes)} != split manifest {len(expected)}")
    task_ids: dict[str, int] = {}
    stats_path = staged / "meta/episodes_stats.jsonl"
    episode_stats = [
        json.loads(line) for line in stats_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(episode_stats) != len(expected):
        raise ValueError("merged per-episode statistics do not match split manifest")
    for index, (episode, row) in enumerate(zip(episodes, expected, strict=True)):
        if (int(episode["episode_index"]) != index or int(episode["length"]) != row.length
                or episode.get("tasks") != [row.prompt]):
            raise ValueError(f"merged episode {index} disagrees with split manifest")
        task_index = task_ids.setdefault(row.prompt, len(task_ids))
        parquet = staged / f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet"
        table = pq.read_table(parquet)
        field_index = table.schema.get_field_index("task_index")
        if field_index < 0 or table.num_rows != row.length:
            raise ValueError(f"merged Parquet frame count/task column mismatch at episode {index}")
        field = table.schema.field(field_index)
        table = table.set_column(
            field_index, field,
            pa.array([task_index] * table.num_rows, type=field.type),
        )
        temporary = parquet.with_suffix(".prompt.parquet")
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, parquet)
        if int(episode_stats[index]["episode_index"]) != index:
            raise ValueError(f"merged episode stats index mismatch at episode {index}")
        episode_stats[index]["stats"]["task_index"] = {
            "min": [task_index], "max": [task_index],
            "mean": [float(task_index)], "std": [0.0],
            "count": [row.length],
        }
    info_path = staged / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_tasks"] = len(task_ids)
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (staged / "meta/tasks.jsonl").write_text(
        "".join(
            json.dumps({"task_index": task_id, "task": prompt}, ensure_ascii=False) + "\n"
            for prompt, task_id in task_ids.items()
        ),
        encoding="utf-8",
    )
    stats_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episode_stats),
        encoding="utf-8",
    )


def _compute_train_delta_stats(staged: Path, env_cfg_type: str) -> None:
    """Run InternVLA's native delta-stat algorithm on this train split only."""
    stats_path = staged / "meta/stats_delta_unified_robot.json"
    script = REPO_ROOT / "policy/InternVLA_A1_5/internvla_a1_5/util_scripts/compute_norm_stats_single.py"
    subprocess.run(
        [
            sys.executable, str(script), "--action_mode", "delta",
            "--chunk_size", "50", "--repo_id", staged.name,
            "--root", str(staged), "--output_path", str(stats_path),
        ],
        check=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    robot_info = get_robot_action_dim_info(env_cfg_type)
    action_dim = sum(robot_info["arm_dim"]) + sum(robot_info["ee_dim"])
    for key in ("observation.state", "action"):
        value = stats.get(key, {})
        if len(value.get("mean", [])) != action_dim or int(value.get("count", [0])[0]) <= 0:
            raise ValueError(f"invalid train-only delta statistics for {key}: {stats_path}")



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection_view", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.selection_view.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite converted dataset: {output}")
    selected = read_split_episodes(source, "train")
    sources = sorted({row.source_root for row in selected})
    domain = selected[0].domain
    robot = "arx_x5" if domain == "real_robot" else "dual_yam"
    with tempfile.TemporaryDirectory(prefix=".internvla-native-", dir=output.parent) as temporary:
        staging = Path(temporary) / "episode_v21"
        converted = staging.with_name("episode_v30")
        result = merge(sources, staging, reencode_videos=False)
        source_stats = json.loads((staging / "meta/stats.json").read_text(encoding="utf-8"))
        _rewrite_and_verify_merged_split(staging, selected)
        project_staged_episode_metadata(staging)
        with patch.object(
            convert_dataset_v21_to_v30, "concatenate_video_files", concatenate_video_files_monotonic
        ):
            convert_dataset_v21_to_v30.convert_dataset(
                repo_id=staging.name,
                root=staging.parent,
                push_to_hub=False,
            )
        if not converted.is_dir():
            raise FileNotFoundError(f"Native v3 conversion did not produce {converted}")
        lineage = expected_source_episodes(selected, source / "train.episodes.jsonl")
        write_source_episodes(converted, lineage)
        summary = validate_and_annotate(
            converted, output, source, source, None, result, source_stats,
            robot, split="train", domain=domain,
        )
        _compute_train_delta_stats(converted, robot)
        summary["native_episode_metadata_fields"] = list(NATIVE_EPISODE_FIELDS)
        summary["source_episodes"] = str(output / "meta/source_episodes.jsonl")
        (converted / "meta/conversion_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        converted.rename(output)


if __name__ == "__main__":
    main()
