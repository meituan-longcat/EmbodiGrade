#!/usr/bin/env python3
"""Compute Pi0 normalization statistics with its training transforms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from openpi.shared import normalize
from XPolicyLab.utils.process_data import get_robot_action_dim_info


def delta_mask(env_cfg_type: str) -> np.ndarray:
    robot_info = get_robot_action_dim_info(env_cfg_type)
    values: list[bool] = []
    for arm_dim, ee_dim in zip(robot_info["arm_dim"], robot_info["ee_dim"]):
        values.extend([True] * arm_dim)
        values.extend([False] * ee_dim)
    return np.asarray(values, dtype=bool)


def compute(dataset_root: Path, output: Path, asset_id: str, env_cfg_type: str) -> Path:
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    split = None
    if env_cfg_type == "dual_yam" or asset_id == "dual_yam":
        summary = json.loads(
            (dataset_root / "meta/conversion_summary.json").read_text(encoding="utf-8")
        )
        split = summary.get("split")
        if split != "train" or summary.get("env_cfg_type") != env_cfg_type:
            raise ValueError("Normalization requires the matching robot and converted train split")
        if asset_id != "dual_yam":
            raise ValueError("dual_yam normalization requires asset_id=dual_yam")
    version = info.get("codebase_version")
    if version == "v2.1":
        parquet_files = sorted(
            (dataset_root / "data").glob("chunk-*/episode_*.parquet")
        )
    elif version == "v3.0":
        parquet_files = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    else:
        raise ValueError(f"unsupported LeRobot codebase_version: {version!r}")
    if not parquet_files:
        raise FileNotFoundError(
            f"no LeRobot {version} parquet found under {dataset_root / 'data'}"
        )
    tables = [
        pq.read_table(path, columns=["observation.state", "action", "episode_index"])
        for path in parquet_files
    ]
    states = np.concatenate(
        [
            np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            for table in tables
        ]
    )
    actions = np.concatenate(
        [np.asarray(table["action"].to_pylist(), dtype=np.float32) for table in tables]
    )
    episode_indices = np.concatenate(
        [
            np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
            for table in tables
        ]
    )
    mask = delta_mask(env_cfg_type)
    if (
        states.shape != actions.shape
        or states.ndim != 2
        or states.shape[1] != len(mask)
        or episode_indices.shape != (states.shape[0],)
    ):
        raise ValueError(
            f"expected state/action shape [T,{len(mask)}] and episode_index [T], got "
            f"{states.shape}, {actions.shape}, and {episode_indices.shape}"
        )
    if len(states) != int(info["total_frames"]):
        raise ValueError(
            f"normalization covered {len(states)}/{info['total_frames']} frames"
        )

    action_horizon = 50
    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()
    boundaries = np.flatnonzero(episode_indices[1:] != episode_indices[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(episode_indices)]))
    seen: set[int] = set()
    for start, end in zip(starts, ends, strict=True):
        episode_index = int(episode_indices[start])
        if episode_index in seen:
            raise ValueError(
                f"episode {episode_index} is not contiguous in the converted dataset"
            )
        seen.add(episode_index)
        episode_states = states[start:end]
        episode_actions = actions[start:end]
        frame_indices = (
            np.arange(end - start)[:, None] + np.arange(action_horizon)[None, :]
        )
        action_windows = episode_actions[
            np.minimum(frame_indices, len(episode_actions) - 1)
        ].copy()
        action_windows[..., mask] -= episode_states[:, None, mask]
        state_stats.update(episode_states)
        action_stats.update(action_windows)

    destination = output / asset_id
    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite normalization assets: {destination}"
        )
    normalize.save(
        destination,
        {
            "state": state_stats.get_statistics(),
            "actions": action_stats.get_statistics(),
        },
    )
    (destination / "normalization_manifest.json").write_text(
        json.dumps({
            "dataset": str(dataset_root),
            "split": split,
            "env_cfg_type": env_cfg_type,
            "asset_id": asset_id,
            "frames": len(states),
            "action_horizon": action_horizon,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination / "norm_stats.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--env-cfg-type", default="arx_x5")
    args = parser.parse_args()
    path = compute(
        args.dataset.resolve(strict=True),
        args.output.absolute(),
        args.asset_id,
        args.env_cfg_type,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
