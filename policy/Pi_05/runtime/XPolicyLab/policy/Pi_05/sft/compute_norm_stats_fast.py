#!/usr/bin/env python3
"""Compute native Pi05 state/action statistics without per-row Arrow selects.

The reference OpenPI script asks LeRobot for a 50-step action horizon for every
frame.  On a large local LeRobot tree that becomes millions of tiny Arrow
``select`` calls.  This implementation reads one episode parquet at a time,
constructs the same clamped horizon with NumPy, and feeds the unchanged
``RunningStats`` implementation in native global-batch order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from openpi.shared import normalize
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from XPolicyLab.utils.process_data import get_robot_action_dim_info


def joint_mask(env_cfg_type: str) -> np.ndarray:
    dimensions = get_robot_action_dim_info(env_cfg_type)
    mask = [
        value
        for arm_dim, ee_dim in zip(dimensions["arm_dim"], dimensions["ee_dim"], strict=True)
        for value in ([True] * arm_dim + [False] * ee_dim)
    ]
    result = np.asarray(mask, dtype=bool)
    if result.shape != (14,):
        raise ValueError(f"Pi_05 requires a 14D joint action space, got {result.shape}")
    return result


def _array(table: pq.Table, key: str) -> np.ndarray:
    """Load a fixed-size-list Arrow column as a float32 matrix."""
    values = np.asarray(table[key].to_pylist(), dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 14:
        raise ValueError(f"{key} must be a [N,14] numeric column, got {values.shape}")
    return values


def _episode_paths(dataset: Path) -> list[Path]:
    paths = sorted((dataset / "data").glob("chunk-*/episode_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no episode parquet files below {dataset / 'data'}")
    return paths


def _batches(
    paths: list[Path], batch_size: int, action_horizon: int,
    mask: np.ndarray, include_tail: bool,
):
    pending_state: list[np.ndarray] = []
    pending_actions: list[np.ndarray] = []
    pending_count = 0
    for path in paths:
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = _array(table, "observation.state")
        action = _array(table, "action")
        length = len(state)
        if len(action) != length:
            raise ValueError(f"state/action length mismatch in {path}: {length}/{len(action)}")
        start = 0
        while start < length:
            take = min(batch_size - pending_count, length - start)
            stop = start + take
            local = np.arange(start, stop, dtype=np.int64)
            horizon_indices = np.minimum(
                local[:, None] + np.arange(action_horizon, dtype=np.int64)[None, :],
                length - 1,
            )
            action_horizon_values = action[horizon_indices]
            action_horizon_values[..., mask] -= state[local][:, None, mask]
            pending_state.append(state[local])
            pending_actions.append(action_horizon_values)
            pending_count += stop - start
            start = stop
            if pending_count == batch_size:
                yield np.concatenate(pending_state, axis=0), np.concatenate(pending_actions, axis=0)
                pending_state.clear()
                pending_actions.clear()
                pending_count = 0
    if pending_count and include_tail:
        yield np.concatenate(pending_state, axis=0), np.concatenate(pending_actions, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--env-cfg-type", default="arx_x5")
    parser.add_argument("--asset-id", default="arx_x5_sim")
    parser.add_argument("--include-tail", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.action_horizon <= 0:
        raise ValueError("batch size and action horizon must be positive")

    dataset = args.dataset.resolve(strict=True)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    split = None
    if args.env_cfg_type == "dual_yam" or args.asset_id == "dual_yam":
        summary = json.loads((dataset / "meta/conversion_summary.json").read_text(encoding="utf-8"))
        split = summary.get("split")
        if split != "train" or summary.get("env_cfg_type") != args.env_cfg_type:
            raise ValueError("Normalization requires the matching robot and converted train split")
        if not args.include_tail or args.asset_id != "dual_yam":
            raise ValueError("dual_yam normalization requires --include-tail --asset-id dual_yam")
    paths = _episode_paths(dataset)
    mask = joint_mask(args.env_cfg_type)
    output = args.output_dir.resolve()
    asset_path = output / args.asset_id
    if asset_path.exists():
        raise FileExistsError(f"refusing to overwrite normalization assets: {asset_path}")
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    batches = 0
    samples = 0
    for state, actions in _batches(
        paths, args.batch_size, args.action_horizon, mask, args.include_tail
    ):
        stats["state"].update(state)
        stats["actions"].update(actions)
        batches += 1
        samples += len(state)
        if batches % 100 == 0:
            print(f"[Pi_05][fast_norm] batches={batches} samples={samples}", flush=True)

    if args.include_tail and samples != int(info["total_frames"]):
        raise ValueError(f"normalization covered {samples}/{info['total_frames']} frames")

    payload = {key: value.get_statistics() for key, value in stats.items()}
    output.mkdir(parents=True, exist_ok=True)
    normalize.save(asset_path, payload)
    (asset_path / "normalization_manifest.json").write_text(json.dumps({
        "dataset": str(dataset),
        "split": split,
        "env_cfg_type": args.env_cfg_type,
        "asset_id": args.asset_id,
        "frames": samples,
        "include_tail": args.include_tail,
        "action_horizon": args.action_horizon,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "batches": batches,
        "samples": samples,
        "env_cfg_type": args.env_cfg_type,
        "asset_id": args.asset_id,
        "include_tail": args.include_tail,
        "output": str(asset_path),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
