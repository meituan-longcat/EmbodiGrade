"""Native XR1 TRAIN-only normalization from the archived converter."""

import numpy as np


def statistics_from_trajectories(trajectories, action_length: int = 30):
    from scripts import process_data as native

    if action_length != 30:
        raise ValueError("native Xiaomi recipe requires action_length=30")
    parts = dict(native.ACTION_PARTS)
    columns = np.asarray([
        dim for name in native.STEP_GAUSSIAN_ACTION_PARTS
        for dim in range(parts[name].start, parts[name].stop)
    ], dtype=np.int64)
    q_columns = np.asarray([
        dim for name in native.QUANTILE_STATE_SLICES
        for dim in range(native.STATE_SLICES[name].start, native.STATE_SLICES[name].stop)
    ], dtype=np.int64)
    count = np.zeros((action_length, len(columns)), dtype=np.int64)
    summed = np.zeros_like(count, dtype=np.float64)
    sumsq = np.zeros_like(count, dtype=np.float64)
    states = []
    total_whole_frames = 0
    for traj in trajectories:
        actions = native.episode_action_deltas(traj, action_length)[:, :, columns]
        state = native.episode_state_matrix(traj, action_length)[:, q_columns]
        if actions.shape[0] != state.shape[0]:
            raise ValueError("action and state statistics frame counts disagree")
        if not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError("non-finite converted train values")
        if not len(actions):
            continue
        moving = np.abs(actions) >= native.MOTION_EPS
        selected = np.where(moving, actions, 0.0)
        count += moving.sum(axis=0)
        summed += selected.sum(axis=0)
        sumsq += np.square(selected).sum(axis=0)
        states.append(state)
        total_whole_frames += len(actions)
    if not total_whole_frames:
        raise ValueError("train split has no full 30-frame action horizon")

    mean = np.zeros((action_length, native.ACTION_DIM), dtype=np.float64)
    std = np.ones((action_length, native.ACTION_DIM), dtype=np.float64)
    valid = count >= native.MIN_MOTION_FRAMES
    m = np.zeros_like(summed)
    s = np.ones_like(summed)
    m[valid] = summed[valid] / count[valid]
    variance = np.zeros_like(summed)
    variance[valid] = np.maximum(sumsq[valid] / count[valid] - m[valid] ** 2, 0.0)
    s[valid] = np.maximum(np.sqrt(variance[valid]), native.MIN_STD)
    mean[:, columns] = m
    std[:, columns] = s
    for name in native.GRIPPER_ACTION_PARTS:
        mean[:, parts[name]] = native.GRIPPER_ACTION_MEAN
        std[:, parts[name]] = native.GRIPPER_ACTION_STD

    q01 = np.zeros((1, native.STATE_DIM), dtype=np.float64)
    q99 = np.zeros((1, native.STATE_DIM), dtype=np.float64)
    for name in native.GRIPPER_STATE_SLICES:
        q99[:, native.STATE_SLICES[name]] = native.GRIPPER_MAX
    all_states = np.concatenate(states, axis=0)
    q01[:, q_columns] = np.percentile(all_states, 1, axis=0)
    q99[:, q_columns] = np.percentile(all_states, 99, axis=0)
    degenerate = q99 <= q01
    q01[degenerate] = 0.0
    q99[degenerate] = 0.0
    return mean, std, q01, q99, {
        "whole_horizon_frames": total_whole_frames,
        "moving_columns_degraded": int((~valid).sum()),
    }
