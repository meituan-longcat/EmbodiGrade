"""Explicit Dual-YAM observation/command EEF contract (opt-in only).

HDF5 EEF is xyz + quaternion wxyz + gripper per arm. Observation and command
have the same timestamp; future commands are expressed relative to the measured
observation wrist, using the native Hy pose representation and transform.
"""
import numpy as np
from hy_vla.utils.transform_utils import (
    convert_PosQuat2PosRotationMatrix_batch,
    convert_frame_robo_to_umi,
    dual_arm_poses_to_relative,
)


def read_eef(group, umi_coord_frame=True, umi_gripper_space=False):
    result = np.concatenate([
        group["left_ee_poses"][:], group["left_ee_joint_states"][:],
        group["right_ee_poses"][:], group["right_ee_joint_states"][:],
    ], axis=1).astype(np.float32)
    if result.ndim != 2 or result.shape[1] != 16 or not np.isfinite(result).all():
        raise ValueError("Invalid measured or commanded EEF signal")
    for quat in (slice(3, 7), slice(11, 15)):
        if np.any(np.linalg.norm(result[:, quat], axis=1) < 1e-8):
            raise ValueError("Invalid zero-norm EEF quaternion")
    result[:, [3, 4, 5, 6]] = result[:, [4, 5, 6, 3]]
    result[:, [11, 12, 13, 14]] = result[:, [12, 13, 14, 11]]
    if umi_coord_frame:
        result = convert_frame_robo_to_umi(result, convert_gripper=umi_gripper_space)
    return result


def command_targets(state, commands, step, chunk_size, stride=1):
    if state.shape != commands.shape:
        raise ValueError("Observation and command EEF timelines must match")
    indices = np.minimum(step + np.arange(chunk_size) * stride, len(commands) - 1)
    chunk = commands[indices]
    # The prepended measured observation establishes the native wrist frame.
    relative = dual_arm_poses_to_relative(np.concatenate([state[step:step+1], chunk]))[1:]
    absolute = convert_PosQuat2PosRotationMatrix_batch(chunk, quat_order="xyzw")
    return relative, absolute


def all_command_targets(state, commands, chunk_size, stride=1):
    """Vectorized statistics path, numerically equivalent to command_targets."""
    from scipy.spatial.transform import Rotation
    if state.shape != commands.shape:
        raise ValueError("Observation and command EEF timelines must match")
    count = len(state)
    indices = np.minimum(np.arange(count)[:, None] + np.arange(chunk_size)[None, :] * stride, count - 1)
    chunk = commands[indices]
    relative_arms = []
    for offset in (0, 8):
        observed_rotation = Rotation.from_quat(state[:, offset+3:offset+7]).as_matrix()
        command_rotation = Rotation.from_quat(chunk[:, :, offset+3:offset+7].reshape(-1, 4)).as_matrix().reshape(count, chunk_size, 3, 3)
        inverse = observed_rotation.transpose(0, 2, 1)
        translation = np.einsum("tij,tkj->tki", inverse, chunk[:, :, offset:offset+3] - state[:, None, offset:offset+3])
        rotation = np.einsum("tij,tkjl->tkil", inverse, command_rotation)[:, :, :2, :].reshape(count, chunk_size, 6)
        relative_arms.append(np.concatenate([translation, rotation, chunk[:, :, offset+7:offset+8]], axis=-1))
    relative = np.concatenate(relative_arms, axis=-1).astype(np.float32)
    absolute = convert_PosQuat2PosRotationMatrix_batch(chunk.reshape(-1, 16), quat_order="xyzw").reshape(count, chunk_size, 20)
    return relative, absolute
