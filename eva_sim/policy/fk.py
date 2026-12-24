"""Compute forward kinematics for both arms, left first.

Each arm contributes six joint angles in radians and one gripper value to
the (..., 14) input. The (..., 16) output gives each arm's position (xyz,
in meters) and orientation (wxyz) in its own base frame, followed by the
unchanged gripper value. Quaternions q and -q represent the same rotation.
"""

import numpy as np

# Each row gives a joint's origin (xyz, roll, pitch, yaw) and rotation axis for both arms.
# fmt: off
_YAM = np.array([
    [-2.49777947129965e-7, -9.17402363407408e-13, .0679999999995413, 0, 1.5708, 3.1415963267949, -1, 0, 0],
    [-.0455, -.0339, -.02, -1.7953e-16, 5.55112e-17, -3.14159, 3.58252e-15, 1, -3.2007e-16],
    [4.08431e-7, -.0688, .264, -2.99502e-14, -1.6015e-14, -3.14159, 4.54273e-15, 1, 1.04275e-14],
    [-.0600003, -.0688, -.244999, 2.95536e-14, 8.52374e-14, -2.10585e-14, 0, 1, 0],
    [-.0405003, .0338995, -.0739989, 2.73264e-14, -4.32956e-16, -8.32667e-17, 1, 0, 0],
    [.0404996, 2.39858e-7, -.0356, 8.83309e-16, -5.88588e-16, 7.69861e-14, 1.46014e-15, 2.40808e-14, -1],
]).reshape(6, 3, 3)
_ARX = np.array([
    [0, 0, .0605, 0, 0, 0, 0, 0, 1], [.02, 0, .04, 0, 0, 0, 0, 1, 0],
    [-.264, 0, 0, 3.1416, 0, 0, 0, 1, 0], [.245, 0, -.056, 0, 0, 0, 0, 1, 0],
    [.06775, .0005, -.0865, 0, 0, 0, 0, 0, 1], [.02895, 0, .0865, -3.1416, 0, 0, 1, 0, 0],
]).reshape(6, 3, 3)
# fmt: on


def _multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    return np.concatenate((scalar, aw * bv + bw * av + np.cross(av, bv)), axis=-1)


def _rotate(q, vector):
    cross = 2 * np.cross(q[..., 1:], vector)
    return vector + q[..., :1] * cross + np.cross(q[..., 1:], cross)


def _chain(arms, table):
    position, quat = np.zeros_like(arms[..., :3]), np.array([1.0, 0, 0, 0])
    half = table[:, 1, :, None] / 2
    q = np.concatenate((np.cos(half), np.sin(half) * np.eye(3)), -1)
    origin = _multiply(_multiply(q[:, 2], q[:, 1]), q[:, 0])
    for i, (xyz, _, axis) in enumerate(table):
        position += _rotate(quat, xyz)
        half = arms[..., i, None] / 2
        axis = axis / np.linalg.norm(axis)
        turn = np.concatenate((np.cos(half), np.sin(half) * axis), -1)
        quat = _multiply(_multiply(quat, origin[i]), turn)
    return position, quat


def dual_yam_tcp(qpos):
    arms = np.asarray(qpos, dtype=float).reshape(*np.shape(qpos)[:-1], 2, 7)
    p, q = _chain(arms, _YAM)
    p += _rotate(q, np.array([0, 0, -0.14593]))
    half = 3.141592654 / 2
    q = _multiply(q, np.array([np.cos(half), np.sin(half), 0, 0]))
    return np.concatenate((p, q, arms[..., 6:]), -1).reshape(*arms.shape[:-2], 16)


def arx_x5_link6(qpos):
    arms = np.asarray(qpos, dtype=float).reshape(*np.shape(qpos)[:-1], 2, 7)
    p, q = _chain(arms, _ARX)
    return np.concatenate((p, q, arms[..., 6:]), -1).reshape(*arms.shape[:-2], 16)
