"""Body-frame planar waypoints and position tracking through the robot's native drives."""

from math import ceil

import numpy as np
from ruckig import InputParameter, Ruckig, Synchronization, Trajectory
from scipy.spatial.transform import Rotation

from sim.utils.geometry import column_matrices

# Recovering acceleration and jerk by differencing integrated positions amplifies
# round-off at cruise and on the exact acceleration/jerk bounds.
DERIVATIVE_RTOL = 1e-8


class PlanarMotion:
    """Track increments in metres and radians, keeping the native velocity timeline replayable."""

    def __init__(self, env, deltas):
        self.env = env
        self.dt = env.physics.control_dt
        self.controller = env.physics.whole_body
        self.limits = np.asarray(env.task.robot.max_vel)
        self.jerk = getattr(env.task.robot.controller, "base_jerk", None)
        start = env.robot_base_pose()
        self.start = start[:2].copy()
        self.axes = column_matrices([start])[0, :2, :2]
        self.previous_axes = self.axes
        self.angle = 0.0
        poses = planar_poses(deltas)
        poses[:, :2] = poses[:, :2] @ self.axes.T
        self.poses = poses
        # The drives track world axes. Estimate waypoint derivatives at the end of each
        # control interval, including a stationary waypoint on either side of the path.
        velocity = np.diff(poses, axis=0, prepend=np.zeros((1, 3)), append=poses[-1:]) / self.dt
        acceleration = np.diff(velocity, axis=0) / self.dt
        self.feedforward = (velocity[:-1] + velocity[1:]) / 2
        self.input = InputParameter(3)
        self.input.synchronization = Synchronization.No
        self.input.max_velocity = self.limits
        self.input.max_acceleration = [env.task.robot.base_acceleration] * 3
        self.generator = Ruckig(3, self.dt)
        self.trajectory = Trajectory(3)
        # A hand-written step can be farther than the robot can travel in one interval.
        # In that case follow the position setpoints with online trajectory generation.
        self.timed = _within_limits(velocity, self.limits) and _within_limits(
            acceleration, self.input.max_acceleration
        )
        if self.jerk is not None:
            self.input.max_jerk = [self.jerk] * 3
            jerk = np.diff(acceleration, axis=0, prepend=np.zeros((1, 3)), append=np.zeros((1, 3))) / self.dt
            self.timed = self.timed and _within_limits(jerk, self.jerk)
            self.feedforward += acceleration * np.abs(acceleration) / (2 * self.jerk)

    def displacement(self):
        """Read actual travel in call-start axes, preserving complete turns."""
        travel = self._measure()
        travel[:2] = self.axes.T @ travel[:2]
        return travel

    def command(self, index):
        """Return native local velocity for one row, or continue to the endpoint while settling."""
        position = self._measure()
        target = self.poses[index]
        error = target - position
        if index >= 0 and self.timed:
            previous = self.poses[index - 1] if index else np.zeros(3)
            # Correct accumulated tracking error over the base's acceleration ramp.
            if self.jerk is None:
                velocity = error / self.dt
            else:
                gain = np.asarray(self.input.max_acceleration) / self.limits
                velocity = self.feedforward[index] + gain * (previous - position)
        elif np.linalg.norm(error[:2]) < 0.0005 and abs(error[2]) < 0.0005:
            return np.zeros(3)
        else:
            velocity = self._approach(error)
        velocity[:2] = self.previous_axes.T @ velocity[:2]
        if index >= 0 and self.timed:
            # A native command remains in the turning chassis frame for the
            # entire interval. Resolve it at the midpoint of that turn.
            angle = (target[2] - previous[2]) / 2
            c, s = np.cos(angle), np.sin(angle)
            x, y = velocity[:2]
            velocity[:2] = [c * x + s * y, -s * x + c * y]
        return velocity

    def _measure(self):
        pose = self.env.robot_base_pose()
        axes = column_matrices([pose])[0, :2, :2]
        turn = self.previous_axes.T @ axes
        self.angle += np.arctan2(turn[1, 0], turn[0, 0])
        self.previous_axes = axes
        return np.r_[pose[:2] - self.start, self.angle]

    def _approach(self, error):
        """Compute a braking trajectory from the current drive reference to a stationary target."""
        inputs = self.input
        inputs.target_position = error
        if self.jerk is not None and self.controller.initialized:
            axes = self.controller.base
            inputs.current_velocity = np.asarray(self.controller.reference.current_velocity)[axes]
            inputs.current_acceleration = np.asarray(self.controller.reference.current_acceleration)[axes]
        else:
            velocity = self.env.joint_qd[list(self.env.physics.base_binding.dofs)]
            inputs.current_velocity = velocity
            if self.jerk is None:
                # Direct drives hold a velocity sample over the whole interval.
                # Start the next profile at the previous interval's midpoint.
                inputs.target_position = error + velocity * (self.dt / 2)
        self.generator.calculate(inputs, self.trajectory)
        _, speed, acceleration = self.trajectory.at_time(min(self.dt, self.trajectory.duration))
        if self.jerk is None:
            # When an axis can finish within this tick, its final speed is zero.
            # Use the displacement over the whole tick to reach the endpoint.
            finished = np.asarray(self.trajectory.independent_min_durations) <= self.dt
            return np.where(finished, error / self.dt, speed)
        # Under constant opposing jerk, acceleration a takes |a|/j seconds to reach
        # zero. Its remaining velocity change is the triangle a |a| / (2j).
        a = np.asarray(acceleration)
        return np.asarray(speed) + a * np.abs(a) / (2 * self.jerk)


def planar_pose(matrix):
    """Extract x, y (m) and yaw (rad) from a homogeneous transform."""
    return np.array([matrix[0, 3], matrix[1, 3], np.arctan2(matrix[1, 0], matrix[0, 0])])


def planar_matrices(poses):
    """Convert rows of planar x, y (m) and yaw (rad) to homogeneous transforms."""
    poses = np.asarray(poses, dtype=float).reshape(-1, 3)
    matrices = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    matrices[:, :2, 3] = poses[:, :2]
    matrices[:, :3, :3] = Rotation.from_euler("z", poses[:, 2:3]).as_matrix()
    return matrices


def planar_poses(deltas):
    """Compose body-frame deltas (m, m, rad) in order, relative to the initial base."""
    deltas = np.asarray(deltas, dtype=float)
    poses = deltas.copy()
    poses[:, 2] = np.cumsum(deltas[:, 2])
    yaw = poses[:-1, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = deltas[1:, :2].T
    poses[1:, :2] = np.column_stack((c * x - s * y, s * x + c * y))
    poses[:, :2] = np.cumsum(poses[:, :2], axis=0)
    return poses


def planar_deltas(poses):
    """Express successive planar waypoints (m, m, rad) in the previous waypoint's axes."""
    poses = np.asarray(poses, dtype=float)
    deltas = np.diff(poses, axis=0, prepend=np.zeros((1, 3)))
    yaw = poses[:-1, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = deltas[1:, :2].T
    deltas[1:, :2] = np.column_stack((c * x + s * y, -s * x + c * y))
    return deltas


def base_path(robot, delta, dt, *, min_steps, max_steps, speed_scale=1.0):
    """Time a straight local displacement (m, m, rad) at the robot's drive limits."""
    linear = np.linalg.norm(delta[:2])
    turn = abs(delta[2])
    length = max(linear, turn)
    if not length:
        return np.zeros((min_steps, 3))
    # One scalar profile keeps translation and rotation in phase, including when
    # the arm trajectory or a requested speed scale requires a longer move.
    speed = robot.max_vel
    cruise = max(linear / min(speed[:2]), turn / speed[2])
    if cruise > max_steps * dt * speed_scale:
        raise ValueError("Base path exceeds the step budget.")
    inputs = InputParameter(1)
    inputs.target_position = [length]
    inputs.max_velocity = [length / cruise]
    inputs.max_acceleration = [robot.base_acceleration]
    inputs.max_jerk = [getattr(robot.controller, "base_jerk", np.inf)]
    trajectory = Trajectory(1)
    Ruckig(1).calculate(inputs, trajectory)
    count = max(min_steps, ceil(trajectory.duration / (dt * speed_scale)))
    if count > max_steps:
        raise ValueError("Base path exceeds the step budget.")
    times = np.linspace(0, trajectory.duration, count + 1)[1:]
    distance = np.array([trajectory.at_time(t)[0][0] for t in times])
    return planar_deltas((distance / length)[:, None] * delta)


def _within_limits(values, limits):
    return bool(np.all(np.abs(values) <= np.asarray(limits) * (1 + DERIVATIVE_RTOL)))
