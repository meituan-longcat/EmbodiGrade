"""One control interval in robot YAML part order: typed policy commands and their resolution.

Command.resolve supplies joint targets, planar base velocity when configured, and any direct wheel
targets to Env.advance. Command.from_wire decodes a policy reply.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class UnreachableEEFTarget(ValueError):
    """Newton IK could not solve a requested pose for the current robot state."""

    def __init__(self, reason):
        super().__init__(f"{reason.arm}: {reason.message}")
        self.reason = reason


class CommandType(StrEnum):
    QPOS = "qpos"
    EEF = "eef"
    MOBILE_QPOS = "mobile_qpos"
    MOBILE_EEF = "mobile_eef"

    def layout(self, robot):
        """(part, coordinate names) in policy array order."""
        if self.mobile and not robot.mobile_control:
            raise ValueError(f"{robot.id} has no controlled mobile base")
        layout = []
        for part in robot.parts:
            names = part.joints
            if part.kind == "base":
                if not self.mobile:
                    continue
                names = ("vx", "vy", "wz")
            elif part.kind == "arm" and self.cartesian:
                names = ("x", "y", "z", "qx", "qy", "qz", "qw")
            elif part.kind == "gripper":
                names = ("opening",)
            layout.append((part.name, names))
        if self.mobile and robot.drive_wheels:
            layout.append(("wheels", robot.drive_wheels))
        return tuple(layout)

    @property
    def cartesian(self):
        return self in (self.EEF, self.MOBILE_EEF)

    @property
    def mobile(self):
        return self in (self.MOBILE_QPOS, self.MOBILE_EEF)


@dataclass(frozen=True)
class Command:
    """Typed policy action. EEF poses are absolute world poses of the configured links."""

    type: CommandType
    values: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "type", CommandType(self.type))
        values = np.asarray(self.values)
        if values.ndim != 1 or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError("command values must be a flat array of finite numbers")
        object.__setattr__(self, "values", values.astype(np.float64))

    @classmethod
    def from_wire(cls, message):
        """Accept a MessagePack/JSON number array or the simulator's packed NumPy vector."""
        if not isinstance(message, dict) or "type" not in message or "values" not in message:
            raise ValueError("policy reply requires type and values")
        values = message["values"]
        if isinstance(values, dict) and values.get(b"__ndarray__") is True:
            dtype = np.dtype(values[b"dtype"])
            shape = values[b"shape"]
            if dtype.kind not in "iuf" or not isinstance(shape, (list, tuple)) or len(shape) != 1:
                raise ValueError("packed command must be a numeric vector")
            values = np.frombuffer(values[b"data"], dtype=dtype)
            if values.shape != tuple(shape):
                raise ValueError("packed command byte length differs from its shape")
        return cls(message["type"], values)

    def validate_width(self, robot):
        """Check the command width against the robot's configured parts."""
        size = sum(len(names) for _, names in self.type.layout(robot))
        if self.values.size != size:
            message = f"{robot.id} {self.type} expects {size} values, received {self.values.size}"
            base = robot.planar_base
            wheels = robot.wheels[1]
            if (
                self.type.mobile
                and base
                and robot.assembly_usd
                and wheels
                and self.values.size == size - base.action_dim + len(wheels)
            ):
                message += (
                    ". The base columns are [vx, vy, wz]. Run four-wheel policies or replay their "
                    "trajectories with 7188d1e7, or record new trajectories with planar commands."
                )
            raise ValueError(message)

    def resolve(self, env):
        """Validate and solve both arms against the same pre-step state."""
        robot = env.task.robot
        self.validate_width(robot)
        targets = []
        offset = 0
        for part in robot.parts:
            if part.kind == "base" and not self.type.mobile:
                targets.append(np.zeros(part.action_dim))
                continue
            pose = self.type.cartesian and part.kind == "arm"
            count = 7 if pose else part.action_dim
            value = self.values[offset : offset + count]
            offset += count
            if pose:
                result = env.solve_ik(part.name, value)
                if result.reason is not None:
                    raise UnreachableEEFTarget(result.reason)
                value = result.joint_positions
            targets.append(value)
        wheel_speeds = None
        if robot.drive_wheels:
            wheel_speeds = self.values[offset:] if self.type.mobile else np.zeros(len(robot.drive_wheels))
        return np.concatenate(targets), wheel_speeds
