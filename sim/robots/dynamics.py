"""Jerk-limited references and inertia feedforward for Newton drives.

"whole_body" provides coupled inertia and damping feedforward. "arm_reference" uses the same trajectory
generator with the configured position and velocity gains on the arms.
"""

from dataclasses import dataclass, replace

import newton
import numpy as np
import warp as wp
from ruckig import (
    ControlInterface,
    InputParameter,
    OutputParameter,
    Result,
    Ruckig,
    RuckigError,
    Synchronization,
)

_REFERENCE_FIELDS = (
    "current_position",
    "current_velocity",
    "current_acceleration",
    "target_position",
    "target_velocity",
    "enabled",
)


@dataclass(frozen=True)
class WholeBodySettings:
    response_hz: float
    damping_ratio: float
    max_acceleration: float
    max_jerk: float
    base_jerk: float
    preserve_drive_gains: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.preserve_drive_gains, tuple) or not all(
            isinstance(name, str) for name in self.preserve_drive_gains
        ):
            raise ValueError("preserve_drive_gains must be a list of part names")
        for name, value in vars(self).items():
            if name == "preserve_drive_gains":
                continue
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"whole_body controller requires a positive finite {name}")


@dataclass(frozen=True)
class ArmReferenceSettings:
    """Jerk-limited position and velocity reference for arm drives."""

    max_acceleration: float
    max_jerk: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"arm_reference controller requires a positive finite {name}")


@dataclass(frozen=True)
class _ControllerState:
    initialized: bool
    moving: bool
    inertia: np.ndarray
    reference: tuple
    trajectory_start: tuple
    trajectory_steps: int

    def to_dict(self) -> dict:
        return {
            "initialized": bool(self.initialized),
            "moving": bool(self.moving),
            "inertia": self.inertia.copy(),
            "reference": [list(row) for row in self.reference],
            "trajectory_start": [list(row) for row in self.trajectory_start],
            "trajectory_steps": int(self.trajectory_steps),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "_ControllerState":
        return cls(
            initialized=bool(data["initialized"]),
            moving=bool(data["moving"]),
            inertia=np.array(data["inertia"], copy=True),
            reference=tuple(tuple(row) for row in data["reference"]),
            trajectory_start=tuple(tuple(row) for row in data["trajectory_start"]),
            trajectory_steps=int(data["trajectory_steps"]),
        )


class WholeBodyController:
    """Advance jerk-limited references and optionally compensate coupled inertia."""

    def __init__(self, model, robot, bindings, dt, control_dt):
        config = robot.controller
        self.max_step = None
        self.arm_reference = config is None or isinstance(config, ArmReferenceSettings)
        if self.arm_reference and not robot.arms:
            raise ValueError("arm_reference requires at least one arm")
        if not self.arm_reference and robot.drive_wheels:
            raise ValueError("whole_body expects joint drives or a planar velocity base")
        parts = robot.arms if self.arm_reference else robot.parts
        self.coords = np.array([q for p in parts for q in bindings[p.name].coordinates])
        self.dofs = np.array([d for p in parts for d in bindings[p.name].dofs])
        self.base = np.array([p.kind == "base" for p in parts for _ in p.joints])
        self.generator = Ruckig(len(self.dofs), dt)
        self.reference = InputParameter(len(self.dofs))
        self.output = OutputParameter(len(self.dofs))
        self.reference.per_dof_control_interface = [
            ControlInterface.Velocity if base else ControlInterface.Position for base in self.base
        ]
        # Ruckig exposes mutable enum views. Retain the configured values outside the input.
        self._synchronization = tuple(
            Synchronization.No if base else Synchronization.Phase for base in self.base
        )
        self.reference.per_dof_synchronization = self._synchronization
        velocity = model.joint_velocity_limit.numpy()[self.dofs]
        if config is None:
            # Pass timed joint_pd samples through. Replan discontinuities from the measured state.
            self.max_step = velocity * control_dt
            self.arm_sizes = np.array([len(p.joints) for p in parts])
            self.arm_starts = np.cumsum(self.arm_sizes) - self.arm_sizes
            velocity = velocity * np.repeat([p.contact_speed_fraction for p in parts], self.arm_sizes)
            acceleration = np.repeat([p.acceleration for p in parts], self.arm_sizes)
            self.reference.max_jerk = np.repeat([p.jerk for p in parts], self.arm_sizes)
        else:
            acceleration = np.full(len(self.dofs), config.max_acceleration, dtype=float)
            base_jerk = config.max_jerk if self.arm_reference else config.base_jerk
            self.reference.max_jerk = np.where(self.base, base_jerk, config.max_jerk)
        self.reference.max_velocity = velocity
        self.model = model
        starts = model.joint_qd_start.numpy()[model.articulation_start.numpy()]
        articulation = np.searchsorted(starts, self.dofs, side="right") - 1
        self.blocks = []
        for index in np.unique(articulation):
            rows = np.flatnonzero(articulation == index)
            local = self.dofs[rows] - starts[index]
            self.blocks.append((int(index), np.ix_(rows, rows), np.ix_(local, local)))
        self.mask = wp.array(np.isin(np.arange(model.articulation_count), articulation), device=model.device)
        self.mass_buffer = None
        self.inertia = np.zeros((len(self.dofs), len(self.dofs)))
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        self.update_inertia(state)
        diagonal = self.inertia.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("whole_body requires positive inertia on every controlled axis")
        kp = model.joint_target_ke.numpy()
        kd = model.joint_target_kd.numpy()
        if self.arm_reference:
            self.kp, self.kd = kp[self.dofs], kd[self.dofs]
            self.passive_damping = np.zeros_like(self.kd)
        else:
            frequency = 2 * np.pi * config.response_hz
            self.kp = np.minimum(kp[self.dofs], diagonal * frequency**2)
            self.kd = np.where(
                self.base, kd[self.dofs], 2 * config.damping_ratio * np.sqrt(self.kp * diagonal)
            )
            unknown = set(config.preserve_drive_gains) - {p.name for p in parts}
            if unknown:
                raise ValueError(f"unknown controller parts: {sorted(unknown)}")
            preserve = np.array([p.name in config.preserve_drive_gains for p in parts for _ in p.joints])
            self.kp[preserve], self.kd[preserve] = kp[self.dofs[preserve]], kd[self.dofs[preserve]]
        if np.any(self.kp[~self.base] <= 0) or np.any(self.kd[self.base] <= 0):
            raise ValueError("whole_body requires active position and velocity drives")
        if not self.arm_reference:
            kp[self.dofs], kd[self.dofs] = self.kp, self.kd
            model.joint_target_ke.assign(kp)
            model.joint_target_kd.assign(kd)
            self.passive_damping = model.joint_damping.numpy()[self.dofs]
        effort = model.joint_effort_limit.numpy()[self.dofs]
        if self.base.any():
            acceleration[self.base] = robot.base_acceleration
        self.reference.max_acceleration = np.minimum(acceleration, effort / diagonal)
        if self.arm_reference:
            self.inertia.fill(0)
        self.restart()

    def restart(self, target=None):
        self.generator.reset()
        if target is not None and self.max_step is not None:
            self.reference.target_position = target[self.coords]
        self.relaxed_updates = 0
        self.initialized = False
        self.moving = False
        self._trajectory_start = ()
        self._trajectory_steps = 0

    def snapshot(self):
        """Store the reference and the inputs that generated the active Ruckig trajectory."""
        return _ControllerState(
            self.initialized,
            self.moving,
            self.inertia.copy(),
            self._reference_values(),
            self._trajectory_start,
            self._trajectory_steps,
        )

    def restore_snapshot(self, state):
        """Reconstruct Ruckig's native trajectory cache from its original input."""
        self.restart()
        self._restore_trajectory(state.trajectory_start, state.trajectory_steps)
        self._set_reference_values(state.reference)
        self.initialized, self.moving = state.initialized, state.moving
        self.inertia[:] = state.inertia
        self._trajectory_start = state.trajectory_start
        self._trajectory_steps = state.trajectory_steps

    def set_goal(self, target, state):
        position = target[self.coords].copy()
        position[self.base] = 0  # ignored by Ruckig's velocity interface
        if self.max_step is not None:
            # A jump on one arm must not release a loaded drive or retime the other arm.
            jump = np.abs(position - self.reference.target_position) > self.max_step
            self.initialized = self.moving
            if not self.moving and not jump.any():
                self.reference.target_position = position
                return
            if jump.any():
                active = np.asarray(self.reference.enabled) & self.moving
                start = np.repeat(np.logical_or.reduceat(jump, self.arm_starts), self.arm_sizes) & ~active
                if start.any():
                    self.reference.enabled = active | start
                    if self.moving:
                        self._start_axes(state, start)
        if not self.initialized:
            self._start_axes(state, slice(None))
            self.initialized = True
            self.moving = True
        if not np.array_equal(position, self.reference.target_position):
            self.reference.target_position = position
            self.moving = True
        if not self.arm_reference and (self.moving or np.any(self.reference.current_velocity)):
            self.update_inertia(state)

    def advance(self, position_target, velocity_target, base_velocity):
        if base_velocity is not None:
            goal = np.asarray(self.reference.target_velocity)
            if not np.array_equal(goal[self.base], base_velocity):
                goal[self.base] = base_velocity
                self.reference.target_velocity = goal
                self.moving = True
        if not self.moving:
            return
        try:
            result = self._update()
        except RuckigError as error:
            if not self._trajectory_steps or not self.base.any():
                raise
            result = self._retarget_base(error)
        else:
            if self.output.new_calculation:
                self._trajectory_start = self._reference_values()
                self._trajectory_steps = 0
            self.output.pass_to_input(self.reference)
        self._trajectory_steps += 1
        position = np.asarray(self.reference.current_position)
        velocity = np.asarray(self.reference.current_velocity)
        acceleration = np.asarray(self.reference.current_acceleration)
        feedforward = self.inertia @ acceleration + self.passive_damping * velocity
        # Encode the reference and feedforward in each native effort-limited actuator.
        joints = ~self.base & self.reference.enabled
        position_target[self.coords[joints]] = (
            position[joints] + (self.kd[joints] * velocity[joints] + feedforward[joints]) / self.kp[joints]
        )
        velocity_target[self.dofs[self.base]] = (
            velocity[self.base] + feedforward[self.base] / self.kd[self.base]
        )
        self.moving = result == Result.Working

    def update_inertia(self, state):
        self.mass_buffer = newton.eval_mass_matrix(self.model, state, H=self.mass_buffer, mask=self.mask)
        for index, rows, local in self.blocks:
            self.inertia[rows] = self.mass_buffer[index].numpy()[local]

    def _start_axes(self, state, axes):
        for name, values in (
            ("current_position", state.joint_q.numpy()[self.coords]),
            ("current_velocity", state.joint_qd.numpy()[self.dofs]),
            ("current_acceleration", np.zeros(len(self.dofs))),
        ):
            current = np.asarray(getattr(self.reference, name))
            current[axes] = values[axes]
            setattr(self.reference, name, current)

    def _restore_trajectory(self, start, steps):
        self.output = OutputParameter(len(self.dofs))
        if steps:
            self._set_reference_values(start)
            for _ in range(steps):
                self._update()
                self.output.pass_to_input(self.reference)

    def _retarget_base(self, error):
        """Keep the exact arm trajectory when an independent base update cannot replan it.

        A velocity change invalidates Ruckig's full cache, even with Synchronization.No.
        Its position solver can then reject a feasible braking state. Rebuild the cached
        trajectory because a failed update can partially overwrite the native profiles.
        """
        requested = self._reference_values()
        try:
            self.generator.reset()
            self._restore_trajectory(self._trajectory_start, self._trajectory_steps)
            cached = np.asarray(self._reference_values())
            changed = np.any(cached != np.asarray(requested), axis=0)
            if not changed.any() or changed[~self.base].any():
                raise error
            arm_result = self._update()
        finally:
            self._set_reference_values(requested)
        enabled = self.reference.enabled
        base_output = OutputParameter(len(self.dofs))
        try:
            self.reference.enabled = self.base & enabled
            generator = Ruckig(len(self.dofs), self.generator.delta_time)
            base_result = generator.update(self.reference, base_output)
            if base_result not in (Result.Working, Result.Finished):
                raise RuntimeError(f"Base trajectory generation failed: {base_result}")
        finally:
            self.reference.enabled = enabled
        for name in ("position", "velocity", "acceleration"):
            axes = np.where(
                self.base, getattr(base_output, "new_" + name), getattr(self.output, "new_" + name)
            )
            setattr(self.reference, "current_" + name, axes)
        return arm_result if base_result == Result.Finished else base_result

    def _update(self):
        """Advance Ruckig, relaxing joint synchronization for an update that phase sync cannot solve.

        Ruckig 0.12.2 through 0.19.4 can raise ``error in step 2`` for valid inputs under phase or time
        synchronization; ``TimeIfNecessary`` solves the same input. The strict setting is restored at once,
        so replaying the same inputs takes the same path.
        """
        try:
            result = self.generator.update(self.reference, self.output)
        except RuckigError:
            self.reference.per_dof_synchronization = [
                Synchronization.No if base else Synchronization.TimeIfNecessary for base in self.base
            ]
            try:
                result = self.generator.update(self.reference, self.output)
            finally:
                self.reference.per_dof_synchronization = self._synchronization
            self.relaxed_updates += 1
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f"Whole-body trajectory generation failed: {result}")
        return result

    def _reference_values(self):
        return tuple(tuple(getattr(self.reference, name)) for name in _REFERENCE_FIELDS)

    def _set_reference_values(self, values):
        for name, value in zip(_REFERENCE_FIELDS, values, strict=True):
            setattr(self.reference, name, value)


class PositionReferenceBuffer:
    """Replay one control interval of position targets inside the CUDA graph."""

    def __init__(self, controller, substeps, device):
        self.controller = controller
        self.coords = wp.array(controller.coords, dtype=int, device=device)
        shape = (substeps, len(controller.coords))
        self.host = wp.empty(shape, dtype=float, device="cpu", pinned=True)
        self.targets = wp.empty(shape, dtype=float, device=device)
        self.cursor = wp.zeros(1, dtype=int, device=device)
        self.upload = None

    def prepare(self, position_target, velocity_target):
        stream = wp.get_stream(self.targets.device)
        if self.upload is not None:
            # The previous interval may still be reading the pinned staging array.
            wp.synchronize_event(self.upload)
        error = None
        for index, row in enumerate(self.host.numpy()):
            try:
                self.controller.advance(position_target, velocity_target, None)
            except (RuckigError, RuntimeError) as exc:
                if self.controller.arm_reference:
                    raise
                # Publish the substeps preceding a failed whole-body update.
                completed = index
                error = exc
                break
            row[:] = position_target[self.controller.coords]
        else:
            completed = len(self.host)
        if completed:
            wp.copy(self.targets, self.host, count=completed * self.host.shape[1], stream=stream)
            self.upload = stream.record_event(self.upload)
            self.cursor.zero_()
        return completed, error

    def apply(self, position_target):
        wp.launch(
            _apply_position_reference,
            1,
            (self.coords, self.targets, self.cursor, position_target),
            device=self.targets.device,
        )


def controller_settings(config, *, whole_body_defaults: WholeBodySettings | None = None):
    """Parse authored controller settings, optionally inheriting whole-body preset parameters."""
    if not isinstance(config, dict):
        raise ValueError("controller must be a mapping")
    kind = config.get("type", "joint_pd")
    params = config.get("params", {})
    if not isinstance(params, dict) or config.keys() - {"type", "params"}:
        raise ValueError("expected controller.type and controller.params")
    if kind == "joint_pd" and not params:
        return None
    if kind == "arm_reference":
        return ArmReferenceSettings(**params)
    if kind == "whole_body":
        params = dict(params)
        if "preserve_drive_gains" in params:
            if not isinstance(params["preserve_drive_gains"], list):
                raise ValueError("preserve_drive_gains must be a list of part names")
            params["preserve_drive_gains"] = tuple(params["preserve_drive_gains"])
        if whole_body_defaults is not None:
            return replace(whole_body_defaults, **params)
        return WholeBodySettings(**params)
    raise ValueError(f"invalid controller type or parameters for {kind!r}")


@wp.kernel
def _apply_position_reference(
    coords: wp.array(dtype=int),
    targets: wp.array2d(dtype=float),
    cursor: wp.array(dtype=int),
    position_target: wp.array(dtype=float),
):
    row = cursor[0]
    for axis in range(coords.shape[0]):
        position_target[coords[axis]] = targets[row, axis]
    cursor[0] = row + 1
