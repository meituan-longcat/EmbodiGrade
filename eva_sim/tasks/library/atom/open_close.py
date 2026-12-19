"""Articulated opening and closing task terms."""

import math


from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


@register_term("open_close_joint")
class OpenCloseJointTerm(TaskTerm):
    """Evaluate settled arm-driven articulation motion toward a joint target."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.joint = str(params["joint"])
        self.require_joint(self.subject, self.joint)
        obj = next(obj for obj in scene.objects if obj.instance_id == self.subject)
        if not obj.fixed:
            raise ValueError("Open/close articulation roots must be fixed")
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("Open/close requires its execution_arm for subject")
        self.target_position = float(params["target_position"])
        self.minimum_displacement = float(params.get("minimum_displacement", 0.25))
        self.allow_partial_target = bool(params.get("allow_partial_target", False))
        self.tolerance = float(params.get("tolerance", 0.2))
        self.velocity_threshold = float(params.get("velocity_threshold", 0.25))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if self.minimum_displacement <= 0 or self.tolerance < 0 or self.velocity_threshold < 0:
            raise ValueError("Open/close thresholds must be positive or nonnegative")
        self.register_milestone(
            "operated",
            self.milestone_operated,
            int(params.get("operation_stable_steps", 1)),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_position, _ = self.joint_state(scene, self.subject, self.joint)
        target_delta = self.target_position - self._initial_position
        if abs(target_delta) < self.minimum_displacement:
            raise ValueError(
                "Initial joint position must differ from target by minimum_displacement"
            )
        self._direction = 1.0 if target_delta > 0 else -1.0

    def prepare_update(self, scene) -> None:
        """Cache joint progress, target error, and settled state."""
        position, velocity = self.joint_state(scene, self.subject, self.joint)
        self._diagnostics = {
            "joint": self.joint,
            "initial_position": self._initial_position,
            "joint_position": position,
            "target_position": self.target_position,
            "directed_displacement": self._direction * (position - self._initial_position),
            "target_error": abs(position - self.target_position),
            "joint_velocity": velocity,
            "joint_settled": self.is_joint_settled(velocity, self.velocity_threshold),
        }

    def milestone_operated(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["directed_displacement"] >= self.minimum_displacement
            and self.is_subject_arm_satisfied(self.subject)
        )

    def final_condition(self, scene) -> bool:
        del scene
        target_reached = (
            self._diagnostics["directed_displacement"] >= self.minimum_displacement
            if self.allow_partial_target
            else (
                self._diagnostics["target_error"] <= self.tolerance
                # Float32 joint states can lie just outside an inclusive boundary.
                or math.isclose(
                    self._diagnostics["target_error"], self.tolerance,
                    rel_tol=1e-6, abs_tol=1e-8,
                )
            )
        )
        return bool(
            target_reached
            and self._diagnostics["joint_settled"]

        )


__all__ = [
    "OpenCloseJointTerm",
]
