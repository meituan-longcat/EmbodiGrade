"""Articulated device press task terms."""

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


@register_term("press_rocker_toggle")
class PressRockerToggleTerm(TaskTerm):
    """Evaluate toggling one bistable rocker and releasing the panel."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.joint = str(params["joint"])
        self.require_joint(self.subject, self.joint)
        obj = next(obj for obj in scene.objects if obj.instance_id == self.subject)
        if not obj.fixed:
            raise ValueError("Press device articulation roots must be fixed")
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("Rocker press requires its execution_arm for subject")
        self.direction = float(params["direction"])
        self.minimum_displacement = float(params.get("minimum_displacement", 0.12))
        self.velocity_threshold = float(params.get("velocity_threshold", 0.5))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            self.direction not in {-1.0, 1.0}
            or self.minimum_displacement <= 0
            or self.velocity_threshold < 0
        ):
            raise ValueError("Rocker press thresholds or direction are invalid")
        self.register_milestone(
            "toggled",
            self.milestone_toggled,
            int(params.get("toggle_stable_steps", 1)),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_position, _ = self.joint_state(scene, self.subject, self.joint)

    def prepare_update(self, scene) -> None:
        """Cache rocker displacement, velocity, and release state."""
        position, velocity = self.joint_state(scene, self.subject, self.joint)
        self._diagnostics = {
            "joint": self.joint,
            "initial_position": self._initial_position,
            "joint_position": position,
            "directed_displacement": self.direction
            * (position - self._initial_position),
            "joint_velocity": velocity,
            "joint_settled": self.is_joint_settled(velocity, self.velocity_threshold),
            "released": self.is_released(scene, self.subject),
        }

    def milestone_toggled(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["directed_displacement"] >= self.minimum_displacement
            and self.is_subject_arm_satisfied(self.subject)
        )

    def final_condition(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["directed_displacement"] >= self.minimum_displacement
            and self._diagnostics["joint_settled"]
            and self._diagnostics["released"]

        )


__all__ = [
    "PressRockerToggleTerm",
]
