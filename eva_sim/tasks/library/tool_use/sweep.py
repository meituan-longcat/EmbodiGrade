"""Tool-assisted sweeping task term."""

from __future__ import annotations

from typing import Any

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import (
    SensorRequirement,
    TaskTerm,
    register_term,
)


@register_term("tool_use_sweep_objects_into_target")
class ToolUseSweepObjectsIntoTargetTerm(TaskTerm):
    """Evaluate sweep-operation history and newly settled debris in a target."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.tool = str(params["tool"])
        self.subjects = tuple(str(subject) for subject in params["subjects"])
        self.target = str(params["target"])
        if not self.subjects or len(set(self.subjects)) != len(self.subjects):
            raise ValueError("Sweep subjects must be a nonempty list of unique entities")
        self.require_entities(self.tool, *self.subjects, self.target)
        if {self.tool, self.target} & set(self.subjects) or self.tool == self.target:
            raise ValueError("Sweep tool, debris, and target must be distinct")
        objects = {obj.instance_id: obj for obj in scene.objects}
        if any(objects[subject].fixed for subject in (self.tool, *self.subjects, self.target)):
            raise ValueError("Sweep tool, debris, and held target must be dynamic")
        if set(self.subject_arms) != {self.tool, self.target}:
            raise ValueError("Sweep requires subject_arms for exactly the tool and target")
        self.execution_arm = self.subject_arms[self.tool]
        self.support_arm = self.subject_arms[self.target]
        if self.execution_arm in {"either", "both"} or self.support_arm in {"either", "both"}:
            raise ValueError("Sweep requires one explicit arm for the tool and target")
        if self.execution_arm == self.support_arm:
            raise ValueError("Sweep requires distinct execution and support arms")

        self.target_bounds = self.resolve_region_bounds(scene, self.target, params["target_region"])
        self.required_transfer_count = int(
            params.get("required_transfer_count", len(self.subjects))
        )
        self.tool_contact_threshold = float(params.get("tool_contact_threshold_n", 0.01))
        self.debris_linear_velocity_threshold = float(
            params.get("debris_linear_velocity_threshold_mps", 0.12)
        )
        self.debris_angular_velocity_threshold = float(
            params.get("debris_angular_velocity_threshold_radps", 1.2)
        )
        self.target_linear_velocity_threshold = float(
            params.get("target_linear_velocity_threshold_mps", 0.1)
        )
        self.target_angular_velocity_threshold = float(
            params.get("target_angular_velocity_threshold_radps", 1.0)
        )
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            not 1 <= self.required_transfer_count <= len(self.subjects)
            or self.tool_contact_threshold < 0
            or self.debris_linear_velocity_threshold < 0
            or self.debris_angular_velocity_threshold < 0
            or self.target_linear_velocity_threshold < 0
            or self.target_angular_velocity_threshold < 0
        ):
            raise ValueError("Sweep thresholds or required transfer count are invalid")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "target_held",
            self.milestone_target_held,
            int(params.get("hold_stable_steps", 1)),
        )
        self.register_milestone(
            "tool_contacted_debris",
            self.milestone_tool_contacted_debris,
            int(params.get("contact_stable_steps", 1)),
        )

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return (
            *super().sensor_requirements(),
            SensorRequirement("sweep_tool_debris", self.tool, self.subjects),
        )

    def reset(self, scene) -> None:
        """Reset operation milestones and exclude debris initially in the target."""
        super().reset(scene)
        self._initial_target_subjects = set(self._subjects_in_target(scene))

    def _subjects_in_target(self, scene) -> tuple[str, ...]:
        """Return debris whose bounds centers lie inside the target-local region."""
        return tuple(
            subject for subject in self.subjects
            if self.is_entity_within_region(
                scene, self.scene, subject, self.target, self.target_bounds
            )
        )

    def prepare_update(self, scene) -> None:
        """Observe operation evidence and newly transferred debris still in the target."""
        tool_contact_force = float(self.contact_force(scene, "sweep_tool_debris"))
        target_subjects = self._subjects_in_target(scene)
        transferred = tuple(
            subject for subject in target_subjects if subject not in self._initial_target_subjects
        )
        debris_linear_speeds = {
            subject: float(self.entity_com_linear_velocity(scene, subject).norm())
            for subject in transferred
        }
        debris_angular_speeds = {
            subject: float(self.entity_com_angular_velocity(scene, subject).norm())
            for subject in transferred
        }
        settled = tuple(
            subject for subject in transferred
            if debris_linear_speeds[subject] <= self.debris_linear_velocity_threshold
            and debris_angular_speeds[subject] <= self.debris_angular_velocity_threshold
        )
        self._diagnostics = {
            "tool_grasp": self.is_arm_contact(
                scene, self.tool, self.execution_arm, grasp=True
            ),
            "target_grasp": self.is_arm_contact(
                scene, self.target, self.support_arm, grasp=True
            ),
            "tool_arm_satisfied": self.is_subject_arm_satisfied(self.tool),
            "target_arm_satisfied": self.is_subject_arm_satisfied(self.target),
            "tool_debris_contact_force_n": tool_contact_force,
            "tool_debris_contact": tool_contact_force > self.tool_contact_threshold,
            "initial_target_count": len(self._initial_target_subjects),
            "target_count": len(target_subjects),
            "transferred_count": len(transferred),
            "transferred_subjects": list(transferred),
            "settled_transfer_count": len(settled),
            "settled_transferred_subjects": list(settled),
            "transfer_satisfied": len(transferred) >= self.required_transfer_count,
            "debris_max_linear_velocity_mps": max(debris_linear_speeds.values(), default=0.0),
            "debris_max_angular_velocity_radps": max(debris_angular_speeds.values(), default=0.0),
            "debris_motion_settled": len(settled) >= self.required_transfer_count,
            "target_motion_settled": self.is_motion_settled(
                scene,
                self.target,
                self.target_linear_velocity_threshold,
                self.target_angular_velocity_threshold,
            ),
        }

    def milestone_target_held(self, scene) -> bool:
        """Remember correct support-arm contact during an actual sweeping contact."""
        del scene
        return bool(
            self._diagnostics["tool_debris_contact"]
            and self._diagnostics["target_arm_satisfied"]
        )

    def milestone_tool_contacted_debris(self, scene) -> bool:
        """Remember debris contact while the configured execution arm controls the tool."""
        del scene
        return bool(
            self._diagnostics["tool_debris_contact"]
            and self._diagnostics["tool_arm_satisfied"]
        )

    def final_condition(self, scene) -> bool:
        """Require new debris to remain settled in the settled target after sweeping."""
        del scene
        return bool(
            self._diagnostics["transfer_satisfied"]
            and self._diagnostics["debris_motion_settled"]
            and self._diagnostics["target_motion_settled"]
        )


@register_term("transfer_sweep")
class TransferSweepTerm(TaskTerm):
    """Register brush contact once, then require the swept object to settle at its destination."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.tool = params["tool"]
        self.debris = params["debris"]
        self.pan = params["pan"]
        table = params["support_surface"]
        self.require_entities(self.tool, self.debris, self.pan, table)
        self.arm = self.resolve_arm_name(robot, params["execution_arm"])
        self.mode = params["mode"]
        if self.mode not in {"out", "in"}:
            raise ValueError("Sweep mode must be in or out")
        self.destination = self.pan if self.mode == "in" else table
        self.pan_bounds = self.resolve_region_bounds(scene, self.pan, params["pan_region"])
        self.register_milestone("swept", self.milestone_swept)

    def sensor_requirements(self):
        return (
            *super().sensor_requirements(),
            SensorRequirement("transfer_brush_debris", self.tool, (self.debris,)),
            SensorRequirement("transfer_debris_destination", self.debris, (self.destination,)),
        )

    def prepare_update(self, scene) -> None:
        center = self.entity_com_position(scene, self.debris)
        self._diagnostics = {
            "brush_held": self.is_arm_contact(scene, self.tool, self.arm, grasp=True),
            "brush_touches_debris": self.is_touching(scene, "transfer_brush_debris", 0.01),
            "inside_pan": bool(self.region_membership(scene, center, self.pan, self.pan_bounds)),
            "destination_contact": self.is_touching(scene, "transfer_debris_destination", 0.01),
            "debris_settled": self.is_motion_settled(scene, self.debris, 0.04, 0.5),
        }

    def milestone_swept(self, scene) -> bool:
        return self._diagnostics["brush_held"] and self._diagnostics["brush_touches_debris"]

    def final_condition(self, scene) -> bool:
        return (
            self._diagnostics["inside_pan"] == (self.mode == "in")
            and self._diagnostics["destination_contact"]
            and self._diagnostics["debris_settled"]
        )


__all__ = [
    "ToolUseSweepObjectsIntoTargetTerm",
    "TransferSweepTerm",
]
