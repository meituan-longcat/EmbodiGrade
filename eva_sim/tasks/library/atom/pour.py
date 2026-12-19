"""Granular-content pouring task terms."""

from __future__ import annotations

import math
from typing import Any

import torch

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import (
    SensorRequirement,
    TaskTerm,
    register_term,
)


def _unit_vector(value, name: str) -> torch.Tensor:
    vector = torch.tensor(value, dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError(f"{name} must be a finite nonzero XYZ vector")
    return vector / vector.norm()


@register_term("pour_contents_transfer")
class PourContentsTransferTerm(TaskTerm):
    """Evaluate one-arm pouring of a rigid-object group into a target container."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.target = str(params["target"])
        self.particle_group = str(params["particle_group"])
        self.require_entities(self.subject, self.target)
        self.require_object_groups(self.particle_group)
        if self.subject == self.target:
            raise ValueError("Pour source and target must be distinct")
        objects = {obj.instance_id: obj for obj in scene.objects}
        if objects[self.subject].fixed or objects[self.target].fixed:
            raise ValueError("Pour source and target must be dynamic")
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("Pour requires its execution_arm for the source container")

        self.source_up_axis = _unit_vector(
            params.get("source_up_axis", (0.0, 0.0, 1.0)), "source_up_axis"
        )
        self.target_bounds = self.resolve_region_bounds(scene, self.target, params["target_region"])
        self.lift_clearance = float(params.get("lift_clearance_m", 0.02))
        self.minimum_tilt_angle = float(params.get("minimum_tilt_angle_rad", 0.7))
        self.minimum_transfer_fraction = float(params.get("minimum_transfer_fraction", 1.0))
        self.group_linear_velocity_threshold = float(
            params.get("group_linear_velocity_threshold_mps", 0.1)
        )
        self.target_linear_velocity_threshold = float(
            params.get("target_linear_velocity_threshold_mps", 0.08)
        )
        self.target_angular_velocity_threshold = float(
            params.get("target_angular_velocity_threshold_radps", 0.8)
        )
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        group = next(
            group for group in scene.object_groups if group.instance_id == self.particle_group
        )
        self.particle_count = group.count
        self._required_transfer_count = math.ceil(
            self.particle_count * self.minimum_transfer_fraction
        )
        if (
            self.lift_clearance < 0
            or not 0.0 <= self.minimum_tilt_angle <= math.pi
            or not 0.0 < self.minimum_transfer_fraction <= 1.0
            or self.group_linear_velocity_threshold < 0
            or self.target_linear_velocity_threshold < 0
            or self.target_angular_velocity_threshold < 0
        ):
            raise ValueError("Pour thresholds are invalid")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "source_grasp_lift",
            self.milestone_source_grasp_lift,
            int(params.get("lift_stable_steps", 1)),
        )
        self.register_milestone(
            "contents_transferred",
            self.milestone_contents_transferred,
            int(params.get("transfer_stable_steps", 1)),
            after=("source_grasp_lift",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_source_com_z = float(self.entity_com_position(scene, self.subject)[2])
        source_orientation = self.entity_root_orientation(scene, self.subject)
        self._initial_source_up = self.rotate_vector(
            source_orientation, self.source_up_axis.to(source_orientation)
        )
        self._initial_target_count = self.object_group_count_in_region(
            scene, self.particle_group, self.target, self.target_bounds
        )
        self._required_transfer_count = max(
            1, math.ceil(
                (self.particle_count - self._initial_target_count) * self.minimum_transfer_fraction
            ),
        )

    def prepare_update(self, scene) -> None:
        """Cache container handling, tilt, transfer, and settled-state observations."""
        source_orientation = self.entity_root_orientation(scene, self.subject)
        current_source_up = self.rotate_vector(
            source_orientation, self.source_up_axis.to(source_orientation)
        )
        tilt_angle = float(self.axis_angular_distance(self._initial_source_up, current_source_up))
        target_members = self.region_membership(
            scene, self.object_group_root_positions(scene, self.particle_group),
            self.target, self.target_bounds,
        )
        target_count = int(target_members.sum())
        source_grasp = self.is_arm_contact(scene, self.subject, self.execution_arm, grasp=True)
        self._diagnostics = {
            "source_grasp": source_grasp,
            "source_lift_delta_m": float(
                self.entity_com_position(scene, self.subject)[2] - self._initial_source_com_z
            ),
            "source_tilt_angle_rad": tilt_angle,
            "source_tilted": self.is_axis_tilted(
                self._initial_source_up, current_source_up, self.minimum_tilt_angle
            ),
            "initial_target_count": self._initial_target_count,
            "target_count": target_count,
            "particle_count": self.particle_count,
            "transferred_count": target_count - self._initial_target_count,
            "required_transfer_count": self._required_transfer_count,
            "transfer_satisfied": self.is_transfer_count_satisfied(
                self._initial_target_count, target_count, self._required_transfer_count
            ),
            "group_translation_settled": self.is_object_group_translation_settled(
                # Spilled particles outside the target do not unsettle its contents.
                self.object_group_com_linear_velocities(scene, self.particle_group)[target_members],
                self.group_linear_velocity_threshold,
            ),
            "target_motion_settled": self.is_motion_settled(
                scene,
                self.target,
                self.target_linear_velocity_threshold,
                self.target_angular_velocity_threshold,
            ),
        }

    def milestone_source_grasp_lift(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["source_grasp"]
            and self._diagnostics["source_lift_delta_m"] >= self.lift_clearance
        )

    def milestone_contents_transferred(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["source_grasp"]
            and self._diagnostics["source_tilted"]
            and self._diagnostics["transfer_satisfied"]
        )

    def final_condition(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["transfer_satisfied"]
            and self._diagnostics["group_translation_settled"]
            and self._diagnostics["target_motion_settled"]
        )


@register_term("transfer_pour_rigid")
class TransferPourRigidTerm(TaskTerm):
    """Tilt a loaded pan, then let its contents settle on the table outside it."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = params["subject"]
        self.debris = params["debris"]
        self.table = params["support_surface"]
        self.require_entities(self.subject, self.debris, self.table)
        self.arm = self.resolve_arm_name(robot, params["execution_arm"])
        self.bounds = self.resolve_region_bounds(scene, self.subject, params["contents_region"])
        self.register_milestone("held_tilt_with_contents", self.milestone_tilted, 2)

    def sensor_requirements(self):
        return (
            *super().sensor_requirements(),
            SensorRequirement("pour_debris_table", self.debris, (self.table,)),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_height = float(self.entity_root_position(scene, self.subject)[2])

    def prepare_update(self, scene) -> None:
        held = self.is_arm_contact(scene, self.subject, self.arm, grasp=True)
        orientation = self.entity_root_orientation(scene, self.subject)
        up = self.rotate_vector(orientation, orientation.new_tensor([0, 0, 1]))
        height = float(self.entity_root_position(scene, self.subject)[2])
        lifted = height > self._initial_height + 0.03
        center = self.entity_com_position(scene, self.debris)
        inside = bool(self.region_membership(scene, center, self.subject, self.bounds))
        self._diagnostics = {
            "held_tilt_with_contents": held and lifted and float(up[2]) < 0.94 and inside,
            "inside_pan": inside,
            "on_table": self.is_touching(scene, "pour_debris_table", 0.01),
            "debris_settled": self.is_motion_settled(scene, self.debris, 0.04, 0.5),
        }

    def milestone_tilted(self, scene) -> bool:
        return self._diagnostics["held_tilt_with_contents"]

    def final_condition(self, scene) -> bool:
        return (
            not self._diagnostics["inside_pan"]
            and self._diagnostics["on_table"]
            and self._diagnostics["debris_settled"]
        )


__all__ = [
    "PourContentsTransferTerm",
    "TransferPourRigidTerm",
]
