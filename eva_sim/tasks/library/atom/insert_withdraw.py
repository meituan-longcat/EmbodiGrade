"""Insertion, withdrawal, and hanging task terms."""

from __future__ import annotations

import math
from typing import Any

import torch

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.atom.pickplace import PoseStabilityWindow
from eva_sim.tasks.library.task_terms import (
    RigidTransferObservation,
    SensorRequirement,
    TaskTerm,
    positive,
    register_term,
)


def _vector(value, name: str) -> torch.Tensor:
    vector = torch.tensor(value, dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite coordinates")
    return vector


def _axis_constraints(params: dict) -> tuple[tuple[torch.Tensor, torch.Tensor, str, float], ...]:
    constraints = []
    for item in params.get("axis_constraints", []):
        subject_axis = _vector(item["subject_axis"], "subject_axis")
        target_axis = _vector(item["target_axis"], "target_axis")
        mode = str(item.get("mode", "aligned"))
        min_cosine = float(item.get("min_cosine", 0.75))
        if subject_axis.norm() == 0 or target_axis.norm() == 0:
            raise ValueError("Axis constraints require nonzero vectors")
        if mode not in {"aligned", "parallel"} or not 0.0 <= min_cosine <= 1.0:
            raise ValueError("Axis constraints require aligned/parallel mode and cosine in [0, 1]")
        constraints.append((subject_axis, target_axis, mode, min_cosine))
    return tuple(constraints)


class _InsertionBase(TaskTerm):
    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.target = str(params["target"])
        self.require_entities(self.subject, self.target)
        if self.subject == self.target:
            raise ValueError("Insertion subject and target must be distinct")
        if scene.entity(self.subject).fixed:
            raise ValueError("Insertion subject cannot be fixed")
        self.contact_subjects.add(self.subject)
        self.subject_point = _vector(params.get("subject_point", (0.0, 0.0, 0.0)), "subject_point")
        self.target_bounds = self.resolve_region_bounds(scene, self.target, params["target_region"])
        radius = params["target_region"].get("radius")
        self.target_radius = None if radius is None else float(radius)
        if self.target_radius is not None and (
            not math.isfinite(self.target_radius) or self.target_radius <= 0
        ):
            raise ValueError("target_region radius must be finite and positive")
        self.axis_constraints = _axis_constraints(params)
        self.target_contact_threshold = float(params.get("target_contact_threshold_n", 0.01))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        self._pose_window = PoseStabilityWindow(
            self.required_stable_steps,
            float(params.get("position_stability_threshold_m", 0.003)),
            float(params.get("orientation_stability_threshold_rad", math.radians(3))),
        )
        if self.target_contact_threshold < 0:
            raise ValueError("Insertion contact threshold must be nonnegative")
        self._insertion_steps = 0
        self._insertion_valid = False
        self._diagnostics: dict[str, Any] = {}

    def reset(self, scene) -> None:
        """Clear insertion history and seed the subject's pose window."""
        super().reset(scene)
        self._insertion_steps = 0
        self._insertion_valid = False
        self._pose_window.reset(
            self.entity_root_position(scene, self.subject),
            self.entity_root_orientation(scene, self.subject),
        )

    def update(self, scene) -> None:
        """Measure pose stability once before evaluating insertion conditions."""
        self._pose_window.update(
            self.entity_root_position(scene, self.subject),
            self.entity_root_orientation(scene, self.subject),
        )
        super().update(scene)

    def advance_stability(self) -> int:
        """Intersect valid insertion duration with pose stability without waiting twice."""
        self._insertion_steps = self.stable_counter(
            self._insertion_steps, self._insertion_valid
        )
        return min(self._insertion_steps, self._pose_window.stable_steps)

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return (
            *super().sensor_requirements(),
            SensorRequirement("insert_withdraw_subject_target", self.subject, (self.target,)),
        )

    def _point_in_target_region(self, scene) -> bool:
        """Check the target-local box, optionally clipped to a cylinder along local Z."""
        orientation = self.entity_root_orientation(scene, self.subject)
        world = self.entity_frame_points_in_world(
            scene, self.subject, self.subject_point.to(orientation)
        )
        local = self.world_points_in_entity_frame(scene, self.target, world)
        minimum, maximum = (value.to(local) for value in self.target_bounds)
        inside = bool(((local >= minimum) & (local <= maximum)).all())
        if self.target_radius is not None:
            offset = local[:2] - (minimum[:2] + maximum[:2]) / 2
            inside = inside and bool(offset.square().sum() <= self.target_radius**2)
        return inside

    def _insertion_observations(self, scene) -> dict[str, Any]:
        subject_orientation = self.entity_root_orientation(scene, self.subject)
        target_orientation = self.entity_root_orientation(scene, self.target)
        axis_results = []
        for subject_axis, target_axis, mode, min_cosine in self.axis_constraints:
            first = self.rotate_vector(subject_orientation, subject_axis.to(subject_orientation))
            second = self.rotate_vector(target_orientation, target_axis.to(target_orientation))
            axis_results.append(
                self.is_axis_aligned(first, second, min_cosine)
                if mode == "aligned"
                else self.is_axis_parallel(first, second, min_cosine)
            )
        target_contact_force = float(self.contact_force(scene, "insert_withdraw_subject_target"))
        point_in_region = self._point_in_target_region(scene)
        inserted = (
            point_in_region
            and all(axis_results)
            and target_contact_force > self.target_contact_threshold
        )
        released = self.is_released(scene, self.subject)
        self._insertion_valid = inserted and released
        return {
            "point_in_target_region": point_in_region,
            "axis_constraints_satisfied": axis_results,
            "target_contact_force_n": target_contact_force,
            "target_contact": target_contact_force > self.target_contact_threshold,
            "inserted": inserted,
            "released": released,
            "thresholds": {
                "position_stability_threshold_m": self._pose_window.position_threshold,
                "orientation_stability_threshold_rad": self._pose_window.orientation_threshold,
            },
            **self._pose_window.diagnostics(),
        }

    def _insertion_final_condition(self) -> bool:
        values = self._diagnostics
        return bool(
            values["inserted"]
            and values["released"]
            and values["motion_settled"]

        )


@register_term("insert_withdraw_insertion")
class InsertWithdrawInsertionTerm(_InsertionBase):
    """Evaluate a one-arm insertion into a configured target region."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("Insertion requires its execution_arm for subject")
        self.lift_clearance = float(params.get("lift_clearance_m", 0.02))
        if self.lift_clearance < 0:
            raise ValueError("lift_clearance_m must be nonnegative")
        self.register_milestone(
            "grasp_lift",
            self.milestone_grasp_lift,
            int(params.get("lift_stable_steps", 1)),
        )
        self.register_milestone(
            "inserted",
            self.milestone_inserted,
            int(params.get("insert_stable_steps", 1)),
            after=("grasp_lift",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_com_z = float(self.entity_com_position(scene, self.subject)[2])

    def prepare_update(self, scene) -> None:
        """Cache grasp, lift, target relation, release, and motion observations."""
        self._diagnostics = self._insertion_observations(scene)
        self._diagnostics.update(
            execution_arm_grasp=self.is_arm_contact(
                scene, self.subject, self.execution_arm, grasp=True
            ),
            lift_delta_m=float(
                self.entity_com_position(scene, self.subject)[2] - self._initial_com_z
            ),
        )

    def milestone_grasp_lift(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["execution_arm_grasp"]
            and self._diagnostics["lift_delta_m"] >= self.lift_clearance
        )

    def milestone_inserted(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["inserted"])

    def final_condition(self, scene) -> bool:
        del scene
        return self._insertion_final_condition()


@register_term("insert_withdraw_handover_insertion")
class InsertWithdrawHandoverInsertionTerm(_InsertionBase):
    """Evaluate an ordered two-arm handover followed by insertion."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.donor_arm = self.resolve_arm_name(robot, params["donor_arm"])
        self.receiver_arm = self.resolve_arm_name(robot, params["receiver_arm"])
        if self.donor_arm == self.receiver_arm:
            raise ValueError("Handover insertion requires distinct arms")
        self.lift_clearance = float(params.get("lift_clearance_m", 0.02))
        if self.lift_clearance < 0:
            raise ValueError("lift_clearance_m must be nonnegative")
        self.register_milestone(
            "donor_lift",
            self.milestone_donor_lift,
            int(params.get("lift_stable_steps", 1)),
        )
        self.register_milestone(
            "shared_contact",
            self.milestone_shared_contact,
            int(params.get("shared_contact_stable_steps", 1)),
            after=("donor_lift",),
        )
        self.register_milestone(
            "receiver_takeover",
            self.milestone_receiver_takeover,
            int(params.get("takeover_stable_steps", 1)),
            after=("shared_contact",),
        )
        self.register_milestone(
            "inserted",
            self.milestone_inserted,
            int(params.get("insert_stable_steps", 1)),
            after=("receiver_takeover",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_com_z = float(self.entity_com_position(scene, self.subject)[2])

    def prepare_update(self, scene) -> None:
        """Cache handover, lift, target relation, release, and motion observations."""
        self._diagnostics = self._insertion_observations(scene)
        donor_contact = self.is_arm_contact(scene, self.subject, self.donor_arm)
        receiver_contact = self.is_arm_contact(scene, self.subject, self.receiver_arm)
        self._diagnostics.update(
            donor_grasp=self.is_arm_contact(scene, self.subject, self.donor_arm, grasp=True),
            donor_contact=donor_contact,
            receiver_contact=receiver_contact,
            receiver_grasp=self.is_arm_contact(scene, self.subject, self.receiver_arm, grasp=True),
            lift_delta_m=float(
                self.entity_com_position(scene, self.subject)[2] - self._initial_com_z
            ),
        )

    def milestone_donor_lift(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["donor_grasp"]
            and self._diagnostics["lift_delta_m"] >= self.lift_clearance
        )

    def milestone_shared_contact(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["donor_contact"] and self._diagnostics["receiver_contact"])

    def milestone_receiver_takeover(self, scene) -> bool:
        del scene
        return bool(not self._diagnostics["donor_contact"] and self._diagnostics["receiver_grasp"])

    def milestone_inserted(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["inserted"])

    def final_condition(self, scene) -> bool:
        del scene
        return self._insertion_final_condition()


class _WithdrawalBase(TaskTerm):
    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.target = str(params["target"])
        self.require_entities(self.subject, self.target)
        self.support_surface = str(params["support_surface"])
        self.require_entities(self.support_surface)
        if self.support_surface in {self.subject, self.target}:
            raise ValueError("Withdrawal support surface must be distinct from subject and target")
        if self.subject == self.target:
            raise ValueError("Withdrawal subject and target must be distinct")
        if scene.entity(self.subject).fixed:
            raise ValueError("Withdrawal subject cannot be fixed")
        self.contact_subjects.add(self.subject)
        self.subject_point = _vector(params.get("subject_point", (0.0, 0.0, 0.0)), "subject_point")
        self.source_bounds = self.resolve_region_bounds(scene, self.target, params["source_region"])
        self.withdraw_distance = float(params.get("withdraw_distance_m", 0.05))
        self.support_surface_height_tolerance = float(
            params.get("support_surface_height_tolerance_m", 0.03)
        )
        self.linear_velocity_threshold = float(params.get("linear_velocity_threshold_mps", 0.08))
        self.angular_velocity_threshold = float(params.get("angular_velocity_threshold_radps", 0.8))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            self.withdraw_distance < 0
            or self.support_surface_height_tolerance < 0
            or self.linear_velocity_threshold < 0
            or self.angular_velocity_threshold < 0
        ):
            raise ValueError("Withdrawal thresholds must be nonnegative")
        self._diagnostics: dict[str, Any] = {}

    def reset(self, scene) -> None:
        super().reset(scene)
        self._support_surface_bounds = self.resolve_region_bounds(
            self.scene, self.support_surface, None
        )
        self._initial_position = self.entity_root_position(scene, self.subject).clone()
        self._started_in_source = self.is_entity_point_within_region(
            scene,
            self.subject,
            self.subject_point.to(self._initial_position),
            self.target,
            self.source_bounds,
        )

    def _withdrawal_observations(self, scene) -> dict[str, Any]:
        position = self.entity_root_position(scene, self.subject)
        in_source = self.is_entity_point_within_region(
            scene,
            self.subject,
            self.subject_point.to(position),
            self.target,
            self.source_bounds,
        )
        return {
            "started_in_source": self._started_in_source,
            "in_source_region": in_source,
            "withdraw_displacement_m": float(self.distance(position, self._initial_position)),
            "on_support_surface": self.is_on_surface(
                scene,
                self.scene,
                self.subject,
                self.support_surface,
                self._support_surface_bounds,
                self.support_surface_height_tolerance,
            ),
            "released": self.is_released(scene, self.subject),
            "motion_settled": self.is_motion_settled(
                scene,
                self.subject,
                self.linear_velocity_threshold,
                self.angular_velocity_threshold,
            ),
        }

    def _is_withdrawn(self) -> bool:
        return bool(
            not self._diagnostics["in_source_region"]
            and self._diagnostics["withdraw_displacement_m"] >= self.withdraw_distance
        )

    def _withdrawal_final_condition(self) -> bool:
        values = self._diagnostics
        return bool(
            values["started_in_source"]
            and self._is_withdrawn()
            and values["on_support_surface"]
            and values["released"]
            and values["motion_settled"]

        )


@register_term("insert_withdraw_withdrawal")
class InsertWithdrawWithdrawalTerm(_WithdrawalBase):
    """Evaluate one-arm withdrawal followed by stable support-surface placement."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("Withdrawal requires its execution_arm for subject")
        self.register_milestone(
            "grasp_in_source",
            self.milestone_grasp_in_source,
            int(params.get("grasp_stable_steps", 1)),
        )
        self.register_milestone(
            "leave_source",
            self.milestone_leave_source,
            int(params.get("withdraw_stable_steps", 1)),
            after=("grasp_in_source",),
        )
        self.register_milestone(
            "place_on_support_surface",
            self.milestone_place_on_support_surface,
            int(params.get("place_stable_steps", 1)),
            after=("leave_source",),
        )

    def prepare_update(self, scene) -> None:
        """Cache source relation, execution-arm contact, and final placement state."""
        self._diagnostics = self._withdrawal_observations(scene)
        self._diagnostics.update(
            execution_arm_contact=self.is_arm_contact(scene, self.subject, self.execution_arm),
            execution_arm_grasp=self.is_arm_contact(
                scene, self.subject, self.execution_arm, grasp=True
            ),
        )

    def milestone_grasp_in_source(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["started_in_source"]
            and self._diagnostics["in_source_region"]
            and self._diagnostics["execution_arm_grasp"]
        )

    def milestone_leave_source(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["execution_arm_contact"] and self._is_withdrawn())

    def milestone_place_on_support_surface(self, scene) -> bool:
        return self.final_condition(scene)

    def final_condition(self, scene) -> bool:
        del scene
        return self._withdrawal_final_condition()


@register_term("insert_withdraw_withdrawal_handover")
class InsertWithdrawWithdrawalHandoverTerm(_WithdrawalBase):
    """Evaluate withdrawal, ordered handover, and stable support-surface placement."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.donor_arm = self.resolve_arm_name(robot, params["donor_arm"])
        self.receiver_arm = self.resolve_arm_name(robot, params["receiver_arm"])
        if self.donor_arm == self.receiver_arm:
            raise ValueError("Withdrawal handover requires distinct arms")
        self.register_milestone(
            "donor_grasp_in_source",
            self.milestone_donor_grasp_in_source,
            int(params.get("grasp_stable_steps", 1)),
        )
        self.register_milestone(
            "withdrawn",
            self.milestone_withdrawn,
            int(params.get("withdraw_stable_steps", 1)),
            after=("donor_grasp_in_source",),
        )
        self.register_milestone(
            "shared_contact",
            self.milestone_shared_contact,
            int(params.get("shared_contact_stable_steps", 1)),
            after=("withdrawn",),
        )
        self.register_milestone(
            "receiver_takeover",
            self.milestone_receiver_takeover,
            int(params.get("takeover_stable_steps", 1)),
            after=("shared_contact",),
        )
        self.register_milestone(
            "place_on_support_surface",
            self.milestone_place_on_support_surface,
            int(params.get("place_stable_steps", 1)),
            after=("receiver_takeover",),
        )

    def prepare_update(self, scene) -> None:
        """Cache withdrawal, handover contacts, and final placement observations."""
        self._diagnostics = self._withdrawal_observations(scene)
        donor_contact = self.is_arm_contact(scene, self.subject, self.donor_arm)
        receiver_contact = self.is_arm_contact(scene, self.subject, self.receiver_arm)
        self._diagnostics.update(
            donor_contact=donor_contact,
            donor_grasp=self.is_arm_contact(scene, self.subject, self.donor_arm, grasp=True),
            receiver_contact=receiver_contact,
            receiver_grasp=self.is_arm_contact(scene, self.subject, self.receiver_arm, grasp=True),
        )

    def milestone_donor_grasp_in_source(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["started_in_source"]
            and self._diagnostics["in_source_region"]
            and self._diagnostics["donor_grasp"]
        )

    def milestone_withdrawn(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["donor_contact"] and self._is_withdrawn())

    def milestone_shared_contact(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["donor_contact"] and self._diagnostics["receiver_contact"])

    def milestone_receiver_takeover(self, scene) -> bool:
        del scene
        return bool(not self._diagnostics["donor_contact"] and self._diagnostics["receiver_grasp"])

    def milestone_place_on_support_surface(self, scene) -> bool:
        return self.final_condition(scene)

    def final_condition(self, scene) -> bool:
        del scene
        return self._withdrawal_final_condition()


class _MugRackBase(TaskTerm):
    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.target = str(params["target"])
        self.support_surface = str(params["support_surface"])
        self.require_entities(self.subject, self.target, self.support_surface)
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        self.contact_subjects.add(self.subject)
        self.target_contact_threshold = float(params.get("target_contact_threshold_n", 0.001))
        self.linear_velocity_threshold = float(params.get("linear_velocity_threshold_mps", 0.08))
        self.angular_velocity_threshold = float(params.get("angular_velocity_threshold_radps", 0.8))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        self._diagnostics: dict[str, Any] = {}

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return (
            *super().sensor_requirements(),
            SensorRequirement("insert_withdraw_subject_target", self.subject, (self.target,)),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._support_surface_bounds = self.resolve_region_bounds(
            self.scene, self.support_surface, None
        )

    def prepare_update(self, scene) -> None:
        """Cache manipulation, rack contact, release, and settling observations."""
        force = float(self.contact_force(scene, "insert_withdraw_subject_target"))
        self._diagnostics = {
            "execution_arm_grasp": self.is_arm_contact(
                scene, self.subject, self.execution_arm, grasp=True
            ),
            "execution_arm_contact": self.is_arm_contact(scene, self.subject, self.execution_arm),
            "target_contact_force_n": force,
            "target_contact": force > self.target_contact_threshold,
            "released": self.is_released(scene, self.subject),
            "motion_settled": self.is_motion_settled(
                scene, self.subject, self.linear_velocity_threshold, self.angular_velocity_threshold
            ),
        }


@register_term("insert_withdraw_mug_hanging")
class InsertWithdrawMugHangingTerm(_MugRackBase):
    """Evaluate suspended rack support on the requested robot-relative side."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject_point = _vector(params["subject_point"], "subject_point")
        self.target_bounds = self.resolve_region_bounds(scene, self.target, params["target_region"])
        self.side_sign = {"left": 1.0, "right": -1.0}[params["target_side"]]
        self.side_margin = float(params.get("side_margin_m", 0.005))
        self.lift_clearance = float(params.get("lift_clearance_m", 0.02))
        self.minimum_support_surface_clearance = float(
            params.get("minimum_support_surface_clearance_m", 0.02)
        )
        base_orientation = torch.tensor(
            scene.robot_base.quaternion_xyzw if scene.robot_base else (0.0, 0.0, 0.0, 1.0),
            dtype=torch.float32,
        )
        self.robot_left = self.rotate_vector(base_orientation, torch.tensor([0.0, 1.0, 0.0]))
        self.register_milestone("grasp_lift", self.milestone_grasp_lift)
        self.register_milestone("hanging", self.milestone_hanging, after=("grasp_lift",))

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_com_z = float(self.entity_com_position(scene, self.subject)[2])

    def prepare_update(self, scene) -> None:
        """Measure rack-local proximity and robot-relative side without cup-axis constraints."""
        super().prepare_update(scene)
        position = self.entity_root_position(scene, self.subject)
        point = self.entity_frame_points_in_world(
            scene, self.subject, self.subject_point.to(position)
        )
        offset = point - self.entity_root_position(scene, self.target)
        side_offset = float(torch.dot(offset, self.robot_left.to(offset)))
        correct_side = self.side_sign * side_offset >= self.side_margin
        in_region = self.is_entity_point_within_region(
            scene, self.subject, self.subject_point.to(position), self.target, self.target_bounds
        )
        corners = self.world_points_in_entity_frame(
            scene, self.support_surface,
            self.entity_bounds_corners_world(scene, self.scene, self.subject),
        )
        clearance = float(corners[:, 2].min() - self._support_surface_bounds[1][2])
        self._diagnostics.update(
            lift_delta_m=float(
                self.entity_com_position(scene, self.subject)[2] - self._initial_com_z
            ),
            point_in_target_region=in_region,
            robot_left_offset_m=side_offset,
            correct_side=correct_side,
            support_surface_clearance_m=clearance,
            hanging=bool(
                in_region and correct_side and self._diagnostics["target_contact"]
                and clearance >= self.minimum_support_surface_clearance
            ),
        )

    def milestone_grasp_lift(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["execution_arm_grasp"]
            and self._diagnostics["lift_delta_m"] >= self.lift_clearance
        )

    def milestone_hanging(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["hanging"])

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["hanging"] and values["released"] and values["motion_settled"]

        )


@register_term("insert_withdraw_mug_removal")
class InsertWithdrawMugRemovalTerm(_MugRackBase):
    """Evaluate grasp, rack detachment, and table placement without an initial-region gate."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.withdraw_distance = float(params.get("withdraw_distance_m", 0.05))
        self.support_surface_height_tolerance = float(
            params.get("support_surface_height_tolerance_m", 0.03)
        )
        self.register_milestone("grasp", self.milestone_grasp)
        self.register_milestone("leave_rack", self.milestone_leave_rack, after=("grasp",))
        self.register_milestone(
            "place_on_support_surface", self.final_condition, after=("leave_rack",)
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_position = self.entity_root_position(scene, self.subject).clone()

    def prepare_update(self, scene) -> None:
        """Measure displacement and detachment without validating initial hanging geometry."""
        super().prepare_update(scene)
        displacement = float(self.distance(
            self.entity_root_position(scene, self.subject), self._initial_position
        ))
        self._diagnostics.update(
            withdraw_displacement_m=displacement,
            detached=bool(
                not self._diagnostics["target_contact"] and displacement >= self.withdraw_distance
            ),
            on_support_surface=self.is_on_surface(
                scene, self.scene, self.subject, self.support_surface,
                self._support_surface_bounds, self.support_surface_height_tolerance,
            ),
        )

    def milestone_grasp(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["execution_arm_grasp"])

    def milestone_leave_rack(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["execution_arm_contact"] and self._diagnostics["detached"])

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["detached"] and values["on_support_surface"] and values["released"]
            and values["motion_settled"]
        )


@register_term("transfer_extract_hold")
class TransferExtractHoldTerm(TaskTerm):
    """Extract or destack, finishing in the hand with the source left behind."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.observation = RigidTransferObservation(self, params)
        self.subject = self.observation.subject
        self.source_bounds = self.resolve_region_bounds(
            scene, self.observation.support, params.get("source_region")
        )
        self.final_clearance = positive(params.get("final_clearance_m", 0.025))
        self.retained = tuple(params.get("retained_objects", []))
        self.require_entities(*self.retained)
        self.register_milestone("grasped_at_source", self.milestone_grasped, 2)

    def sensor_requirements(self):
        return (*super().sensor_requirements(), *self.observation.sensors())

    def reset(self, scene) -> None:
        super().reset(scene)
        self.observation.reset(scene)
        self._retained_poses = {
            name: (self.entity_root_position(scene, name).clone(),
                   self.entity_root_orientation(scene, name).clone())
            for name in self.retained
        }
        self._retained_moved = False

    def prepare_update(self, scene) -> None:
        self.values = self.observation.observe(scene)
        self._retained_moved |= any(
            float((self.entity_root_position(scene, name) - position).norm()) > 0.025
            or float(self.quaternion_angular_distance(
                self.entity_root_orientation(scene, name), orientation
            )) > 0.25
            for name, (position, orientation) in self._retained_poses.items()
        )
        self._retained_moved |= not self.values["support_unchanged"]
        self.clearance = float(
            self.values["local_corners"][:, 2].min() - self.source_bounds[1][2]
        )
        corners = self.values["local_corners"]
        lower, upper = (bound.to(corners) for bound in self.source_bounds)
        center = corners.mean(dim=0)
        horizontal_center_inside = bool(
            (center[:2] >= lower[:2]).all() and (center[:2] <= upper[:2]).all()
        )
        source_relation = bool(
            horizontal_center_inside
            and corners[:, 2].max() >= lower[2]
            and self.clearance < 0.025
        )
        self._diagnostics = {
            "full_clearance_m": self.clearance,
            "retained_moved": self._retained_moved,
            "source_relation": source_relation,
        }

    def milestone_grasped(self, scene) -> bool:
        return self._diagnostics["source_relation"] and self.observation.held(scene)

    def final_condition(self, scene) -> bool:
        return bool(
            self.clearance >= self.final_clearance
            and not self._retained_moved
            and self.values["support_force_n"] <= 0.01
            and self.observation.held(scene) and self.values["settled"]
        )


__all__ = [
    "InsertWithdrawHandoverInsertionTerm",
    "InsertWithdrawInsertionTerm",
    "InsertWithdrawMugHangingTerm",
    "InsertWithdrawMugRemovalTerm",
    "InsertWithdrawWithdrawalHandoverTerm",
    "InsertWithdrawWithdrawalTerm",
    "TransferExtractHoldTerm",
]
