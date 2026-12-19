"""Rigid-object handover task terms."""

from __future__ import annotations

from typing import Any

import torch

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import RigidTransferObservation, TaskTerm, register_term


@register_term("handover_place_at_position")
class HandoverPlaceAtPositionTerm(TaskTerm):
    """Evaluate an ordered handover and placement within a world-XY destination box."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.require_entities(self.subject)
        self.support_surface = str(params["support_surface"])
        self.require_entities(self.support_surface)
        if self.support_surface == self.subject:
            raise ValueError("Handover subject and support surface must be distinct")
        if scene.entity(self.subject).fixed:
            raise ValueError("Handover subject cannot be fixed")
        self.donor_arm = self.resolve_arm_name(robot, params["donor_arm"])
        self.receiver_arm = self.resolve_arm_name(robot, params["receiver_arm"])
        if self.donor_arm == self.receiver_arm:
            raise ValueError("Handover requires distinct donor and receiver arms")
        self.contact_subjects.add(self.subject)
        self.destination_xy = torch.tensor(params["destination_xy"], dtype=torch.float32)
        if self.destination_xy.shape != (2,) or not torch.isfinite(self.destination_xy).all():
            raise ValueError("destination_xy must contain two finite coordinates")
        self.destination_xy_tolerance = torch.tensor(
            params.get("destination_xy_tolerance_m", [0.07, 0.07]), dtype=torch.float32
        )
        if (
            self.destination_xy_tolerance.shape != (2,)
            or not torch.isfinite(self.destination_xy_tolerance).all()
            or not (self.destination_xy_tolerance > 0).all()
        ):
            raise ValueError(
                "destination_xy_tolerance_m must contain two finite positive half-widths"
            )
        self.lift_clearance = float(params.get("lift_clearance_m", 0.02))
        self.support_surface_height_tolerance = float(
            params.get("support_surface_height_tolerance_m", 0.03)
        )
        self.linear_velocity_threshold = float(params.get("linear_velocity_threshold_mps", 0.08))
        self.angular_velocity_threshold = float(params.get("angular_velocity_threshold_radps", 0.8))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            self.lift_clearance < 0
            or self.support_surface_height_tolerance < 0
            or self.linear_velocity_threshold < 0
            or self.angular_velocity_threshold < 0
        ):
            raise ValueError("Handover thresholds must be nonnegative")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "donor_lift", self.milestone_donor_lift, int(params.get("lift_stable_steps", 1))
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
            "place",
            self.milestone_place,
            int(params.get("place_stable_steps", 1)),
            after=("receiver_takeover",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._support_surface_bounds = self.resolve_region_bounds(
            self.scene, self.support_surface, None
        )
        self._initial_com_z = float(self.entity_com_position(scene, self.subject)[2])

    def prepare_update(self, scene) -> None:
        """Cache handover contacts, lift height, and final placement observations."""
        center = self.entity_bounds_center_world(scene, self.scene, self.subject)
        destination = self.destination_xy.to(center)
        xy_error = (center[:2] - destination).abs()
        donor_contact = self.is_arm_contact(scene, self.subject, self.donor_arm)
        receiver_contact = self.is_arm_contact(scene, self.subject, self.receiver_arm)
        self._diagnostics = {
            "donor_grasp": self.is_arm_contact(scene, self.subject, self.donor_arm, grasp=True),
            "donor_contact": donor_contact,
            "receiver_contact": receiver_contact,
            "receiver_grasp": self.is_arm_contact(
                scene, self.subject, self.receiver_arm, grasp=True
            ),
            "lift_delta_m": float(
                self.entity_com_position(scene, self.subject)[2] - self._initial_com_z
            ),
            "destination_xy_distance_m": float(self.distance(center[:2], destination)),
            "destination_xy_error_m": xy_error.tolist(),
            "destination_xy_tolerance_m": self.destination_xy_tolerance.tolist(),
            "at_destination": bool((xy_error <= self.destination_xy_tolerance.to(center)).all()),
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

    def milestone_place(self, scene) -> bool:
        return self.final_condition(scene)

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["at_destination"]
            and values["on_support_surface"]
            and values["released"]
            and values["motion_settled"]

        )


@register_term("transfer_handover_hold")
class TransferHandoverHoldTerm(TaskTerm):
    """Donor lift, simultaneous hand contact, then a held receiver-only finish."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.observation = RigidTransferObservation(self, params)
        self.subject = self.observation.subject
        self.donor = self.resolve_arm_name(robot, params["donor_arm"])
        self.receiver = self.resolve_arm_name(robot, params["receiver_arm"])
        if self.donor == self.receiver:
            raise ValueError("Handover arms must differ")
        self.keep_upright = params.get("keep_upright", False)
        self.register_milestone("donor_lift", self.milestone_donor_lift, 2)
        self.register_milestone("shared_grasp", self.milestone_shared, 2, after=("donor_lift",))

    def sensor_requirements(self):
        return (*super().sensor_requirements(), *self.observation.sensors())

    def reset(self, scene) -> None:
        super().reset(scene)
        self.observation.reset(scene)
        self._upright_violation = False

    def prepare_update(self, scene) -> None:
        self.values = self.observation.observe(scene)
        self._upright_violation |= self.keep_upright and self.values["axis_up_cosine"] < 0.85
        self._diagnostics = {
            "upright_violation": self._upright_violation,
            "lifted": self.values["lifted"],
        }

    def milestone_donor_lift(self, scene) -> bool:
        return self.values["lifted"] and self.observation.held(scene, self.donor)

    def milestone_shared(self, scene) -> bool:
        return bool(
            self.values["lifted"] and self.observation.held(scene, self.donor)
            and self.observation.held(scene, self.receiver)
        )

    def final_condition(self, scene) -> bool:
        return bool(
            not self._upright_violation
            and self.values["final_lifted"]
            and self.values["settled"]
            and self.values["support_force_n"] <= 0.01
            and self.observation.held(scene, self.receiver)
            and not self.is_arm_contact(scene, self.subject, self.donor)
        )


__all__ = [
    "HandoverPlaceAtPositionTerm",
    "TransferHandoverHoldTerm",
]
