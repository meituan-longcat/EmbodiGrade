"""Directed tabletop displacement with continuous support and retained-object checks."""

from __future__ import annotations

import math

import torch

from eva_sim.tasks.library.task_terms import (
    SensorRequirement,
    TaskTerm,
    positive,
    register_term,
    vector3,
)


class _TransferSurfaceTerm(TaskTerm):
    """Share contact, lifting, and release checks for surface actions."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = params["subject"]
        self.support = params["support_surface"]
        self.require_entities(self.subject, self.support)
        if self.scene.entity(self.subject).fixed:
            raise ValueError("Surface-motion subject must be dynamic")
        self.contact_subjects.add(self.subject)
        self.bounds = self.resolve_region_bounds(
            self.scene, self.support, params.get("support_region")
        )
        self.sensor = "transfer_subject_support"
        self.local_axis = vector3(params.get("local_axis", [0, 0, 1]))
        self.max_lift = positive(params.get("max_lift_m", 0.03))
        self.support_force_threshold = positive(
            params.get("support_force_threshold_n", 0.01)
        )
        self.upright_axis_sign = params.get("upright_axis_sign")
        if self.upright_axis_sign is not None:
            self.upright_axis_sign = int(self.upright_axis_sign)
            if self.upright_axis_sign not in {-1, 1}:
                raise ValueError("upright_axis_sign must be 1 or -1")
        self.upright_axis_cosine_min = float(
            params.get("upright_axis_cosine_min", 0.8)
        )
        if not 0.0 < self.upright_axis_cosine_min <= 1.0:
            raise ValueError("upright_axis_cosine_min must be in (0, 1]")
        self.register_milestone("operated", self.milestone_operated, 2)

    def sensor_requirements(self):
        return (
            *super().sensor_requirements(),
            SensorRequirement(self.sensor, self.subject, (self.support,)),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self.initial_position = self.entity_root_position(scene, self.subject).clone()
        self.initial_orientation = self.entity_root_orientation(scene, self.subject).clone()
        self._unsupported_steps = 0
        self._violated = False
        self._violation_frame = None
        self._violation_reasons: list[str] = []
        self._initial_support_local_position = self.world_points_in_entity_frame(
            scene, self.support, self.initial_position
        )

    def _orientation_ok(self, axis_up_cosine: float) -> bool:
        return self.upright_axis_sign is None or (
            self.upright_axis_sign * axis_up_cosine >= self.upright_axis_cosine_min
        )

    def _record_violation(self, reason: str) -> None:
        if reason not in self._violation_reasons:
            self._violation_reasons.append(reason)
        if self._violation_frame is None:
            self._violation_frame = self._step

    def _prepare_common(self, scene) -> dict:
        position = self.entity_root_position(scene, self.subject)
        orientation = self.entity_root_orientation(scene, self.subject)
        support_local_position = self.world_points_in_entity_frame(
            scene, self.support, position
        )
        lift_m = float(
            support_local_position[2] - self._initial_support_local_position[2]
        )
        support_force = float(self.contact_force(scene, self.sensor))
        self._unsupported_steps = self.stable_counter(
            self._unsupported_steps, support_force <= self.support_force_threshold
        )
        if lift_m > self.max_lift:
            self._record_violation("max_lift_exceeded")
        self._violated = bool(self._violation_reasons)
        axis = self.rotate_vector(orientation, self.local_axis.to(orientation))
        return {
            "position_delta": position - self.initial_position,
            "orientation": orientation,
            "support_local_position": support_local_position,
            "lift_m": lift_m,
            "unsupported_steps": self._unsupported_steps,
            "support_force_n": support_force,
            "supported": support_force > self.support_force_threshold,
            "axis_up_cosine": float(axis[2]),
            "released": self.is_released(scene, self.subject),
            "settled": self.is_motion_settled(scene, self.subject, 0.04, 0.5),
        }

    def _terminal_supported(self, values: dict) -> bool:
        position = values["support_local_position"]
        lower, upper = (bound.to(position) for bound in self.bounds)
        return bool(
            (position[:2] >= lower[:2]).all()
            and (position[:2] <= upper[:2]).all()
            and values["supported"]
            and self._orientation_ok(values["axis_up_cosine"])
        )

    def milestone_operated(self, scene) -> bool:
        return self.motion_ok and not self._violated and self.is_subject_arm_satisfied(self.subject)

    def final_condition(self, scene) -> bool:
        return bool(
            self.motion_ok
            and not self._violated
            and self._terminal_supported(self.values)
            and self.values["released"]
            and self.values["settled"]
        )


@register_term("transfer_surface_slide")
class TransferSurfaceSlideTerm(_TransferSurfaceTerm):
    """Move an object along a support direction and leave it settled."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.direction = vector3(params["direction"])
        if abs(float(self.direction[2])) > 1e-6:
            raise ValueError("Slide direction must be horizontal")
        self.min_distance = positive(params.get("min_distance_m", 0.06))
        self.max_distance = params.get("max_distance_m")
        if self.max_distance is not None:
            self.max_distance = positive(self.max_distance)
            if self.max_distance < self.min_distance:
                raise ValueError("max_distance_m must be at least min_distance_m")
        self.cross_track = positive(params.get("cross_track_tolerance_m", 0.06))

    def prepare_update(self, scene) -> None:
        self.values = self._prepare_common(scene)
        delta = self.values["position_delta"]
        self.along = float(delta @ self.direction.to(delta))
        self.cross = float((delta - self.along * self.direction.to(delta))[:2].norm())
        in_range = self.along >= self.min_distance and (
            self.max_distance is None or self.along <= self.max_distance
        )
        self.motion_ok = in_range and self.cross <= self.cross_track
        self._diagnostics = {
            "along_m": self.along,
            "cross_track_m": self.cross,
            "lift_m": self.values["lift_m"],
            "unsupported_steps": self.values["unsupported_steps"],
            "support_violation": self._violated,
            "violation_frame": self._violation_frame,
            "violation_reasons": list(self._violation_reasons),
            "supported": self.values["supported"],
        }


@register_term("transfer_surface_yaw")
class TransferSurfaceYawTerm(_TransferSurfaceTerm):
    """Rotate an object on its support and leave it settled."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.heading = vector3(params["heading_axis"])
        self.min_yaw = math.radians(float(params.get("min_yaw_deg", 60.0)))
        self.max_yaw = math.radians(float(params.get("max_yaw_deg", 126.0)))
        self.max_center_drift = positive(params.get("max_center_drift_m", 0.06))
        if not 0.0 < self.min_yaw <= self.max_yaw <= math.pi:
            raise ValueError("Yaw thresholds must satisfy 0 < min_yaw_deg <= max_yaw_deg <= 180")

    def reset(self, scene) -> None:
        super().reset(scene)
        self.initial_heading = self.rotate_vector(
            self.initial_orientation, self.heading.to(self.initial_orientation)
        )

    def prepare_update(self, scene) -> None:
        self.values = self._prepare_common(scene)
        orientation = self.values["orientation"]
        heading = self.rotate_vector(orientation, self.heading.to(orientation))
        first, last = self.initial_heading[:2], heading[:2]
        self.yaw = float(torch.atan2(first[0] * last[1] - first[1] * last[0], first @ last).abs())
        delta = self.values["position_delta"]
        self.center_drift = float(delta[:2].norm())
        self.motion_ok = (
            self.min_yaw <= self.yaw <= self.max_yaw
            and self.center_drift <= self.max_center_drift
        )
        self._diagnostics = {
            "yaw_rad": self.yaw,
            "center_drift_m": self.center_drift,
            "lift_m": self.values["lift_m"],
            "unsupported_steps": self.values["unsupported_steps"],
            "support_violation": self._violated,
            "violation_frame": self._violation_frame,
            "violation_reasons": list(self._violation_reasons),
            "supported": self.values["supported"],
        }


__all__ = [
    "TransferSurfaceSlideTerm",
    "TransferSurfaceYawTerm",
]
