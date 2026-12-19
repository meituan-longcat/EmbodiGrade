"""Result-based success terms for the four C10 meeting-seat preparation steps."""

from __future__ import annotations

from functools import partial
from math import acos, asin, cos, fsum, pi, radians, sin, sqrt

import torch

from eva_sim.tasks.library.task_terms import SensorRequirement, TaskTerm, register_term

_STAGE_ROLES = ("nameplate", "pen", "bottle", "cup")


def _axis_observation(
    first: list[float], second: list[float], parallel: bool, planar: bool, minimum_cosine: float
) -> dict:
    """Measure heading separately from inclination when the constraint is planar."""
    dimensions = 2 if planar else 3
    first, second = first[:dimensions], second[:dimensions]
    denominator = sqrt(
        fsum(value * value for value in first) * fsum(value * value for value in second)
    )
    if denominator == 0:
        return {"angle_rad": None, "valid": False}
    cosine = fsum(a * b for a, b in zip(first, second, strict=True)) / denominator
    cosine = abs(cosine) if parallel else cosine
    return {
        "angle_rad": acos(max(-1.0, min(1.0, cosine))),
        "valid": cosine >= minimum_cosine,
    }


class _Placement:
    """Measure the current center, orientation, table support, and finger release."""

    def __init__(self, term: TaskTerm, subject: str, spec: dict) -> None:
        self.term, self.subject = term, subject
        self.target = spec["target"]
        self.target_link = spec.get("target_link")
        self.position_reference = spec.get("position_reference")
        self.orientation_reference = spec.get("orientation_reference", self.target)
        self.bounds = term.resolve_region_bounds(term.scene, self.target, spec["region"])
        self.axes = spec.get("axis_constraints", [])
        self.upright = spec.get("upright", False)
        self.upright_tolerance = float(spec.get("upright_tolerance_rad", radians(45)))
        self.horizontal_axis = spec.get("horizontal_axis")
        self.horizontal_tolerance = float(spec.get("horizontal_tolerance_rad", radians(30)))
        self.sensor = f"composite_c10_support_{subject}_{self.target}"
        term.require_entities(subject, self.target, self.orientation_reference)
        if self.position_reference is not None:
            term.require_entities(self.position_reference)

    def sensors(self) -> tuple[SensorRequirement, ...]:
        return (SensorRequirement(self.sensor, self.subject, (self.target,)),)

    def observe(self, scene) -> dict:
        """Use XY center tolerances and independent heading and inclination limits."""
        term = self.term
        center = term.entity_bounds_center_world(scene, term.scene, self.subject)
        if self.position_reference is None:
            point = term.world_points_in_entity_link_frame(
                scene, self.target, center, self.target_link
            )
        else:
            reference = term.entity_bounds_center_world(scene, term.scene, self.position_reference)
            inverse = center.new_tensor(term.scene.robot_base.quaternion_xyzw)
            inverse[:3] *= -1
            point = term.rotate_vector(inverse, center - reference)
        lower, upper = (bound.to(point) for bound in self.bounds)
        position_ok = bool(((point[:2] >= lower[:2]) & (point[:2] <= upper[:2])).all())
        orientation = term.entity_root_orientation(scene, self.subject)
        reference_orientation = term.entity_root_orientation(scene, self.orientation_reference)
        axes = [
            _axis_observation(
                term.rotate_vector(
                    orientation, orientation.new_tensor(item["subject_axis"])
                ).tolist(),
                term.rotate_vector(
                    reference_orientation, orientation.new_tensor(item["target_axis"])
                ).tolist(),
                item.get("mode", "aligned") == "parallel",
                item["planar"],
                float(item["min_cosine"]),
            )
            for item in self.axes
        ]
        up = term.rotate_vector(orientation, orientation.new_tensor([0.0, 0.0, 1.0]))
        upright_ok = not self.upright or float(up[2]) >= cos(self.upright_tolerance)
        horizontal_tilt = None
        horizontal_ok = True
        if self.horizontal_axis is not None:
            axis = term.rotate_vector(orientation, orientation.new_tensor(self.horizontal_axis))
            vertical_fraction = abs(float(axis[2])) / float(axis.norm())
            horizontal_tilt = asin(min(1.0, vertical_fraction))
            horizontal_ok = vertical_fraction <= sin(self.horizontal_tolerance)
        force = float(term.contact_force(scene, self.sensor))
        supported = force >= float(term.params.get("support_force_threshold_n", 0.01))
        released = term.is_released(scene, self.subject)
        relation = (
            position_ok and all(axis["valid"] for axis in axes) and upright_ok and horizontal_ok
        )
        return {
            "point_local_m": point.tolist(),
            "position_ok": position_ok,
            "axes": axes,
            "upright_ok": bool(upright_ok),
            "horizontal_tilt_rad": horizontal_tilt,
            "horizontal_ok": horizontal_ok,
            "relation_ok": relation,
            "support_force_n": force,
            "supported": supported,
            "released": released,
            "completed": relation and supported and released,
        }


def _cavity_capacity_fraction(profile: dict, surface_z: float, capacity_m3: float) -> float:
    """Integrate the authored polygonal cup cavity below a measured water surface."""
    sides = int(profile["polygon_sides"])
    factor = sides * sin(2 * pi / sides) / 6
    points = (
        (profile["floor_z_m"], profile["floor_radius_m"]),
        (profile["wall_top_z_m"], profile["wall_top_radius_m"]),
        (profile["rim_z_m"], profile["rim_radius_m"]),
    )
    volume = 0.0
    for (lo, r0), (hi, r1) in zip(points[:-1], points[1:], strict=True):
        end = min(surface_z, hi)
        if end > lo:
            radius = r0 + (r1 - r0) * (end - lo) / (hi - lo)
            volume += factor * (end - lo) * (r0 * r0 + r0 * radius + radius * radius)
    return volume / capacity_m3


def _particle_fill_observation(local, profile, particle_spacing, capacity_m3, minimum_fill):
    """Measure retained physical liquid volume inside the cup's tapered cavity."""
    z = local[:, 2]
    floor, wall, rim = (profile[key] for key in ("floor_z_m", "wall_top_z_m", "rim_z_m"))
    floor_radius, wall_radius, rim_radius = (
        profile[key] for key in ("floor_radius_m", "wall_top_radius_m", "rim_radius_m")
    )
    radius = torch.where(
        z <= wall,
        floor_radius + (z - floor) * (wall_radius - floor_radius) / (wall - floor),
        wall_radius + (z - wall) * (rim_radius - wall_radius) / (rim - wall),
    )
    inside = (z >= floor) & (z <= rim) & (local[:, :2].norm(dim=1) <= radius)
    count = int(inside.sum())
    volume = count * particle_spacing ** 3
    fraction = volume / capacity_m3
    return {
        "fill_capacity_fraction": fraction,
        "minimum_fill_capacity_fraction": minimum_fill,
        "fill_ok": count > 0 and fraction >= minimum_fill,
        "measurement": "particle_volume",
        "contained_particle_count": count,
        "contained_volume_ml": volume * 1e6,
    }


class _CupFill:
    """Observe the current water volume without motion, transfer-count, or spill gates."""

    def __init__(self, term: TaskTerm, params: dict, cup: str) -> None:
        self.term, self.cup = term, cup
        pour = params["pour"]
        self.liquid_id = pour["liquid_id"]
        spec = pour["cups"]["cup"]
        self.profile = spec["cavity_profile"]
        self.capacity_m3 = float(spec["capacity_ml"]) * 1e-6
        self.surface_sample_radius = float(spec["surface_sample_radius_m"])
        self.minimum_fill = float(spec["minimum_fill_capacity_fraction"])
        self.measurement = spec.get("measurement", "surface_height")
        self.particle_spacing = next(
            liquid.particle_spacing for liquid in term.scene.liquids
            if liquid.instance_id == self.liquid_id
        )
        term.require_entities(cup)

    def observe(self, scene) -> dict:
        """Return an unavailable fill measurement as an unsatisfied result."""
        if self.measurement == "particle_volume":
            position = self.term.entity_root_position(scene, self.cup)
            points = torch.as_tensor(
                scene.eva_liquid_positions[self.liquid_id],
                dtype=position.dtype, device=position.device,
            )
            local = self.term.world_points_in_entity_frame(scene, self.cup, points)
            return _particle_fill_observation(
                local, self.profile, self.particle_spacing, self.capacity_m3, self.minimum_fill
            )
        surface = scene.eva_liquid_surfaces[self.liquid_id]
        fraction = None
        if surface is not None:
            position = self.term.entity_root_position(scene, self.cup)
            points = torch.as_tensor(
                surface["points"], dtype=position.dtype, device=position.device
            )
            local = self.term.world_points_in_entity_frame(scene, self.cup, points)
            heights = local[:, 2][
                (local[:, :2].norm(dim=1) <= self.surface_sample_radius)
                & (local[:, 2] > self.profile["floor_z_m"] + 0.010)
                & (local[:, 2] < self.profile["rim_z_m"] + 0.020)
            ]
            if len(heights):
                fraction = _cavity_capacity_fraction(
                    self.profile, float(heights.quantile(0.5)), self.capacity_m3
                )
        return {
            "fill_capacity_fraction": fraction,
            "minimum_fill_capacity_fraction": self.minimum_fill,
            "fill_ok": fraction is not None and fraction >= self.minimum_fill,
        }


class _C10ResultTerm(TaskTerm):
    """Observe all relevant step results without activation-time or motion history."""

    def __init__(self, scene, robot, params: dict, stage: int | None) -> None:
        super().__init__(
            scene,
            robot,
            {**params, "required_stable_steps": params.get("required_stable_steps", 6)},
        )
        self.roles = params["roles"]
        self.require_entities(*self.roles.values())
        if len(set(self.roles.values())) != len(self.roles):
            raise ValueError("C10 roles must reference distinct scene instances")
        self.stage = stage
        self.stages = tuple(range(1, 5)) if stage is None else (stage,)
        self.placements = {
            role: _Placement(self, self.roles[role], params["destinations"][role])
            for index in self.stages
            for role in (_STAGE_ROLES[index - 1],)
        }
        self.contact_subjects.update(item.subject for item in self.placements.values())
        self.liquid = (
            _CupFill(self, params, self.roles["cup"])
            if 3 in self.stages or 4 in self.stages
            else None
        )

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return super().sensor_requirements() + tuple(
            sensor for placement in self.placements.values() for sensor in placement.sensors()
        )

    def prepare_update(self, scene) -> None:
        """Observe every selected result; the milestone chain only controls confirmation order."""
        placements = {role: placement.observe(scene) for role, placement in self.placements.items()}
        liquid = None if self.liquid is None else self.liquid.observe(scene)
        relations = {}
        for role in self.placements:
            if role == "nameplate":
                continue
            center = self.entity_bounds_center_world(scene, self.scene, self.roles[role])
            reference = self.entity_bounds_center_world(scene, self.scene, self.roles["nameplate"])
            inverse = center.new_tensor(self.scene.robot_base.quaternion_xyzw)
            inverse[:3] *= -1
            delta = self.rotate_vector(inverse, center - reference).tolist()
            valid = (
                delta[0] < 0
                if role == "pen"
                else (delta[1] < 0 if role == "bottle" else delta[1] > 0)
            )
            relations[role] = {"offset_robot_m": delta, "valid": valid}
        results = {
            stage: bool(
                placements[role]["completed"]
                and (role == "nameplate" or relations[role]["valid"])
                and (stage < 3 or liquid["fill_ok"])
            )
            for stage in self.stages
            for role in (_STAGE_ROLES[stage - 1],)
        }
        self._diagnostics = {
            "placements": placements,
            "liquid": liquid,
            "relations": relations,
            "phases": {f"phase_{stage}_complete": value for stage, value in results.items()},
            "phase_results": list(results.values()),
            "stage": self.stage,
        }

    def phase_condition(self, scene, *, stage: int) -> bool:
        """Read an observed step result without advancing any evaluation state."""
        del scene
        return self._diagnostics["phases"][f"phase_{stage}_complete"]

    def final_condition(self, scene) -> bool:
        del scene
        return all(self._diagnostics["phase_results"])


@register_term("composite_10_teaching_meeting")
class C10CompositeMeetingSeatsTerm(_C10ResultTerm):
    """Confirm four ordered milestones and the current final arrangement."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params, stage=None)
        previous = ()
        for stage in self.stages:
            name = f"phase_{stage}_complete"
            self.register_milestone(
                name,
                partial(self.phase_condition, stage=stage),
                int(params.get("phase_stable_steps", 6)),
                after=previous,
                visual_target=self.roles[_STAGE_ROLES[stage - 1]],
            )
            previous = (name,)


__all__ = [
    "C10CompositeMeetingSeatsTerm",
]
