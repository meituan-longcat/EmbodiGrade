"""Result-based success terms for the C05 rice-cooking task."""

from __future__ import annotations

from functools import partial
from math import ceil, cos, degrees, pi

import torch

from eva_sim.tasks.base import _asset_local_bounds
from eva_sim.tasks.library.task_terms import SensorRequirement, TaskTerm, register_term


def _c05_required_count(total: int, fraction: float) -> int:
    """Return the minimum retained member count for one C05 group."""
    return max(1, ceil(total * fraction))


def _c05_contents_geometry(
    term: TaskTerm, scene, contents_id: str, liquid: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return grain spheres or published liquid particle centers with zero radii."""
    if liquid:
        centers = torch.as_tensor(scene.eva_liquid_positions[contents_id], dtype=torch.float32)
        return centers, torch.zeros_like(centers[:, 0])
    group = next(item for item in term.scene.object_groups if item.instance_id == contents_id)
    minimum, maximum = _asset_local_bounds(group.asset_id, group.asset_path)
    roots = term.object_group_root_positions(scene, contents_id)
    quaternions = scene[contents_id].data.body_link_quat_w.torch[0]
    local_center = roots.new_tensor(
        [(low + high) * 0.5 for low, high in zip(minimum, maximum, strict=True)]
    )
    radius = roots.new_tensor(
        max((high - low) * 0.5 for low, high in zip(minimum, maximum, strict=True))
    )
    centers = term.rotate_vector(quaternions, local_center.expand_as(roots)) + roots
    return centers, radius.expand(roots.shape[0])


def _c05_spheres_inside_profile(
    centers: torch.Tensor,
    radii: torch.Tensor,
    floor_z: float,
    rim_z: float,
    wall_profile: tuple[tuple[float, float], ...],
    tolerance: float,
) -> torch.Tensor:
    """Check whole spheres against a piecewise-linear radial wall profile."""
    meridian = torch.stack(
        (torch.linalg.vector_norm(centers[:, :2], dim=-1), centers[:, 2]), dim=-1
    )
    lower_z = centers[:, 2] - radii
    upper_z = centers[:, 2] + radii
    wall_distances = []
    profile_radius = torch.zeros_like(centers[:, 2])
    for index, (start, end) in enumerate(zip(wall_profile, wall_profile[1:], strict=False)):
        start = centers.new_tensor(start)
        end = centers.new_tensor(end)
        segment = end - start
        denominator = torch.dot(segment, segment)
        projection = ((meridian - start) * segment).sum(dim=-1) / denominator
        projection = projection.clamp(0.0, 1.0)
        nearest = start + projection.unsqueeze(-1) * segment
        wall_distances.append(torch.linalg.vector_norm(meridian - nearest, dim=-1))
        start_z, end_z = float(start[1]), float(end[1])
        in_segment = (centers[:, 2] >= start_z) & (centers[:, 2] <= end_z)
        segment_radius = start[0] + (centers[:, 2] - start_z) * segment[0] / segment[1]
        profile_radius = torch.where(in_segment, segment_radius, profile_radius)
        if index == 0:
            profile_radius = torch.where(centers[:, 2] < start_z, start[0], profile_radius)
        if index == len(wall_profile) - 2:
            profile_radius = torch.where(centers[:, 2] > end_z, end[0], profile_radius)
    nearest_wall = torch.stack(wall_distances, dim=-1).amin(dim=-1)
    return (
        (lower_z >= floor_z - tolerance)
        & (upper_z <= rim_z + tolerance)
        & (meridian[:, 0] <= profile_radius + tolerance)
        & (nearest_wall >= radii - tolerance)
    )


def _c05_contents_members_in_pot(
    term: TaskTerm,
    scene,
    contents_id: str,
    pot: str,
    profile: dict,
    liquid: bool = False,
) -> torch.Tensor:
    """Check grain spheres or liquid points against the tapered inner pot."""
    centers, radii = _c05_contents_geometry(term, scene, contents_id, liquid)
    local = term.world_points_in_entity_frame(scene, pot, centers)
    floor_z = float(profile.get("floor_z_m", 0.006))
    lower_radius = float(profile.get("floor_radius_m", 0.071))
    lower_transition_z = float(profile.get("lower_transition_z_m", 0.116))
    lower_transition_radius = float(profile["lower_transition_radius_m"])
    upper_transition_z = float(profile.get("upper_transition_z_m", 0.132))
    upper_radius = float(profile.get("rim_radius_m", 0.106))
    rim_z = float(profile.get("rim_z_m", 0.142))
    tolerance = float(profile.get("containment_tolerance_m", 0.0005))
    return _c05_spheres_inside_profile(
        local,
        radii,
        floor_z,
        rim_z,
        (
            (lower_radius, floor_z),
            (lower_transition_radius, lower_transition_z),
            (upper_radius, upper_transition_z),
            (upper_radius, rim_z),
        ),
        tolerance,
    )


class _C05Contents:
    """Count each material currently inside the pot against its reset population."""

    def __init__(
        self,
        term: TaskTerm,
        pot: str,
        params: dict,
        groups: tuple[str, ...],
        liquids: tuple[str, ...],
    ) -> None:
        self.term = term
        self.pot = pot
        self.profile = dict(params["pot_profile"])
        self.minimum_fraction = float(params.get("minimum_transfer_fraction", 0.5))
        self.materials = (
            *((group, False) for group in groups),
            *((item, True) for item in liquids),
        )
        self.total_counts: dict[str, int] = {}
        term.require_object_groups(*groups)
        available_liquids = {item.instance_id for item in term.scene.liquids}
        if not set(liquids) <= available_liquids:
            raise ValueError(f"Unknown C05 liquids: {sorted(set(liquids) - available_liquids)}")

    def reset(self, scene) -> None:
        self.total_counts = {
            material: len(_c05_contents_geometry(self.term, scene, material, liquid)[0])
            for material, liquid in self.materials
        }

    def observe(self, scene) -> dict:
        """Report current counts and fractions without using particle velocities."""
        result = {}
        for material, liquid in self.materials:
            members = _c05_contents_members_in_pot(
                self.term, scene, material, self.pot, self.profile, liquid
            )
            count = int(members.sum())
            total = self.total_counts[material]
            required = _c05_required_count(total, self.minimum_fraction)
            result[material] = {
                "in_pot_count": count,
                "total_count": total,
                "required_count": required,
                "fraction": count / total if total else 0.0,
                "passed": count >= required,
            }
        return result


class _C05PourResult:
    """Observe material transfer and a released cup returned to the table."""

    def __init__(self, term: TaskTerm, params: dict) -> None:
        self.term = term
        self.subject = str(params["subject"])
        self.target = str(params["target"])
        self.support = str(params["support_surface"])
        self.execution_arm = params.get("execution_arm")
        if self.execution_arm is not None:
            self.execution_arm = term.resolve_arm_name(term.robot, self.execution_arm)
        self.arm_used = self.execution_arm is None
        self.maximum_tilt = float(params.get("source_return_maximum_tilt_rad", pi / 4))
        self.support_threshold = float(params.get("support_force_threshold_n", 0.01))
        self.linear_velocity_threshold = float(
            params.get("source_return_linear_velocity_threshold_mps", 0.1)
        )
        self.angular_velocity_threshold = float(
            params.get("source_return_angular_velocity_threshold_radps", 1.0)
        )
        groups = (params["particle_group"],) if "particle_group" in params else ()
        liquids = (params["liquid_id"],) if "liquid_id" in params else ()
        self.contents = _C05Contents(term, self.target, params, groups, liquids)
        self.sensor = f"c05_support_{self.subject}_{self.support}"
        self.sensors = (SensorRequirement(self.sensor, self.subject, (self.support,)),)
        self.initial_position = torch.zeros(3)
        term.require_entities(self.subject, self.target, self.support)
        term.contact_subjects.add(self.subject)

    def reset(self, scene) -> None:
        self.initial_position = self.term.entity_root_position(scene, self.subject).detach().clone()
        self.arm_used = self.execution_arm is None
        self.contents.reset(scene)

    def observe(self, scene) -> dict:
        """Report transfer, cup offset, inclination, support, and release."""
        term = self.term
        if self.execution_arm is not None:
            self.arm_used |= term.is_arm_contact(
                scene, self.subject, self.execution_arm, grasp=True
            )
        offset = term.entity_root_position(scene, self.subject) - self.initial_position
        orientation = term.entity_root_orientation(scene, self.subject)
        up = term.rotate_vector(orientation, orientation.new_tensor([0.0, 0.0, 1.0]))
        cosine = up[2] / torch.linalg.vector_norm(up)
        tilt = float(torch.acos(cosine.clamp(-1.0, 1.0)))
        upright = bool(cosine >= cos(self.maximum_tilt))
        supported = float(term.contact_force(scene, self.sensor)) > self.support_threshold
        released = term.is_released(scene, self.subject)
        settled = term.is_motion_settled(
            scene, self.subject, self.linear_velocity_threshold, self.angular_velocity_threshold
        )
        returned = bool(upright and supported and released and settled)
        contents = self.contents.observe(scene)
        transferred = all(item["passed"] for item in contents.values())
        return {
            "contents": contents,
            "transferred": transferred,
            "cup_offset_xy_m": offset[:2].tolist(),
            "cup_tilt_deg": degrees(tilt),
            "cup_upright": upright,
            "cup_supported": supported,
            "cup_released": released,
            "cup_settled": settled,
            "cup_linear_velocity_threshold_mps": self.linear_velocity_threshold,
            "cup_angular_velocity_threshold_radps": self.angular_velocity_threshold,
            "cup_returned": returned,
            "execution_arm": self.execution_arm,
            "required_arm_used": self.arm_used,
            "completed": transferred and returned and self.arm_used,
        }


class _C05FixedCloseResult:
    """Observe lid closure and retained contents in the cooker-integrated bowl."""

    def __init__(self, term: TaskTerm, params: dict) -> None:
        self.term = term
        self.subject = str(params["subject"])
        self.joint = str(params["joint"])
        self.tolerance = float(params["tolerance"])
        self.velocity_threshold = float(params["velocity_threshold"])
        self.contents = _C05Contents(
            term, self.subject, params, tuple(params["particle_groups"]),
            tuple(params["liquid_ids"]),
        )
        self.sensors = ()
        term.require_joint(self.subject, self.joint)
        term.contact_subjects.add(self.subject)

    def reset(self, scene) -> None:
        self.contents.reset(scene)

    def observe(self, scene) -> dict:
        position, velocity = self.term.joint_state(scene, self.subject, self.joint)
        contents = self.contents.observe(scene)
        closed = abs(position) <= self.tolerance
        settled = abs(velocity) <= self.velocity_threshold
        released = self.term.is_released(scene, self.subject)
        retained = all(item["passed"] for item in contents.values())
        return {
            "joint_position_rad": position, "joint_velocity_radps": velocity,
            "closed": closed, "settled": settled, "released": released,
            "contents": contents, "retained": retained,
            "completed": bool(closed and settled and released and retained),
        }


class _C05StartResult:
    """Observe a new start-button activation and release independently of other steps."""

    def __init__(self, term: TaskTerm, params: dict) -> None:
        self.term = term
        self.subject = str(params["subject"])
        self.joint = str(params["joint"])
        self.sensors = ()
        term.require_joint(self.subject, self.joint)
        term.contact_subjects.add(self.subject)
        self.previous_on = False
        self.activation_observed = False

    def reset(self, scene) -> None:
        self.previous_on = self.term.entity_behavior_state(scene, self.subject, "is_on")
        self.activation_observed = False

    def observe(self, scene) -> dict:
        on = self.term.entity_behavior_state(scene, self.subject, "is_on")
        pressed = self.term.entity_behavior_state(scene, self.subject, "pressed")
        if on and not self.previous_on:
            self.activation_observed = True
        self.previous_on = on
        position, velocity = self.term.joint_state(scene, self.subject, self.joint)
        released = self.term.is_released(scene, self.subject)
        returned = position >= -0.0007 and abs(velocity) < 0.01
        return {
            "indicator_on": on, "button_pressed": pressed,
            "activation_observed": self.activation_observed,
            "button_position_m": position, "button_velocity_mps": velocity,
            "released": released, "button_returned": returned,
            "completed": bool(
                on and self.activation_observed and not pressed and released and returned
            ),
        }


class _C05ResultTerm(TaskTerm):
    """Share result milestones between standalone phases and the full sequence."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(
            scene,
            robot,
            {**params, "required_stable_steps": params.get("required_stable_steps", 6)},
        )
        self.phases = (self.phase_class(self, params),)
        self.phase_names = (self.phase_name,)
        self._register_phases(params)

    def _register_phases(self, params: dict) -> None:
        previous = ()
        for index, name in enumerate(self.phase_names):
            self.register_milestone(
                name,
                partial(self._phase_completed, index=index),
                int(params.get("phase_stable_steps", 6)),
                after=previous,
                visual_target=self.phases[index].subject,
            )
            previous = (name,)

    def _phase_completed(self, scene, *, index: int) -> bool:
        del scene
        return bool(self._diagnostics["phases"][index]["completed"])

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return super().sensor_requirements() + tuple(
            sensor for phase in self.phases for sensor in phase.sensors
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        for phase in self.phases:
            phase.reset(scene)

    def prepare_update(self, scene) -> None:
        """Observe every result so earlier blocking cannot discard later outcomes."""
        observations = [phase.observe(scene) for phase in self.phases]
        active = next(
            (
                index + 1
                for index, name in enumerate(self.phase_names)
                if self._milestones[name].first_step is None
            ),
            None,
        )
        self._diagnostics = {
            "active_phase": active,
            "phases": observations,
            "final_state": all(item["completed"] for item in observations),
        }

    def final_condition(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["final_state"])


@register_term("composite_05_fixed_pot_cooking_sequence")
class C05FixedPotCookingSequenceTerm(_C05ResultTerm):
    """Check configured pours into a fixed bowl, lid closure, and start-button press."""

    def __init__(self, scene, robot, params: dict) -> None:
        TaskTerm.__init__(self, scene, robot, params)
        pours = tuple(_C05PourResult(self, spec) for spec in params["pour_stages"])
        self.phases = (
            *pours, _C05FixedCloseResult(self, params["closing"]),
            _C05StartResult(self, params["starting"]),
        )
        self.phase_names = (
            *(f"pour_{index + 1}_completed" for index in range(len(pours))),
            "lid_closed", "cooking_started",
        )
        self._register_phases(params)


__all__ = [
    "C05FixedPotCookingSequenceTerm",
]
