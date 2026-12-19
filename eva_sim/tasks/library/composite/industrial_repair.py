"""Independent success terms for composite_08_industrial_repair."""

from __future__ import annotations

from functools import partial
from math import fsum, radians, sqrt

import torch

from eva_sim.tasks.library.atom.pickplace import PoseStabilityWindow
from eva_sim.tasks.library.task_terms import SensorRequirement, TaskTerm, register_term


class _JointState:
    """Observe opening clearance and closed position without operation evidence."""

    def __init__(self, term: TaskTerm, subject: str, spec: dict) -> None:
        self.term, self.subject, self.joint = (term, subject, spec["joint"])
        term.require_joint(subject, self.joint)
        self.open_position = spec.get("minimum_open_position")
        self.closed_position = float(spec["closed_position"])
        self.tolerance = float(spec.get("tolerance", 0.02))
        self.velocity = float(spec.get("velocity_threshold", 0.05))

    def observe(self, scene) -> dict:
        position, speed = self.term.joint_state(scene, self.subject, self.joint)
        settled = self.term.is_joint_settled(speed, self.velocity)
        opened = False
        if self.open_position is not None:
            direction = 1.0 if self.open_position > self.closed_position else -1.0
            opened = direction * (position - self.open_position) >= 0 and settled
        return {
            "position": position,
            "velocity": speed,
            "opened": opened,
            "closed": abs(position - self.closed_position) <= self.tolerance and settled,
            "released": self.term.is_released(scene, self.subject),
        }


class _Placement:
    """Observe current placement geometry and stability independently of handling."""

    def __init__(
        self,
        term: TaskTerm,
        subject: str,
        target: str,
        region: dict,
        relation: str = "inside",
        target_link: str | None = None,
        upright: bool = False,
        subject_point=None,
        axis_constraints: tuple = (),
        source: tuple | None = None,
        position_reference: str | None = None,
        support_required: bool = False,
    ) -> None:
        self.term, self.subject, self.target = (term, subject, target)
        term.require_entities(subject, target)
        if subject == target:
            raise ValueError("A placement subject must differ from its target")
        if term.scene.entity(subject).fixed:
            raise ValueError("Composite placement subjects must be dynamic")
        if target_link is not None:
            term.require_link(target, target_link)
        self.bounds = term.resolve_region_bounds(term.scene, target, region)
        self.target_link, self.relation = (target_link, relation)
        self.upright, self.source = (upright, source)
        self.position_reference = position_reference
        self.support_required = support_required or relation in {"on", "insertion"}
        if position_reference is not None:
            term.require_entities(position_reference)
        self.subject_point = None if subject_point is None else torch.tensor(subject_point)
        self.axes = axis_constraints
        for item in self.axes:
            if item.get("mode", "aligned") not in {"aligned", "parallel"}:
                raise ValueError("Axis mode must be aligned or parallel")
            if not 0 < float(item.get("min_cosine", 0.9)) <= 1:
                raise ValueError("Axis minimum cosine must lie in (0, 1]")
            for key in ("subject_axis", "target_axis"):
                axis = torch.tensor(item[key], dtype=torch.float32)
                if axis.shape != (3,) or not torch.isfinite(axis).all() or axis.norm() == 0:
                    raise ValueError("Insertion axes must contain three finite nonzero coordinates")
        if self.subject_point is not None and (
            self.subject_point.shape != (3,) or not torch.isfinite(self.subject_point).all()
        ):
            raise ValueError("subject_point must contain three finite coordinates")
        self.sensor = f"composite_support_{subject}_{target}_{target_link or 'root'}"
        self.window = PoseStabilityWindow(
            int(term.params.get("placement_motion_steps", 3)),
            float(term.params.get("position_stability_threshold_m", 0.003)),
            float(term.params.get("orientation_stability_threshold_rad", radians(3))),
        )
        self.containment_tolerance = float(term.params.get("containment_tolerance_m", 0.002))
        if self.containment_tolerance < 0:
            raise ValueError("containment_tolerance_m must be nonnegative")

    def sensors(self) -> tuple[SensorRequirement, ...]:
        return (
            (SensorRequirement(self.sensor, self.subject, (self.target,)),)
            if self.support_required
            else ()
        )

    def reset(self, scene) -> None:
        self.window.reset(
            self.term.entity_root_position(scene, self.subject),
            self.term.entity_root_orientation(scene, self.subject),
        )

    def _in_source(self, scene) -> bool:
        target, bounds, link = self.source
        center = self.term.entity_bounds_center_world(scene, self.term.scene, self.subject)
        local = self.term.world_points_in_entity_link_frame(scene, target, center, link)
        lower, upper = (value.to(local) for value in bounds)
        return bool(((local >= lower) & (local <= upper)).all())

    def relation_ok(self, scene) -> bool:
        term = self.term
        corners = term.entity_bounds_corners_world(scene, term.scene, self.subject)
        local = term.world_points_in_entity_link_frame(
            scene, self.target, corners, self.target_link
        )
        lower, upper = (value.to(local) for value in self.bounds)
        if self.relation == "inside":
            geometry = term.is_entity_fully_within_region(
                scene,
                term.scene,
                self.subject,
                self.target,
                self.bounds,
                margin=-self.containment_tolerance,
                target_link=self.target_link,
            )
        elif self.relation == "insertion":
            point = term.entity_link_frame_points_in_world(
                scene, self.subject, self.subject_point.to(local)
            )
            point = term.world_points_in_entity_link_frame(
                scene, self.target, point, self.target_link
            )
            geometry = bool(((point >= lower) & (point <= upper)).all())
        elif self.position_reference is not None:
            centers = torch.stack(
                (
                    term.entity_bounds_center_world(scene, term.scene, self.subject),
                    term.entity_bounds_center_world(scene, term.scene, self.target),
                )
            )
            relative = term.world_points_in_entity_frame(scene, self.position_reference, centers)
            delta = relative[0] - relative[1]
            geometry = bool(((delta >= lower) & (delta <= upper)).all())
        else:
            geometry = (
                term.is_entity_within_region(
                    scene, term.scene, self.subject, self.target, self.bounds
                )
                if self.target_link is None
                else bool(((local.mean(0) >= lower) & (local.mean(0) <= upper)).all())
            )
        orientation = term.entity_root_orientation(scene, self.subject)
        _, target_orientation = term.entity_link_pose(scene, self.target, self.target_link)
        axis_ok = all(
            term.is_axis_parallel(
                term.rotate_vector(orientation, orientation.new_tensor(item["subject_axis"])),
                term.rotate_vector(target_orientation, orientation.new_tensor(item["target_axis"])),
                float(item.get("min_cosine", 0.9)),
            )
            if item.get("mode", "aligned") == "parallel"
            else term.is_axis_aligned(
                term.rotate_vector(orientation, orientation.new_tensor(item["subject_axis"])),
                term.rotate_vector(target_orientation, orientation.new_tensor(item["target_axis"])),
                float(item.get("min_cosine", 0.9)),
            )
            for item in self.axes
        )
        upright = not self.upright or term.is_axis_aligned(
            term.rotate_vector(orientation, orientation.new_tensor([0.0, 0.0, 1.0])),
            orientation.new_tensor([0.0, 0.0, 1.0]),
            float(term.params.get("upright_min_cosine", 0.95)),
        )
        return bool(geometry and axis_ok and upright)

    def observe(self, scene) -> dict:
        term = self.term
        self.window.update(
            term.entity_root_position(scene, self.subject),
            term.entity_root_orientation(scene, self.subject),
        )
        support = not self.support_required or float(
            term.contact_force(scene, self.sensor)
        ) > float(term.params.get("support_force_threshold_n", 0.01))
        released = term.is_released(scene, self.subject)
        relation = self.relation_ok(scene)
        settled = self.window.diagnostics()["motion_settled"]
        source_left = self.source is None or not self._in_source(scene)
        placed = relation and support and settled
        return {
            "relation_ok": relation,
            "supported": support,
            "released": released,
            "source_left": source_left,
            "placed": placed,
            **self.window.diagnostics(),
        }


def _initialize(term: TaskTerm, scene, robot, params: dict, subjects: list[str]) -> None:
    """Initialize one lifecycle and explicit arm selectors for all handled objects."""
    if len(set(subjects)) != len(subjects):
        raise ValueError("Composite semantic roles require distinct handled instances")
    arm = params.get("execution_arm", "either")
    arms = {subject: arm for subject in subjects}
    arms.update(params.get("subject_arms", {}))
    TaskTerm.__init__(
        term,
        scene,
        robot,
        {
            **params,
            "subjects": subjects,
            "subject_arms": arms,
            "required_stable_steps": params.get("required_stable_steps", 10),
        },
    )
    term.phase_steps = int(params.get("phase_stable_steps", 3))
    if term.phase_steps < 1:
        raise ValueError("phase_stable_steps must be positive")


def _phase_condition(scene, *, term: TaskTerm, name: str) -> bool:
    del scene
    return term._diagnostics["phases"][name]


def _register(
    term: TaskTerm,
    name: str,
    after: tuple[str, ...] = (),
    visual_target: str | None = None,
) -> None:
    term.register_milestone(
        name,
        partial(_phase_condition, term=term, name=name),
        term.phase_steps,
        after=after,
        visual_target=visual_target,
    )


def _sensors(
    term: TaskTerm,
    placements: tuple[_Placement, ...],
    extra: tuple[SensorRequirement, ...] = (),
) -> tuple[SensorRequirement, ...]:
    sensors = TaskTerm.sensor_requirements(term)
    return tuple(
        dict.fromkeys(
            (
                *sensors,
                *extra,
                *(sensor for p in placements for sensor in p.sensors()),
            )
        )
    )


def _hole_segment_geometry(
    center: list[float],
    axis: list[float],
    segment: list[list[float]],
    hole_radius: float,
    hole_thickness: float,
    hook_radius: float,
    radial_tolerance: float,
    endpoint_tolerance: float,
) -> dict:
    """Measure hook penetration at both hole faces with tolerances in meters."""
    direction = [b - a for a, b in zip(*segment, strict=True)]
    length = sqrt(fsum(value * value for value in direction))
    denominator = fsum(a * b for a, b in zip(direction, axis, strict=True))
    if abs(denominator) <= 1e-8:
        return {
            "intersection_parameters": [None, None],
            "radial_errors_m": [None, None],
            "endpoint_excess_m": [None, None],
            "rod_projection_radius_m": None,
            "engaged": False,
        }
    projected_radius = hook_radius * length / abs(denominator)
    parameters, radial_errors, endpoint_errors = [], [], []
    for offset in (-hole_thickness / 2, hole_thickness / 2):
        plane = [a + offset * b for a, b in zip(center, axis, strict=True)]
        delta = [a - b for a, b in zip(plane, segment[0], strict=True)]
        parameter = fsum(a * b for a, b in zip(delta, axis, strict=True)) / denominator
        radial = [
            start + parameter * step - face
            for start, step, face in zip(segment[0], direction, plane, strict=True)
        ]
        axial = fsum(a * b for a, b in zip(radial, axis, strict=True))
        radial = [a - axial * b for a, b in zip(radial, axis, strict=True)]
        parameters.append(parameter)
        radial_errors.append(
            sqrt(fsum(value * value for value in radial)) + projected_radius - hole_radius
        )
        endpoint_errors.append(max(-parameter, parameter - 1, 0.0) * length)
    return {
        "intersection_parameters": parameters,
        "radial_errors_m": radial_errors,
        "endpoint_excess_m": endpoint_errors,
        "rod_projection_radius_m": projected_radius,
        "engaged": all(error <= radial_tolerance for error in radial_errors)
        and all(error <= endpoint_tolerance for error in endpoint_errors),
    }


def _bin_geometry(
    center: list[float],
    lower: list[float],
    upper: list[float],
    xy_tolerance: float,
) -> dict:
    """Check the tool's center of mass against the bin's horizontal region."""
    center_inside = all(
        lower[i] - xy_tolerance <= center[i] <= upper[i] + xy_tolerance for i in range(2)
    )
    return {
        "center_local_m": center,
        "center_in_bin": center_inside,
        "relation_ok": center_inside,
    }


class _HoleEngagement:
    """Observe the current hole-and-hook geometry independently of handling."""

    def __init__(self, term: TaskTerm, subject: str, spec: dict) -> None:
        self.term = term
        self.subject = subject
        hole, hook = spec["hole"], spec["hook"]
        self.target = hook["target"]
        term.require_entities(subject, self.target)
        self.hole_center = list(hole["center"])
        axis_length = sqrt(fsum(value * value for value in hole["axis"]))
        self.hole_axis = [value / axis_length for value in hole["axis"]]
        self.hole_radius = float(hole["radius_m"])
        self.hole_thickness = float(hole["thickness_m"])
        self.segment = hook["segment"]
        self.hook_radius = float(hook["radius_m"])
        self.tolerance = float(spec.get("geometry_tolerance_m", 0.003))
        self.endpoint_tolerance = float(spec.get("hook_endpoint_tolerance_m", 0.005))

    def observe(self, scene) -> dict:
        """Report radial and endpoint errors in the tool's local hole frame."""
        position = self.term.entity_root_position(scene, self.subject)
        world = self.term.entity_link_frame_points_in_world(
            scene, self.target, position.new_tensor(self.segment)
        )
        local = self.term.world_points_in_entity_frame(scene, self.subject, world)
        center = self.term.entity_link_frame_points_in_world(
            scene, self.subject, position.new_tensor(self.hole_center)
        )
        return {
            "hole_center_world": center.tolist(),
            **_hole_segment_geometry(
                self.hole_center,
                self.hole_axis,
                local.tolist(),
                self.hole_radius,
                self.hole_thickness,
                self.hook_radius,
                self.tolerance,
                self.endpoint_tolerance,
            ),
        }


class _HangingResult:
    """Measure a supported, released, stable tool engaged with its assigned hook."""

    def __init__(self, term: TaskTerm, spec: dict) -> None:
        self.term = term
        self.subject = spec["subject"]
        self.engagement = _HoleEngagement(term, self.subject, spec)
        self.support_sensor = f"c08_hanging_support_{self.subject}_{self.engagement.target}"
        self.support_threshold = float(spec["support_force_threshold_n"])
        self.window = PoseStabilityWindow(
            int(term.params.get("placement_motion_steps", 3)),
            float(term.params.get("position_stability_threshold_m", 0.003)),
            float(term.params.get("orientation_stability_threshold_rad", radians(3))),
        )

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return (SensorRequirement(self.support_sensor, self.subject, (self.engagement.target,)),)

    def reset(self, scene) -> None:
        self.window.reset(
            self.term.entity_root_position(scene, self.subject),
            self.term.entity_root_orientation(scene, self.subject),
        )

    def observe(self, scene) -> dict:
        """Report current hanging results without activation-time or lift requirements."""
        self.window.update(
            self.term.entity_root_position(scene, self.subject),
            self.term.entity_root_orientation(scene, self.subject),
        )
        geometry = self.engagement.observe(scene)
        force = float(self.term.contact_force(scene, self.support_sensor))
        released = self.term.is_released(scene, self.subject)
        stability = self.window.diagnostics()
        supported = force > self.support_threshold
        return {
            "subject": self.subject,
            "hole": geometry,
            "engaged": geometry["engaged"],
            "support_force_n": force,
            "supported": supported,
            "released": released,
            **stability,
            "completed": bool(
                geometry["engaged"] and supported and released and stability["motion_settled"]
            ),
        }


class _BinResult:
    """Check a released, stable tool whose horizontal center is inside its bin."""

    def __init__(self, term: TaskTerm, spec: dict) -> None:
        self.term = term
        self.subject = spec["subject"]
        destination = spec["destination"]
        self.target = destination["target"]
        self.target_link = destination.get("target_link")
        term.require_entities(self.subject, self.target)
        self.bounds = term.resolve_region_bounds(term.scene, self.target, destination["region"])
        self.xy_tolerance = float(spec.get("containment_tolerance_m", 0.005))
        self.window = PoseStabilityWindow(
            int(term.params.get("placement_motion_steps", 3)),
            float(term.params.get("position_stability_threshold_m", 0.003)),
            float(term.params.get("orientation_stability_threshold_rad", radians(3))),
        )

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return ()

    def reset(self, scene) -> None:
        self.window.reset(
            self.term.entity_root_position(scene, self.subject),
            self.term.entity_root_orientation(scene, self.subject),
        )

    def geometry(self, scene) -> dict:
        """Report horizontal COM containment without asset-bounds or depth checks."""
        center = self.term.entity_com_position(scene, self.subject)
        local = self.term.world_points_in_entity_link_frame(
            scene, self.target, center, self.target_link
        )
        lower, upper = self.bounds
        return _bin_geometry(
            local.tolist(),
            lower.tolist(),
            upper.tolist(),
            self.xy_tolerance,
        )

    def observe(self, scene) -> dict:
        """Report horizontal-center containment, release, and pose stability."""
        self.window.update(
            self.term.entity_root_position(scene, self.subject),
            self.term.entity_root_orientation(scene, self.subject),
        )
        geometry = self.geometry(scene)
        released = self.term.is_released(scene, self.subject)
        stability = self.window.diagnostics()
        return {
            **geometry,
            "released": released,
            **stability,
            "completed": bool(
                geometry["relation_ok"] and released and stability["motion_settled"]
            ),
        }


@register_term("composite_08_industrial_repair")
class C08CompositePrepareRepairStationTerm(TaskTerm):
    """Evaluate six ordered results and their current final arrangement."""

    def __init__(self, scene, robot, params: dict) -> None:
        names = (
            "hammer_hanging",
            "wrench_hanging",
            "electrical_tape_hanging",
            "tape_measure_bin",
            "utility_knife_bin",
            "nut_bin",
        )
        TaskTerm.__init__(
            self,
            scene,
            robot,
            {**params, "required_stable_steps": params.get("required_stable_steps", 6)},
        )
        self.phase_steps = int(params.get("phase_stable_steps", 6))
        self.operations = {
            name: (
                _HangingResult(self, params[name])
                if name.endswith("_hanging")
                else _BinResult(self, params[name])
            )
            for name in names
        }
        self.contact_subjects.update(operation.subject for operation in self.operations.values())
        previous = ()
        for name in names:
            _register(self, name, previous, self.operations[name].subject)
            previous = (name,)

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return super().sensor_requirements() + tuple(
            sensor
            for operation in self.operations.values()
            for sensor in operation.sensor_requirements()
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        for operation in self.operations.values():
            operation.reset(scene)

    def prepare_update(self, scene) -> None:
        """Observe every result without discarding actions done before stage activation."""
        states = {name: operation.observe(scene) for name, operation in self.operations.items()}
        self._diagnostics = {
            "operations": states,
            "phases": {name: state["completed"] for name, state in states.items()},
        }

    def final_condition(self, scene) -> bool:
        del scene
        return all(state["completed"] for state in self._diagnostics["operations"].values())


class _LidState:
    """Observe all independent flap joints as one lid state."""

    def __init__(self, term: TaskTerm, subject: str, spec: dict) -> None:
        self.term, self.subject = (term, subject)
        self.joints = tuple(_JointState(term, subject, joint) for joint in spec["joints"])

    def observe(self, scene) -> dict:
        joints = [joint.observe(scene) for joint in self.joints]
        return {
            "opened": all(joint["opened"] for joint in joints),
            "closed": all(joint["closed"] for joint in joints),
            "released": self.term.is_released(scene, self.subject),
            "joints": joints,
        }


def _placement(term: TaskTerm, container: str, spec: dict) -> _Placement:
    return _Placement(
        term,
        spec["subject"],
        container,
        spec["region"],
        relation="inside",
        upright=bool(spec.get("upright", False)),
    )


__all__ = [
    "C08CompositePrepareRepairStationTerm",
]
