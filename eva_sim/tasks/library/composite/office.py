"""Independent success terms for composite_06_office."""

from __future__ import annotations

from functools import partial
from math import radians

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


def _sensors(term: TaskTerm, placements: tuple[_Placement, ...]) -> tuple:
    sensors = TaskTerm.sensor_requirements(term)
    return tuple(dict.fromkeys((*sensors, *(s for p in placements for s in p.sensors()))))


class _OrderedDrawerOperation:
    """Track one directed drawer operation independently of milestone state."""

    def __init__(
        self,
        term: TaskTerm,
        drawer: str,
        spec: dict,
        target_state: str,
        minimum_displacement: float,
    ) -> None:
        self.term = term
        self.state = _JointState(term, drawer, spec)
        self.drawer = drawer
        self.spec = spec
        self.target_state = target_state
        self.minimum_displacement = float(minimum_displacement)
        self.initial_position = 0.0
        self.open_direction = 0.0
        self.maximum_open_progress = 0.0
        self.maximum_displacement = 0.0
        self.previous_displacement = 0.0
        self.motion_contacted = False
        self.started_step = None
        self.closure_enabled = False

    def reset(self, scene) -> None:
        self.initial_position, _ = self.term.joint_state(scene, self.drawer, self.spec["joint"])
        closed_position = float(self.spec["closed_position"])
        open_position = float(self.spec["minimum_open_position"])
        self.open_direction = 0.0 if open_position == closed_position else (
            float(open_position > closed_position) * 2.0 - 1.0
        )
        self.maximum_open_progress = 0.0
        self.maximum_displacement = 0.0
        self.previous_displacement = 0.0
        self.motion_contacted = False
        self.started_step = None
        self.closure_enabled = abs(self.initial_position - closed_position) > self.state.tolerance

    def observe(self, scene) -> dict:
        state = self.state.observe(scene)
        position, velocity = self.term.joint_state(scene, self.drawer, self.spec["joint"])
        open_progress = max(
            0.0, self.open_direction * (position - self.initial_position)
        )
        self.maximum_open_progress = max(self.maximum_open_progress, open_progress)
        if self.target_state == "open":
            progress = open_progress
        else:
            self.closure_enabled |= self.maximum_open_progress >= self.minimum_displacement
            furthest_open_position = (
                self.initial_position + self.open_direction * self.maximum_open_progress
            )
            progress = (
                max(
                    0.0,
                    self.open_direction
                    * (furthest_open_position - position),
                )
                if self.closure_enabled
                else 0.0
            )
        if progress > self.previous_displacement + 1e-6:
            self.motion_contacted |= self.term.is_subject_arm_satisfied(self.drawer)
            if self.started_step is None:
                self.started_step = self.term._step
        self.previous_displacement = max(self.previous_displacement, progress)
        self.maximum_displacement = max(self.maximum_displacement, progress)
        reached = state["opened"] if self.target_state == "open" else state["closed"]
        moved = self.maximum_displacement >= self.minimum_displacement
        return {
            "target_state": self.target_state,
            "position": position,
            "velocity": velocity,
            "reached": reached,
            "moved": moved,
            "motion_contacted": self.motion_contacted,
            "operated": reached and moved and self.motion_contacted,
            "released": state["released"],
            "started_step": self.started_step,
        }


class _OrderedPlacementOperation:
    """Track contact-driven movement into one placement destination."""

    def __init__(self, term: TaskTerm, placement: _Placement, minimum_displacement: float) -> None:
        self.term = term
        self.placement = placement
        self.subject = placement.subject
        self.minimum_displacement = float(minimum_displacement)
        self.initial_position = None
        self.maximum_displacement = 0.0
        self.previous_displacement = 0.0
        self.motion_contacted = False
        self.started_step = None

    def reset(self, scene) -> None:
        self.initial_position = self.term.entity_root_position(scene, self.subject).detach().clone()
        self.maximum_displacement = 0.0
        self.previous_displacement = 0.0
        self.motion_contacted = False
        self.started_step = None

    def observe(self, scene) -> dict:
        placement = self.placement.observe(scene)
        position = self.term.entity_root_position(scene, self.subject)
        displacement = float(self.term.distance(position, self.initial_position))
        if displacement > self.previous_displacement + 1e-6:
            self.motion_contacted |= self.term.is_subject_arm_satisfied(self.subject)
            if self.started_step is None:
                self.started_step = self.term._step
        self.previous_displacement = max(self.previous_displacement, displacement)
        self.maximum_displacement = max(self.maximum_displacement, displacement)
        moved = self.maximum_displacement >= self.minimum_displacement
        operated = moved and self.motion_contacted and placement["placed"]
        return {
            **placement,
            "moved": moved,
            "motion_contacted": self.motion_contacted,
            "operated": operated,
            "started_step": self.started_step,
            "maximum_displacement_m": self.maximum_displacement,
            "minimum_displacement_m": self.minimum_displacement,
        }


@register_term("composite_06_office")
class C06CompositeStoreStationeryTerm(TaskTerm):
    """Evaluate the ordered upper and middle drawer stationery task."""

    def __init__(self, scene, robot, params: dict) -> None:
        self.drawer = params["drawer"]
        self.black_pen = params["black_pen"]
        self.eraser = params["eraser"]
        _initialize(
            self, scene, robot, params, [self.drawer, self.black_pen, self.eraser]
        )
        item_displacement = float(params.get("minimum_displacement_m", 0.02))
        drawer_displacement = float(params.get("drawer_minimum_displacement_m", 0.08))
        upper = params["upper_drawer"]
        middle = params["middle_drawer"]
        self.operations = {
            "open_upper": _OrderedDrawerOperation(
                self, self.drawer, upper["motion"], "open", drawer_displacement
            ),
            "black_pen": _OrderedPlacementOperation(
                self,
                _Placement(
                    self,
                    self.black_pen,
                    self.drawer,
                    upper["interior_region"],
                    target_link=upper["link"],
                    support_required=True,
                ),
                item_displacement,
            ),
            "close_upper": _OrderedDrawerOperation(
                self, self.drawer, upper["motion"], "closed", drawer_displacement
            ),
            "open_middle": _OrderedDrawerOperation(
                self, self.drawer, middle["motion"], "open", drawer_displacement
            ),
            "eraser": _OrderedPlacementOperation(
                self,
                _Placement(
                    self,
                    self.eraser,
                    self.drawer,
                    middle["interior_region"],
                    target_link=middle["link"],
                    support_required=True,
                ),
                item_displacement,
            ),
            "close_middle": _OrderedDrawerOperation(
                self, self.drawer, middle["motion"], "closed", drawer_displacement
            ),
        }
        self.items = (
            self.operations["black_pen"].placement,
            self.operations["eraser"].placement,
        )
        for name, after, target in (
            ("upper_opened", (), self.drawer),
            ("black_pen_stored", ("upper_opened",), self.black_pen),
            ("upper_closed", ("black_pen_stored",), self.drawer),
            ("middle_opened", ("upper_closed",), self.drawer),
            ("eraser_stored", ("middle_opened",), self.eraser),
            ("middle_closed", ("eraser_stored",), self.drawer),
        ):
            _register(self, name, after, target)

    def sensor_requirements(self):
        return _sensors(self, self.items)

    def reset(self, scene) -> None:
        super().reset(scene)
        for operation in self.operations.values():
            operation.reset(scene)
        for item in self.items:
            item.reset(scene)

    def prepare_update(self, scene) -> None:
        states = {
            "open_upper": self.operations["open_upper"].observe(scene),
            "black_pen": self.operations["black_pen"].observe(scene),
            "close_upper": self.operations["close_upper"].observe(scene),
            "open_middle": self.operations["open_middle"].observe(scene),
            "eraser": self.operations["eraser"].observe(scene),
            "close_middle": self.operations["close_middle"].observe(scene),
        }
        self._diagnostics = {
            "operations": states,
            "items": [states["black_pen"], states["eraser"]],
            "phases": {
                "upper_opened": states["open_upper"]["operated"]
                and states["open_upper"]["released"],
                "black_pen_stored": states["black_pen"]["operated"]
                and states["black_pen"]["released"],
                "upper_closed": states["close_upper"]["operated"]
                and states["close_upper"]["released"],
                "middle_opened": states["open_middle"]["operated"]
                and states["open_middle"]["released"],
                "eraser_stored": states["eraser"]["operated"]
                and states["eraser"]["released"],
                "middle_closed": states["close_middle"]["operated"]
                and states["close_middle"]["released"],
            },
        }

    def final_condition(self, scene) -> bool:
        del scene
        operations = self._diagnostics["operations"]
        return bool(
            operations["close_upper"]["reached"]
            and operations["close_upper"]["released"]
            and operations["close_middle"]["reached"]
            and operations["close_middle"]["released"]
            and all(item["placed"] and item["released"] for item in self._diagnostics["items"])
        )


__all__ = [
    "C06CompositeStoreStationeryTerm",
]
