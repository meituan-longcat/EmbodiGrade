"""C01: pack cola, biscuit, and cup into an initially open box, then close it."""

from __future__ import annotations

from functools import partial
from math import radians

import torch

from eva_sim.tasks.library.atom.pickplace import PoseStabilityWindow
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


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


def _register(term: TaskTerm, name: str, visual_target: str | None = None) -> None:
    term.register_milestone(
        name,
        partial(_phase_condition, term=term, name=name),
        term.phase_steps,
        visual_target=visual_target,
    )


@register_term("composite_01_logistics")
class C01CompositePackOrderTerm(TaskTerm):
    """Evaluate stable, released products inside the closed C01 box."""

    def __init__(self, scene, robot, params: dict) -> None:
        self.container = params["container"]
        self.products = tuple(params[name] for name in ("cola", "biscuit", "cup"))
        _initialize(self, scene, robot, params, [self.container, *self.products])
        self.lid = _LidState(self, self.container, params["lid"])
        self.placements = {
            subject: _placement(
                self,
                self.container,
                {"subject": subject, "region": params["interior_region"]},
            )
            for subject in self.products
        }
        for name, visual_target in zip(
            ("cola_placed", "biscuit_placed", "cup_placed", "closed"),
            (*self.products, self.container),
            strict=True,
        ):
            _register(self, name, visual_target)

    def reset(self, scene) -> None:
        super().reset(scene)
        for placement in self.placements.values():
            placement.reset(scene)

    def prepare_update(self, scene) -> None:
        joint = self.lid.observe(scene)
        placements = {
            subject: placement.observe(scene)
            for subject, placement in self.placements.items()
        }
        items = [{"inside": item["relation_ok"], **item} for item in placements.values()]
        phase_names = ("cola_placed", "biscuit_placed", "cup_placed")
        phases = {
            name: placements[subject]["placed"] and placements[subject]["released"]
            for subject, name in zip(self.products, phase_names, strict=True)
        }
        phases["closed"] = joint["closed"] and joint["released"]
        self._diagnostics = {
            "phases": phases,
            "joint": joint,
            "items": items,
            "placements": placements,
        }

    def final_condition(self, scene) -> bool:
        del scene
        return (
            self._diagnostics["joint"]["closed"]
            and self._diagnostics["joint"]["released"]
            and all(item["placed"] and item["released"] for item in self._diagnostics["items"])
        )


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
    "C01CompositePackOrderTerm",
]
