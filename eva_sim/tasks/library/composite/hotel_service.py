"""Result-based success terms for the C07 mini-fridge task."""

from __future__ import annotations

from functools import partial
from math import degrees, radians

import torch

from eva_sim.tasks.base import _asset_local_bounds
from eva_sim.tasks.library.atom.pickplace import PoseStabilityWindow
from eva_sim.tasks.library.task_terms import SensorRequirement, TaskTerm, register_term


class _LidState:
    """Observe door clearance and closure without contact or motion-history gates."""

    def __init__(self, term: TaskTerm, subject: str, spec: dict) -> None:
        self.term = term
        self.subject = subject
        self.joints = tuple(spec["joints"])
        for joint in self.joints:
            term.require_joint(subject, joint["joint"])

    def observe(self, scene) -> dict:
        """Report current joint angles and release, without limiting joint speed."""
        joints = []
        for spec in self.joints:
            position, speed = self.term.joint_state(scene, self.subject, spec["joint"])
            closed = float(spec["closed_position"])
            threshold = spec.get("minimum_open_position")
            opened = False
            if threshold is not None:
                direction = 1.0 if threshold > closed else -1.0
                opened = direction * (position - threshold) >= 0
            joints.append(
                {
                    "joint": spec["joint"],
                    "position": position,
                    "angle_deg": degrees(position - closed),
                    "velocity": speed,
                    "opened": opened,
                    "closed": abs(position - closed) <= float(spec.get("tolerance", 0.03)),
                }
            )
        return {
            "opened": all(joint["opened"] for joint in joints),
            "closed": all(joint["closed"] for joint in joints),
            "released": self.term.is_released(scene, self.subject),
            "joints": joints,
        }


class _Placement:
    """Measure a bottle's placement, support, release, and pose stability."""

    def __init__(
        self,
        term: TaskTerm,
        subject: str,
        target: str,
        region: dict,
        *,
        relation: str = "inside",
        upright: bool = True,
        source: tuple | None = None,
    ) -> None:
        self.term = term
        self.subject = subject
        self.target = target
        self.relation = relation
        self.upright = upright
        self.source = source
        term.require_entities(subject, target)
        self.bounds = term.resolve_region_bounds(term.scene, target, region)
        obj = term.scene.entity(subject)
        self.minimum, self.maximum = _asset_local_bounds(obj.asset_id, obj.asset_path, obj.scale)
        self.containment_tolerance = float(term.params.get("containment_tolerance_m", 0.001))
        self.bottom_tolerance = float(term.params.get("bottom_height_tolerance_m", 0.01))
        self.sensor = f"composite_support_{subject}_{target}_root"
        self.window = PoseStabilityWindow(
            int(term.params.get("placement_motion_steps", 3)),
            float(term.params.get("position_stability_threshold_m", 0.003)),
            float(term.params.get("orientation_stability_threshold_rad", radians(3))),
        )

    def sensors(self) -> tuple[SensorRequirement, ...]:
        return (SensorRequirement(self.sensor, self.subject, (self.target,)),)

    def reset(self, scene) -> None:
        self.window.reset(
            self.term.entity_root_position(scene, self.subject),
            self.term.entity_root_orientation(scene, self.subject),
        )

    def _cylinder_bounds(self, scene) -> tuple[torch.Tensor, torch.Tensor]:
        """Bound circular cross-sections along the bottle axis in the target frame."""
        term = self.term
        orientation = term.entity_root_orientation(scene, self.subject)
        minimum = orientation.new_tensor(self.minimum)
        maximum = orientation.new_tensor(self.maximum)
        center = (minimum + maximum) / 2
        radius = ((maximum - minimum)[:2] / 2).max()
        ends = center.repeat(2, 1)
        ends[:, 2] = torch.stack((minimum[2], maximum[2]))
        world = term.entity_frame_points_in_world(scene, self.subject, ends)
        local = term.world_points_in_entity_frame(scene, self.target, world)
        target_orientation = term.entity_root_orientation(scene, self.target)
        inverse = target_orientation.clone()
        inverse[:3] *= -1
        axes = orientation.new_tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        axes = term.rotate_vector(inverse, term.rotate_vector(orientation, axes))
        # Circular sections avoid fictitious square corners when the bottle yaws.
        extent = radius * torch.sqrt((axes * axes).sum(dim=0))
        return local.amin(dim=0) - extent, local.amax(dim=0) + extent

    def geometry(self, scene) -> dict:
        """Report boundary errors and uprightness independently of support contacts."""
        term = self.term
        orientation = term.entity_root_orientation(scene, self.subject)
        lower, upper = (value.to(orientation) for value in self.bounds)
        if self.relation == "inside":
            minimum, maximum = self._cylinder_bounds(scene)
            horizontal = bool(
                (minimum[:2] >= lower[:2] - self.containment_tolerance).all()
                and (maximum[:2] <= upper[:2] + self.containment_tolerance).all()
            )
            height = bool(
                minimum[2] >= lower[2] - self.bottom_tolerance
                and maximum[2] <= upper[2] + self.containment_tolerance
            )
        else:
            center = orientation.new_tensor(
                [(a + b) / 2 for a, b in zip(self.minimum, self.maximum, strict=True)]
            )
            world = term.entity_frame_points_in_world(scene, self.subject, center)
            minimum = maximum = term.world_points_in_entity_frame(scene, self.target, world)
            horizontal = bool(((minimum[:2] >= lower[:2]) & (maximum[:2] <= upper[:2])).all())
            height = bool(minimum[2] >= lower[2] and maximum[2] <= upper[2])
        up = term.rotate_vector(orientation, orientation.new_tensor([0.0, 0.0, 1.0]))
        cosine = up[2] / up.norm()
        upright = not self.upright or bool(
            cosine >= float(term.params.get("upright_min_cosine", 0.95))
        )
        return {
            "minimum_local_m": minimum.tolist(),
            "maximum_local_m": maximum.tolist(),
            "lower_excess_m": (lower - minimum).clamp_min(0).tolist(),
            "upper_excess_m": (maximum - upper).clamp_min(0).tolist(),
            "bottom_height_error_m": float(minimum[2] - lower[2]),
            "tilt_deg": degrees(float(torch.acos(cosine.clamp(-1.0, 1.0)))),
            "horizontal_ok": horizontal,
            "height_ok": height,
            "upright": upright,
            "relation_ok": bool(horizontal and height and upright),
        }

    def relation_ok(self, scene) -> bool:
        return self.geometry(scene)["relation_ok"]

    def _source_left(self, scene) -> bool:
        if self.source is None:
            return True
        target, bounds = self.source
        center = self.term.entity_bounds_center_world(scene, self.term.scene, self.subject)
        local = self.term.world_points_in_entity_frame(scene, target, center)
        lower, upper = (value.to(local) for value in bounds)
        return not bool(((local >= lower) & (local <= upper)).all())

    def observe(self, scene) -> dict:
        """Observe the current result once; reading diagnostics never advances stability."""
        term = self.term
        self.window.update(
            term.entity_root_position(scene, self.subject),
            term.entity_root_orientation(scene, self.subject),
        )
        geometry = self.geometry(scene)
        supported = float(term.contact_force(scene, self.sensor)) > float(
            term.params.get("support_force_threshold_n", 0.01)
        )
        released = term.is_released(scene, self.subject)
        stability = self.window.diagnostics()
        source_left = self._source_left(scene)
        completed = bool(
            geometry["relation_ok"]
            and supported
            and released
            and stability["motion_settled"]
            and source_left
        )
        return {
            **geometry,
            "supported": supported,
            "released": released,
            "source_left": source_left,
            **stability,
            "completed": completed,
        }


def _initialize(term: TaskTerm, scene, robot, params: dict, subjects: list[str]) -> None:
    """Request finger contacts for release checks without arm-operation requirements."""
    TaskTerm.__init__(
        term,
        scene,
        robot,
        {**params, "required_stable_steps": params.get("required_stable_steps", 6)},
    )
    term.require_entities(*subjects)
    term.contact_subjects.update(subjects)
    term.phase_steps = int(params.get("phase_stable_steps", 6))


def _phase_condition(scene, *, term: TaskTerm, name: str) -> bool:
    del scene
    return bool(term._diagnostics["phases"][name])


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


def _sensors(term: TaskTerm, placements: tuple[_Placement, ...]) -> tuple[SensorRequirement, ...]:
    return TaskTerm.sensor_requirements(term) + tuple(
        sensor for placement in placements for sensor in placement.sensors()
    )


@register_term("composite_07_hotel_service")
class C07CompositePrepareGuestTrayTerm(TaskTerm):
    """Check opening, two bottle placements, and final door closure in order."""

    def __init__(self, scene, robot, params: dict) -> None:
        self.container = params["mini_fridge"]
        subjects = [self.container, params["cola"], params["water_bottle"]]
        _initialize(self, scene, robot, params, subjects)
        self.door = _LidState(self, self.container, params["door"])
        self.items = tuple(
            _Placement(self, subject, self.container, params["interior_region"])
            for subject in subjects[1:]
        )
        previous = ()
        for name, visual_target in zip(
            ("opened", "cola_placed", "water_bottle_placed", "closed"),
            (self.container, self.items[0].subject, self.items[1].subject, self.container),
            strict=True,
        ):
            _register(self, name, previous, visual_target)
            previous = (name,)

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return _sensors(self, self.items)

    def reset(self, scene) -> None:
        super().reset(scene)
        for item in self.items:
            item.reset(scene)

    def prepare_update(self, scene) -> None:
        """Observe every result without resetting measurements when a stage activates."""
        door = self.door.observe(scene)
        items = [item.observe(scene) for item in self.items]
        self._diagnostics = {
            "door": door,
            "items": items,
            "phases": {
                "opened": door["opened"] and door["released"],
                "cola_placed": items[0]["completed"],
                "water_bottle_placed": items[1]["completed"],
                "closed": door["closed"] and door["released"],
            },
        }

    def final_condition(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["phases"]["closed"]
            and all(item["completed"] for item in self._diagnostics["items"])
        )


__all__ = [
    "C07CompositePrepareGuestTrayTerm",
]
