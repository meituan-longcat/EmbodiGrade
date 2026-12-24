"""Result-based success terms for composite_09_public_cleaning."""

from __future__ import annotations

from functools import partial
from math import cos, radians

from eva_sim.tasks.library.task_terms import SensorRequirement, TaskTerm, register_term


class _Placement:
    """Observe the current hook engagement or supported dish placement."""

    def __init__(self, term: TaskTerm, subject: str, spec: dict) -> None:
        self.term, self.subject = term, subject
        self.target = spec["target"]
        self.relation = spec["relation"]
        term.require_entities(subject, self.target)
        self.bounds = term.resolve_region_bounds(term.scene, self.target, spec.get("region"))
        self.subject_point = spec.get("subject_point")
        self.axes = spec.get("axis_constraints", [])
        self.upright = bool(spec.get("upright", False))
        self.upright_min_cosine = float(term.params.get("upright_min_cosine", cos(radians(45))))
        self.support_threshold = float(term.params.get("support_force_threshold_n", 0.01))
        self.sensor = f"composite_support_{subject}_{self.target}_root"

    def sensors(self) -> tuple[SensorRequirement, ...]:
        return (SensorRequirement(self.sensor, self.subject, (self.target,)),)

    def observe(self, scene) -> dict:
        """Measure the result without handling history or a pose stability window."""
        term = self.term
        position = term.entity_root_position(scene, self.subject)
        if self.relation == "insertion":
            point = term.entity_frame_points_in_world(
                scene, self.subject, position.new_tensor(self.subject_point)
            )
        else:
            point = term.entity_bounds_center_world(scene, term.scene, self.subject)
        local = term.world_points_in_entity_frame(scene, self.target, point)
        lower, upper = (value.to(local) for value in self.bounds)
        dimensions = 3 if self.relation == "insertion" else 2
        geometry = bool(
            (
                (local[:dimensions] >= lower[:dimensions])
                & (local[:dimensions] <= upper[:dimensions])
            ).all()
        )

        orientation = term.entity_root_orientation(scene, self.subject)
        target_orientation = term.entity_root_orientation(scene, self.target)
        axis_ok = all(
            term.is_axis_aligned(
                term.rotate_vector(orientation, orientation.new_tensor(item["subject_axis"])),
                term.rotate_vector(target_orientation, orientation.new_tensor(item["target_axis"])),
                float(item["min_cosine"]),
            )
            for item in self.axes
        )
        upright = not self.upright or term.is_axis_aligned(
            term.rotate_vector(orientation, orientation.new_tensor([0.0, 0.0, 1.0])),
            orientation.new_tensor([0.0, 0.0, 1.0]),
            self.upright_min_cosine,
        )
        force = float(term.contact_force(scene, self.sensor))
        supported = force > self.support_threshold
        released = term.is_released(scene, self.subject)
        relation = geometry and axis_ok and upright
        placed = relation and supported
        return {
            "point_local_m": local.tolist(),
            "geometry_ok": geometry,
            "axis_ok": axis_ok,
            "upright_ok": upright,
            "relation_ok": relation,
            "support_force_n": force,
            "supported": supported,
            "released": released,
            "placed": placed,
            "completed": placed and released,
        }


def _initialize(term: TaskTerm, scene, robot, params: dict, subjects: list[str]) -> None:
    """Initialize result confirmation and finger sensors used only for release."""
    TaskTerm.__init__(
        term,
        scene,
        robot,
        {**params, "required_stable_steps": params.get("required_stable_steps", 6)},
    )
    term.phase_steps = int(params.get("phase_stable_steps", 6))
    term.contact_subjects.update(subjects)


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


@register_term("composite_09_public_cleaning")
class C09CompositeSortPackagingTerm(TaskTerm):
    """Confirm six ordered results and their current final arrangement."""

    def __init__(self, scene, robot, params: dict) -> None:
        names = ("wood_spoon", "pasta_server", "whisk", "wood_spatula", "plate", "bowl")
        _initialize(self, scene, robot, params, [params[name]["subject"] for name in names])
        self.items = {
            name: _Placement(self, params[name]["subject"], params[name]["destination"])
            for name in names
        }
        previous = ()
        for name in names:
            _register(self, name, previous, self.items[name].subject)
            previous = (name,)

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return super().sensor_requirements() + tuple(
            sensor for item in self.items.values() for sensor in item.sensors()
        )

    def prepare_update(self, scene) -> None:
        """Observe every result even while an earlier milestone remains incomplete."""
        states = {name: item.observe(scene) for name, item in self.items.items()}
        self._diagnostics = {
            "operations": states,
            "phases": {name: state["completed"] for name, state in states.items()},
        }

    def final_condition(self, scene) -> bool:
        del scene
        return all(state["completed"] for state in self._diagnostics["operations"].values())


__all__ = [
    "C09CompositeSortPackagingTerm",
]
