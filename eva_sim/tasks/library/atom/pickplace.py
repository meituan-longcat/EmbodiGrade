"""Pick-and-place task terms."""

from __future__ import annotations

from collections import deque
from functools import cache, partial
from math import radians
from typing import Any

import numpy as np
import torch
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull

from eva_sim.content import OBJECTS, Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import (
    SensorRequirement,
    TaskTerm,
    register_term,
)


class PoseStabilityWindow:
    """Measure the longest stable suffix, counting intervals rather than samples."""

    def __init__(self, steps: int, position_threshold: float, orientation_threshold: float):
        if steps < 1 or position_threshold <= 0 or not 0 < orientation_threshold <= torch.pi:
            raise ValueError("Pose stability requires positive steps, distance, and angle <= pi")
        self.steps = steps
        self.position_threshold = position_threshold
        self.orientation_threshold = orientation_threshold
        self.positions = deque(maxlen=steps + 1)
        self.orientations = deque(maxlen=steps + 1)
        self.stable_steps = 0
        self.position_span = 0.0
        self.orientation_span = 0.0

    def reset(self, position: torch.Tensor, orientation: torch.Tensor) -> None:
        """Seed the window with the reset pose; inputs have shapes [3] and [4]."""
        self.positions.clear()
        self.orientations.clear()
        self.stable_steps = 0
        self.position_span = self.orientation_span = 0.0
        self.update(position, orientation)

    def update(self, position: torch.Tensor, orientation: torch.Tensor) -> None:
        """Append one world pose and measure all pairs, including out-and-back motion."""
        self.positions.append(position.detach().to(dtype=torch.float64).clone())
        quaternion = orientation.detach().to(dtype=torch.float64)
        self.orientations.append(quaternion / quaternion.norm())
        positions = torch.stack(tuple(self.positions))
        orientations = torch.stack(tuple(self.orientations))
        distances = (positions[:, None] - positions[None, :]).norm(dim=-1)
        # Quaternion sign does not change orientation; normalization avoids acos drift.
        angles = 2 * torch.acos((orientations @ orientations.T).abs().clamp(0, 1))
        self.position_span = float(distances.max())
        self.orientation_span = float(angles.max())
        invalid = torch.triu(
            (distances > self.position_threshold) | (angles > self.orientation_threshold),
            diagonal=1,
        ).any(dim=1)
        indices = torch.arange(len(self.positions), device=position.device)
        last_invalid_start = int(torch.where(invalid, indices, -1).max())
        self.stable_steps = len(self.positions) - last_invalid_start - 2

    def diagnostics(self) -> dict:
        """Return motion measurements without advancing the window."""
        return {
            "position_span_m": self.position_span,
            "orientation_span_rad": self.orientation_span,
            "pose_stable_steps": self.stable_steps,
            "motion_settled": self.stable_steps >= self.steps,
        }


class _PickPlaceTerm(TaskTerm):
    """Share pose stability while preserving placement and historical task constraints."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.position_stability_threshold = float(
            params.get("position_stability_threshold_m", 0.003)
        )
        self.orientation_stability_threshold = float(
            params.get("orientation_stability_threshold_rad", radians(3))
        )
        self._pose_windows: dict[str, PoseStabilityWindow] = {}
        self._placement_steps = 0
        self._placement_valid = False

    def reset(self, scene) -> None:
        super().reset(scene)
        self._placement_steps = 0
        self._placement_valid = False
        self._pose_windows = {
            subject: PoseStabilityWindow(
                self.required_stable_steps,
                self.position_stability_threshold,
                self.orientation_stability_threshold,
            )
            for subject in self.contact_subjects
        }
        for subject, window in self._pose_windows.items():
            window.reset(
                self.entity_root_position(scene, subject),
                self.entity_root_orientation(scene, subject),
            )

    def update(self, scene) -> None:
        for subject, window in self._pose_windows.items():
            window.update(
                self.entity_root_position(scene, subject),
                self.entity_root_orientation(scene, subject),
            )
        super().update(scene)

    def advance_stability(self) -> int:
        """Intersect placement duration with pose stability, without a second waiting window."""
        self._placement_steps = self.stable_counter(
            self._placement_steps, self._placement_valid
        )
        return min(self._placement_steps, *(w.stable_steps for w in self._pose_windows.values()))

    def stability_thresholds(self) -> dict:
        return {
            "position_stability_threshold_m": self.position_stability_threshold,
            "orientation_stability_threshold_rad": self.orientation_stability_threshold,
        }


@register_term("pickplace_on_target")
class PickPlaceOnTargetTerm(_PickPlaceTerm):
    """Evaluate one entity being grasped, transported, and stably placed."""

    APPROACH_DISTANCE_M = 0.19
    APPROACH_STABLE_STEPS = 3
    LIFT_HEIGHT_M = 0.05
    LIFT_STABLE_STEPS = 3
    RELEASE_FORCE_THRESHOLD = 0.05
    REQUIRED_STABLE_STEPS = 10
    SUPPORT_FORCE_THRESHOLD = 0.01
    STATIONARY_OBJECT_POSITION_TOLERANCE_M = 0.01
    STATIONARY_OBJECT_ORIENTATION_TOLERANCE_RAD = radians(10)

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject_id = str(params.get("subject", ""))
        self.destination_id = str(params.get("destination", ""))
        instance_ids = {obj.instance_id for obj in scene.objects}
        referenced = {self.subject_id, self.destination_id} - {""}
        if not referenced <= instance_ids or self.subject_id == self.destination_id:
            raise ValueError(f"Task {scene.task_id!r} references invalid pickplace entities")
        if next(obj for obj in scene.objects if obj.instance_id == self.subject_id).fixed:
            raise ValueError(f"Task {scene.task_id!r} pickplace subject cannot be fixed")
        self.stationary_objects = tuple(str(item) for item in params.get("stationary_objects", ()))
        if len(set(self.stationary_objects)) != len(self.stationary_objects):
            raise ValueError("stationary_objects must contain unique entities")
        if not set(self.stationary_objects) <= instance_ids:
            raise ValueError(
                f"Task {scene.task_id!r} references invalid stationary_objects"
            )
        if self.subject_id in self.stationary_objects:
            raise ValueError("pickplace subject cannot be stationary_objects")
        self.stationary_object_position_tolerance = float(
            params.get(
                "stationary_object_position_tolerance_m",
                self.STATIONARY_OBJECT_POSITION_TOLERANCE_M,
            )
        )
        self.stationary_object_orientation_tolerance = float(
            params.get(
                "stationary_object_orientation_tolerance_rad",
                self.STATIONARY_OBJECT_ORIENTATION_TOLERANCE_RAD,
            )
        )
        if (
            self.stationary_object_position_tolerance < 0
            or not 0 <= self.stationary_object_orientation_tolerance <= torch.pi
        ):
            raise ValueError("Stationary object tolerances are invalid")
        self.contact_subjects.add(self.subject_id)
        self.approach_distance = float(params.get("approach_distance_m", self.APPROACH_DISTANCE_M))
        self.approach_stable_steps = int(
            params.get("approach_stable_steps", self.APPROACH_STABLE_STEPS)
        )
        self.lift_height = float(params.get("lift_height_m", self.LIFT_HEIGHT_M))
        self.lift_stable_steps = int(params.get("lift_stable_steps", self.LIFT_STABLE_STEPS))
        self.lift_contact_history_steps = int(params.get("lift_contact_history_steps", 5))
        if self.lift_contact_history_steps < 1:
            raise ValueError("lift_contact_history_steps must be positive")
        self.support_force_threshold = float(
            params.get("support_force_threshold_n", self.SUPPORT_FORCE_THRESHOLD)
        )
        self.release_force_threshold = float(
            params.get("release_force_threshold_n", self.RELEASE_FORCE_THRESHOLD)
        )
        self.required_stable_steps = int(
            params.get("required_stable_steps", self.REQUIRED_STABLE_STEPS)
        )
        self._step = 0
        self._succeeded = False
        self._stable_steps = 0
        self._diagnostics: dict[str, Any] = {}
        self._initial_position = torch.zeros(3)
        self._stationary_initial_poses: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._stationary_object_max_errors: dict[str, dict[str, float]] = {}
        self._stationary_objects_ok = True
        self._stationary_objects_failed = False
        self._destination_bounds = self.resolve_region_bounds(scene, self.destination_id, None)
        self._contact_window: deque[bool] = deque(maxlen=self.lift_contact_history_steps)
        self.register_milestone("approach", self.milestone_approach, self.approach_stable_steps)
        self.register_milestone(
            "lift", self.milestone_lift, self.lift_stable_steps, after=("approach",)
        )
        self.register_milestone(
            "place", self.milestone_place, int(params.get("place_stable_steps", 1)), after=("lift",)
        )

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return (
            *super().sensor_requirements(),
            SensorRequirement(
                "pickplace_subject_destination", self.subject_id, (self.destination_id,)
            ),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._step = 0
        self._succeeded = False
        self._stable_steps = 0
        self._diagnostics = {}
        self._initial_position = self.entity_com_position(scene, self.subject_id).detach().clone()
        self._stationary_initial_poses = {
            object_id: (
                self.entity_root_position(scene, object_id).detach().clone(),
                self.entity_root_orientation(scene, object_id).detach().clone(),
            )
            for object_id in self.stationary_objects
        }
        self._stationary_object_max_errors = {
            object_id: {"position_m": 0.0, "orientation_rad": 0.0}
            for object_id in self.stationary_objects
        }
        self._stationary_objects_ok = True
        self._stationary_objects_failed = False
        self._contact_window.clear()

    def _update_stationary_objects(self, scene) -> tuple[bool, dict[str, dict[str, Any]]]:
        """Latch an episode failure when a configured object leaves its reset pose."""
        diagnostics = {}
        current_ok = True
        for object_id, (initial_position, initial_orientation) in (
            self._stationary_initial_poses.items()
        ):
            position_error = float(
                self.distance(self.entity_root_position(scene, object_id), initial_position)
            )
            orientation_error = float(
                self.quaternion_angular_distance(
                    self.entity_root_orientation(scene, object_id), initial_orientation
                )
            )
            passed = self.is_pose_within_tolerance(
                position_error,
                orientation_error,
                self.stationary_object_position_tolerance,
                self.stationary_object_orientation_tolerance,
            )
            current_ok &= passed
            maximum = self._stationary_object_max_errors[object_id]
            maximum["position_m"] = max(maximum["position_m"], position_error)
            maximum["orientation_rad"] = max(maximum["orientation_rad"], orientation_error)
            diagnostics[object_id] = {
                "position_error_m": position_error,
                "orientation_error_rad": orientation_error,
                "max_position_error_m": maximum["position_m"],
                "max_orientation_error_rad": maximum["orientation_rad"],
                "passed": passed,
            }
        if not current_ok:
            self._stationary_objects_failed = True
        self._stationary_objects_ok = current_ok and not self._stationary_objects_failed
        return self._stationary_objects_ok, diagnostics

    def prepare_update(self, scene) -> None:
        stationary_objects_ok, stationary_objects = self._update_stationary_objects(scene)
        position = self.entity_com_position(scene, self.subject_id)
        support_force = self.contact_force(scene, "pickplace_subject_destination")
        gripper_force = self.finger_force(scene, self.subject_id)
        eef_distance = self.eef_com_distance(scene, self.subject_id)
        lift_delta = position[2] - self._initial_position[2]
        geometry = {}
        supported = self.is_supported_on(
            scene,
            self.scene,
            self.subject_id,
            self.destination_id,
            self._destination_bounds,
            float(support_force),
            self.support_force_threshold,
            geometry,
        )
        self._contact_window.append(float(gripper_force) > self.release_force_threshold)
        linear_velocity = torch.linalg.vector_norm(
            self.entity_com_linear_velocity(scene, self.subject_id)
        )
        angular_velocity = torch.linalg.vector_norm(
            self.entity_com_angular_velocity(scene, self.subject_id)
        )
        self._diagnostics = {
            "geometry": geometry,
            "relation": "on",
            "subject": self.subject_id,
            "target": self.destination_id,
            "thresholds": {
                "approach_distance_m": self.approach_distance,
                "lift_height_m": self.lift_height,
                "lift_contact_history_steps": self.lift_contact_history_steps,
                "support_force_threshold_n": self.support_force_threshold,
                "release_force_threshold_n": self.release_force_threshold,
                **self.stability_thresholds(),
                "stationary_object_position_tolerance_m": self.stationary_object_position_tolerance,
                "stationary_object_orientation_tolerance_rad": (
                    self.stationary_object_orientation_tolerance
                ),
            },
            "stationary_objects": stationary_objects,
            "stationary_objects_current_ok": all(
                item["passed"] for item in stationary_objects.values()
            ),
            "stationary_objects_ok": stationary_objects_ok,
            "stationary_objects_failed": self._stationary_objects_failed,
            "lift_contact_window": list(self._contact_window),
            "eef_distance_m": float(eef_distance),
            "support_force_n": float(support_force),
            "support_relation_satisfied": supported,
            "grasp_force_n": float(gripper_force),
            "lift_delta_m": float(lift_delta),
            "linear_velocity_mps": float(linear_velocity),
            "angular_velocity_radps": float(angular_velocity),
            **self._pose_windows[self.subject_id].diagnostics(),
        }
        self._placement_valid = supported and float(gripper_force) < self.release_force_threshold

    def milestone_approach(self, scene) -> bool:
        return self._diagnostics["eef_distance_m"] < self.approach_distance

    def milestone_lift(self, scene) -> bool:
        return (
            self._diagnostics["lift_delta_m"] >= self.lift_height
            and any(self._contact_window)
            and self.is_subject_arm_satisfied(self.subject_id)
        )

    def milestone_place(self, scene) -> bool:
        return self.final_condition(scene)

    def advance_stability(self) -> int:
        if not self._stationary_objects_ok:
            return 0
        return super().advance_stability()

    def final_condition(self, scene) -> bool:
        values = self._diagnostics
        return (
            values["support_relation_satisfied"]
            and values["grasp_force_n"] < self.release_force_threshold
            and values["motion_settled"]

            and self._stationary_objects_ok
        )


@register_term("pickplace_stack")
class PickPlaceStackTerm(_PickPlaceTerm):
    """Evaluate entities stacked from the first base entity to the final top layer.

    Args:
        scene: Authored scene containing every entity in subjects.
        robot: Robot configuration used for optional subject-arm constraints.
        params: subjects ordered from base to top, optional ordered (default true),
            support_force_threshold_n (0.01),
            release_force_threshold_n (0.05), position_stability_threshold_m
            (0.003), orientation_stability_threshold_rad (3 degrees),
            place_stable_steps (1), and required_stable_steps (10).
    """

    REQUIRED_STABLE_STEPS = 10

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, {**params, "subjects": params["subjects"][1:]})
        self.entity_ids = tuple(str(item) for item in params["subjects"])
        self.support_force_threshold = float(params.get("support_force_threshold_n", 0.01))
        instance_ids = {obj.instance_id for obj in scene.objects}
        if len(self.entity_ids) < 2 or not set(self.entity_ids) <= instance_ids:
            raise ValueError(f"Task {scene.task_id!r} references invalid stack entities")
        self.required_stable_steps = int(
            params.get("required_stable_steps", self.REQUIRED_STABLE_STEPS)
        )
        self._step = 0
        self._stable_steps = 0
        self._succeeded = False
        self._diagnostics: dict[str, Any] = {}
        moved = set(self.entity_ids[1:])
        if set(self.subject_arms) - moved:
            raise ValueError("Stack subject_arms must reference moved layers, not the base")
        self.contact_subjects.update(moved)
        self._subject_arm_contact_latched = {subject: False for subject in moved}
        self.release_force_threshold = float(params.get("release_force_threshold_n", 0.05))
        self._support_bounds = tuple(
            self.resolve_region_bounds(scene, subject, None) for subject in self.entity_ids[:-1]
        )
        previous = None
        for index, subject in enumerate(self.entity_ids[1:]):
            name = f"placement/{index}/{subject}"
            self.register_milestone(
                name,
                partial(self.milestone_placed, index=index),
                int(params.get("place_stable_steps", 1)),
                after=(previous,) if self.ordered and previous is not None else (),
                visual_target=subject,
            )
            previous = name

    def sensor_requirements(self):
        return super().sensor_requirements() + tuple(
            SensorRequirement(
                name=f"pickplace_stack_{index}",
                source=subject,
                filter_objects=(self.entity_ids[index + 1],),
            )
            for index, subject in enumerate(self.entity_ids[:-1])
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._step = 0
        self._stable_steps = 0
        self._succeeded = False
        self._diagnostics = {}
        self._subject_arm_contact_latched = {
            subject: False for subject in self.entity_ids[1:]
        }

    def prepare_update(self, scene) -> None:
        """Cache adjacent support, release, and motion conditions for this step."""
        for subject in self.entity_ids[1:]:
            self._subject_arm_contact_latched[subject] |= self.is_subject_arm_satisfied(subject)
        contact_forces = []
        support_relations = []
        geometries = []
        for index, subject in enumerate(self.entity_ids[:-1]):
            force = float(self.contact_force(scene, f"pickplace_stack_{index}"))
            contact_forces.append(force)
            geometry = {}
            geometries.append(geometry)
            support_relations.append(
                self.is_supported_on(
                    scene,
                    self.scene,
                    self.entity_ids[index + 1],
                    subject,
                    self._support_bounds[index],
                    force,
                    self.support_force_threshold,
                    geometry,
                )
            )
        placements = []
        for index, subject in enumerate(self.entity_ids[1:]):
            force = self.finger_force(scene, subject)
            linear = self.entity_com_linear_velocity(scene, subject).norm()
            angular = self.entity_com_angular_velocity(scene, subject).norm()
            released = bool(force < self.release_force_threshold)
            motion = self._pose_windows[subject].diagnostics()
            settled = motion["motion_settled"]
            placements.append({
                "subject": subject,
                "target": self.entity_ids[index],
                "relation": "on",
                "geometry": geometries[index],
                "milestone": f"placement/{index}/{subject}",
                "grasp_force_n": float(force),
                "linear_velocity_mps": float(linear),
                "angular_velocity_radps": float(angular),
                "released": released,
                **motion,
                "placed": bool(support_relations[index] and released and settled),
            })
        self._placement_valid = all(
            relation and item["released"]
            for relation, item in zip(support_relations, placements, strict=True)
        )
        self._diagnostics = {
            "layer_count": len(self.entity_ids),
            "pair_contact_forces_n": contact_forces,
            "support_relations_satisfied": support_relations,
            "layers_placed": [item["placed"] for item in placements],
            "placements": placements,
            "thresholds": {
                "support_force_threshold_n": self.support_force_threshold,
                "release_force_threshold_n": self.release_force_threshold,
                **self.stability_thresholds(),
            },
        }

    def milestone_placed(self, scene, index: int) -> bool:
        del scene
        subject = self.entity_ids[index + 1]
        return bool(self._diagnostics["layers_placed"][index]) and bool(
            self._subject_arm_contact_latched[subject]
        )

    def final_condition(self, scene) -> bool:
        return all(self._diagnostics["layers_placed"])


__all__ = [
    "PickPlaceOnTargetTerm",
    "PickPlaceStackTerm",
    "PickPlaceRelationSetTerm",
    "FlipObjectOverTerm",
    "PlaceObjectInContainerTerm",
    "PlaceObjectOnSideTerm",
    "PlaceObjectUpsideDownTerm",
    "StackCupOnCupTerm",
    "StackObjectOnObjectTerm",
    "StandObjectUprightTerm",
]


@register_term("pickplace_relation_set")
class PickPlaceRelationSetTerm(_PickPlaceTerm):
    """Evaluate an abstract set of entity-to-target spatial requirements.

    Args:
        scene: Authored scene.
        robot: Robot configuration.
        params: Nonempty requirements list with subject, relation
            (on/inside/within_region), target (optional for a world region),
            target_region (numeric center[3]/size[3], optional for asset bounds).
            Optional inside_margin_m (0.01), support_force_threshold_n (0.01),
            subject_arms,
            ordered (false), place_stable_steps (1), release and pose stability
            thresholds, and required_stable_steps apply to the whole set.
    """

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.ordered = params.get("ordered", False)
        self.requirements = []
        for requirement in params["requirements"]:
            subject, relation = requirement["subject"], requirement["relation"]
            target = requirement.get("target")
            self.require_entities(subject, *(() if target is None else (target,)))
            if relation not in {"on", "inside", "within_region"}:
                raise ValueError(f"Unknown spatial relation {relation!r}")
            if relation in {"on", "inside"} and target is None:
                raise ValueError(f"Spatial relation {relation!r} requires a target entity")
            if target is None and "target_region" not in requirement:
                raise ValueError("A world-space relation requires target_region")
            bounds = self.resolve_region_bounds(scene, target, requirement.get("target_region"))
            self.requirements.append((subject, relation, target, bounds))
        if not self.requirements:
            raise ValueError("requirements must not be empty")
        subjects = {item[0] for item in self.requirements}
        if set(self.subject_arms) - subjects:
            raise ValueError("subject_arms must reference relation subjects")
        if any(obj.fixed for obj in scene.objects if obj.instance_id in subjects):
            raise ValueError("Pickplace subjects cannot be fixed")
        self.contact_subjects.update(subjects)
        self._subject_arm_contact_latched = {subject: False for subject in subjects}
        self.release_force_threshold = float(params.get("release_force_threshold_n", 0.05))
        self.inside_margin = float(params.get("inside_margin_m", 0.01))
        self.support_force_threshold = float(params.get("support_force_threshold_n", 0.01))
        previous = None
        for index, requirement in enumerate(self.requirements):
            name = f"placement/{index}/{requirement[0]}"
            self.register_milestone(
                name,
                partial(self.milestone_placed, index=index),
                int(params.get("place_stable_steps", 1)),
                after=(previous,) if self.ordered and previous is not None else (),
                visual_target=requirement[0],
            )
            previous = name

    def reset(self, scene) -> None:
        super().reset(scene)
        self._subject_arm_contact_latched = {
            requirement[0]: False for requirement in self.requirements
        }

    def sensor_requirements(self):
        return super().sensor_requirements() + tuple(
            SensorRequirement(
                name=f"pickplace_relation_{index}",
                source=requirement[0],
                filter_objects=(requirement[2],),
            )
            for index, requirement in enumerate(self.requirements)
            if requirement[1] == "on"
        )

    def prepare_update(self, scene) -> None:
        """Cache current geometry, release, and motion conditions for each requirement."""
        for subject in self._subject_arm_contact_latched:
            self._subject_arm_contact_latched[subject] |= self.is_subject_arm_satisfied(subject)
        relations = []
        contact_forces = []
        geometries = []
        for index, (subject, relation, target, bounds) in enumerate(self.requirements):
            force = (
                float(self.contact_force(scene, f"pickplace_relation_{index}"))
                if relation == "on"
                else None
            )
            contact_forces.append(force)
            geometry = {}
            geometries.append(geometry)
            if relation == "inside":
                satisfied = self.is_inside_container(
                    scene, self.scene, subject, target, bounds, self.inside_margin, geometry
                )
            elif relation == "within_region":
                satisfied = self.is_entity_within_region(
                    scene, self.scene, subject, target, bounds, geometry
                )
            else:
                satisfied = self.is_supported_on(
                    scene,
                    self.scene,
                    subject,
                    target,
                    bounds,
                    force,
                    self.support_force_threshold,
                    geometry,
                )
            relations.append(satisfied)
        placements = []
        for index, (subject, relation, target, _bounds) in enumerate(self.requirements):
            force = self.finger_force(scene, subject)
            linear = self.entity_com_linear_velocity(scene, subject).norm()
            angular = self.entity_com_angular_velocity(scene, subject).norm()
            released = bool(force < self.release_force_threshold)
            motion = self._pose_windows[subject].diagnostics()
            settled = motion["motion_settled"]
            placements.append({
                "subject": subject,
                "target": target,
                "relation": relation,
                "geometry": geometries[index],
                "milestone": f"placement/{index}/{subject}",
                "grasp_force_n": float(force),
                "linear_velocity_mps": float(linear),
                "angular_velocity_radps": float(angular),
                "released": released,
                **motion,
                "placed": bool(relations[index] and released and settled),
            })
        self._placement_valid = all(
            relation and item["released"]
            for relation, item in zip(relations, placements, strict=True)
        )
        self._diagnostics = {
            "relations_satisfied": relations,
            "relation_contact_forces_n": contact_forces,
            "objects_placed": [item["placed"] for item in placements],
            "placements": placements,
            "thresholds": {
                "inside_margin_m": self.inside_margin,
                "support_force_threshold_n": self.support_force_threshold,
                "release_force_threshold_n": self.release_force_threshold,
                **self.stability_thresholds(),
            },
        }

    def milestone_placed(self, scene, index: int) -> bool:
        del scene
        subject = self.requirements[index][0]
        return bool(self._diagnostics["objects_placed"][index]) and bool(
            self._subject_arm_contact_latched[subject]
        )

    def final_condition(self, scene) -> bool:
        return all(self._diagnostics["objects_placed"])


class _ResultPlacementTerm(TaskTerm):
    """Record the requested hand's operation and evaluate the current resting pose."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = params["subject"]
        self.target = params["support_surface"]
        self.require_entities(self.subject, self.target)
        self.execution_arm = self.subject_arms[self.subject]
        self.require_grasp = params.get("require_grasp", False)
        self.operation_translation = params.get("operation_translation_m", 0.002)
        self.operation_rotation = params.get("operation_rotation_rad", radians(3))
        self.support_threshold = params.get("support_force_threshold_n", 0.01)
        self.contact_grace = params.get("support_contact_grace_steps", 2)
        self.linear_speed = params.get("linear_velocity_threshold_mps", 0.04)
        self.angular_speed = params.get("angular_velocity_threshold_radps", 0.5)
        self.last_support_step: int | None = None
        self.register_milestone(
            "grasped" if self.require_grasp else "operated",
            self.hand_evidence,
            visual_target=self.subject,
        )

    def sensor_requirements(self):
        return (
            *super().sensor_requirements(),
            SensorRequirement("placement_support", self.subject, (self.target,)),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self.last_support_step = None
        self.before_contact_position = self.entity_root_position(scene, self.subject).clone()
        self.before_contact_orientation = self.entity_root_orientation(scene, self.subject).clone()

    def hand_evidence(self, scene) -> bool:
        """Accept a direct grasp or a change of pose while the designated hand touches."""
        if self.require_grasp:
            return self.is_arm_contact(scene, self.subject, self.execution_arm, grasp=True)
        position = self.entity_root_position(scene, self.subject)
        orientation = self.entity_root_orientation(scene, self.subject)
        if not self.is_arm_contact(scene, self.subject, self.execution_arm):
            self.before_contact_position = position.clone()
            self.before_contact_orientation = orientation.clone()
            return False
        return bool(
            (position - self.before_contact_position).norm() > self.operation_translation
            or self.quaternion_angular_distance(orientation, self.before_contact_orientation)
            > self.operation_rotation
        )

    def geometry(self, scene) -> dict:
        """Measure the task-specific pose or destination relation."""
        raise NotImplementedError

    def prepare_update(self, scene) -> None:
        force = float(self.contact_force(scene, "placement_support"))
        if force > self.support_threshold:
            self.last_support_step = self._step
        # Resting contacts can disappear for a solver sample even while the object is still.
        supported = (
            self.last_support_step is not None
            and self._step - self.last_support_step <= self.contact_grace
        )
        self._diagnostics = {
            **self.geometry(scene),
            "support_force_n": force,
            "supported": supported,
            "released": self.is_released(scene, self.subject),
            "settled": self.is_motion_settled(
                scene, self.subject, self.linear_speed, self.angular_speed
            ),
        }

    def final_condition(self, scene) -> bool:
        return all(
            self._diagnostics[key] for key in ("geometry_ok", "supported", "released", "settled")
        )


@register_term("stack_object_on_object")
class StackObjectOnObjectTerm(_ResultPlacementTerm):
    """Require the moved object's weight to rest on the selected upper face."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.center_margin = params.get("center_margin_m", 0.003)
        self.height_tolerance = params.get("height_tolerance_m", 0.015)
        self.up_min = params.get("support_up_min", 0.75)
        self.axis = params["support_axis"]
        self.horizontal = [i for i in range(3) if i != self.axis]
        self.lower, self.upper = self.resolve_region_bounds(scene, self.target, None)
        lower, upper = self.resolve_region_bounds(scene, self.subject, None)
        self.subject_corners = torch.cartesian_prod(*torch.stack((lower, upper), dim=1))

    def geometry(self, scene) -> dict:
        com = self.world_points_in_entity_frame(
            scene, self.target, self.entity_com_position(scene, self.subject)
        )
        corners = self.entity_frame_points_in_world(
            scene, self.subject, self.subject_corners.to(com)
        )
        local = self.world_points_in_entity_frame(scene, self.target, corners)
        lower, upper = self.lower.to(com), self.upper.to(com)
        xy = self.horizontal
        center_over_face = bool(
            (com[xy] >= lower[xy] - self.center_margin).all()
            and (com[xy] <= upper[xy] + self.center_margin).all()
        )
        gap = float(local[:, self.axis].min() - upper[self.axis])
        orientation = self.entity_root_orientation(scene, self.target)
        normal = torch.zeros_like(com)
        normal[self.axis] = 1
        face_up = float(self.rotate_vector(orientation, normal)[2])
        return {
            "geometry_ok": center_over_face
            and face_up >= self.up_min
            and abs(gap) <= self.height_tolerance,
            "center_over_support_face": center_over_face,
            "support_face_up_cosine": face_up,
            "support_gap_m": gap,
            "subject_com_target_m": com.tolist(),
        }


@register_term("stack_cup_on_cup")
class StackCupOnCupTerm(_ResultPlacementTerm):
    """Allow natural nesting while keeping the upper cup above the receiving cup."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        bottom, top = self.resolve_region_bounds(scene, self.subject, None)
        self.up_min = params.get("axis_up_min", 0.75)
        self.rim_margin = params.get("rim_height_margin_m", 0.005)
        self.base_center = (bottom + top) / 2
        self.base_center[2] = bottom[2]
        lower, upper = self.resolve_region_bounds(scene, self.target, None)
        self.center_xy = (upper[:2] + lower[:2]) / 2
        self.radius = float((upper[:2] - lower[:2]).min() / 2)
        self.floor_z, self.rim_z = float(lower[2]), float(upper[2])

    def geometry(self, scene) -> dict:
        upper_q = self.entity_root_orientation(scene, self.subject)
        lower_q = self.entity_root_orientation(scene, self.target)
        up = upper_q.new_tensor([0, 0, 1])
        upper_up = float(self.rotate_vector(upper_q, up)[2])
        lower_up = float(self.rotate_vector(lower_q, up)[2])
        base = self.entity_frame_points_in_world(scene, self.subject, self.base_center.to(upper_q))
        local = self.world_points_in_entity_frame(scene, self.target, base)
        offset = float((local[:2] - self.center_xy.to(local)).norm())
        above_bottom = self.floor_z < float(local[2]) <= self.rim_z + self.rim_margin
        return {
            "geometry_ok": (
                above_bottom and offset < self.radius and min(upper_up, lower_up) >= self.up_min
            ),
            "upper_base_target_m": local.tolist(),
            "radial_offset_m": offset,
            "base_above_target_bottom": above_bottom,
            "upper_up_cosine": upper_up,
            "lower_up_cosine": lower_up,
        }


@cache
def _placement_hull(path: str, scale: tuple) -> torch.Tensor:
    """Cache mesh extrema for support measurements at arbitrary orientations."""
    stage = Usd.Stage.Open(path)
    transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    points = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
            points.append(vertices @ matrix[:3, :3] + matrix[3, :3])
    vertices = np.concatenate(points) * scale
    return torch.tensor(vertices[ConvexHull(vertices).vertices], dtype=torch.float32)


class _OrientedPlacementTerm(_ResultPlacementTerm):
    """Measure the subject's semantic axis and mesh surface above the selected support."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        obj = scene.entity(self.subject)
        asset = OBJECTS.get(obj.asset_id)
        self.hull = _placement_hull(
            str(obj.asset_path or asset.usd_path), tuple(obj.scale or asset.scale or (1, 1, 1))
        )
        self.axis = torch.tensor(params["local_axis"], dtype=torch.float32)
        self.axis /= self.axis.norm()
        self.height_tolerance = params.get("height_tolerance_m", 0.015)
        self.center_margin = params.get("center_margin_m", 0.005)
        self.radius = params.get("support_radius_m")
        self.lower, self.upper = self.resolve_region_bounds(
            scene, self.target, params.get("support_region")
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        q = self.entity_root_orientation(scene, self.subject)
        self.hull = self.hull.to(q)
        self.axis = self.axis.to(q)
        self.lower, self.upper = self.lower.to(q), self.upper.to(q)
        self.initial_axis = self.rotate_vector(q, self.axis)

    def orientation_ok(self, up: float, initial_dot: float) -> bool:
        raise NotImplementedError

    def geometry(self, scene) -> dict:
        axis = self.rotate_vector(self.entity_root_orientation(scene, self.subject), self.axis)
        up, initial_dot = float(axis[2]), float(axis @ self.initial_axis)
        center = self.world_points_in_entity_frame(
            scene, self.target, self.entity_com_position(scene, self.subject)
        )
        local = self.world_points_in_entity_frame(
            scene, self.target, self.entity_frame_points_in_world(scene, self.subject, self.hull)
        )
        xy_ok = bool(
            (center[:2] >= self.lower[:2] - self.center_margin).all()
            and (center[:2] <= self.upper[:2] + self.center_margin).all()
        )
        if self.radius is not None:
            xy_ok = bool((center[:2] - (self.upper[:2] + self.lower[:2]) / 2).norm() <= self.radius)
        gap = float(local[:, 2].min() - self.upper[2])
        pose_ok = self.orientation_ok(up, initial_dot)
        return {
            "geometry_ok": pose_ok and xy_ok and abs(gap) <= self.height_tolerance,
            "orientation_ok": pose_ok,
            "axis_up_cosine": up,
            "axis_initial_cosine": initial_dot,
            "center_over_surface": xy_ok,
            "mesh_to_support_gap_m": gap,
        }


@register_term("place_object_on_side")
class PlaceObjectOnSideTerm(_OrientedPlacementTerm):
    """Check that the longitudinal axis is roughly horizontal."""

    def orientation_ok(self, up: float, initial_dot: float) -> bool:
        return abs(up) <= self.params["axis_up_abs_max"]


@register_term("place_object_upside_down")
class PlaceObjectUpsideDownTerm(_OrientedPlacementTerm):
    """Check that the opening faces down."""

    def orientation_ok(self, up: float, initial_dot: float) -> bool:
        return up <= self.params["axis_up_max"]


@register_term("stand_object_upright")
class StandObjectUprightTerm(_OrientedPlacementTerm):
    """Check the object's upright axis, allowing either end of a symmetric tube."""

    def orientation_ok(self, up: float, initial_dot: float) -> bool:
        return (abs(up) if self.params.get("either_end_up", False) else up) >= self.params[
            "axis_up_min"
        ]


@register_term("flip_object_over")
class FlipObjectOverTerm(_OrientedPlacementTerm):
    """Require the original upper face to be reversed and the object to be flat."""

    def orientation_ok(self, up: float, initial_dot: float) -> bool:
        return (
            abs(up) >= self.params["flat_axis_abs_min"]
            and initial_dot <= self.params["axis_initial_final_max"]
        )


@register_term("place_object_in_container")
class PlaceObjectInContainerTerm(_ResultPlacementTerm):
    """Test subject points against the receiving cavity in the container's own frame."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.points = torch.tensor(params["subject_points"], dtype=torch.float32)
        profile = params["container_profile"]
        self.floor_z, self.top_z = profile["height_range_m"]
        self.radial = "radius_profile" in profile
        vertices = profile["radius_profile"] if self.radial else profile["floor_polygon"]
        self.profile = torch.tensor(vertices, dtype=torch.float32)
        self.brush = params.get("excluded_tool")
        if self.brush:
            self.require_entities(self.brush)
            self.contact_subjects.add(self.brush)
        self.tool_used = False

    def sensor_requirements(self):
        sensors = super().sensor_requirements()
        if self.brush:
            sensors += (SensorRequirement("excluded_tool_contact", self.brush, (self.subject,)),)
        return sensors

    def reset(self, scene) -> None:
        super().reset(scene)
        position = self.entity_root_position(scene, self.subject)
        self.points, self.profile = self.points.to(position), self.profile.to(position)
        self.tool_used = False

    def geometry(self, scene) -> dict:
        world = self.entity_frame_points_in_world(scene, self.subject, self.points)
        points = self.world_points_in_entity_frame(scene, self.target, world)
        x, y, z = points.unbind(dim=1)
        if self.radial:
            # Each pair is interior radius at a measured height on the inner wall.
            heights, radii = self.profile.unbind(dim=1)
            upper = torch.searchsorted(heights.contiguous(), z.contiguous()).clamp(
                1, len(heights) - 1
            )
            t = ((z - heights[upper - 1]) / (heights[upper] - heights[upper - 1])).clamp(0, 1)
            radius = radii[upper - 1] + t * (radii[upper] - radii[upper - 1])
            inside_xy = x.square() + y.square() <= radius.square()
        else:
            # Ray crossings on the dustpan's floor polygon, including the tapered lip.
            a, b = self.profile, self.profile.roll(1, dims=0)
            dy = b[:, 1] - a[:, 1]
            crosses = (a[:, 1] > y[:, None]) != (b[:, 1] > y[:, None])
            intercept = a[:, 0] + (y[:, None] - a[:, 1]) * (b[:, 0] - a[:, 0]) / torch.where(
                dy != 0, dy, 1.0
            )
            inside_xy = ((crosses & (x[:, None] < intercept)).sum(dim=1) % 2) == 1
        inside = inside_xy & (z >= self.floor_z) & (z <= self.top_z)
        if self.brush and self.is_touching(scene, "excluded_tool_contact", self.contact_threshold):
            # Incidental contact with a stationary brush is not a sweeping operation.
            if self.is_released(scene, self.subject) and not self.is_released(scene, self.brush):
                self.tool_used = True
        return {
            "geometry_ok": bool(inside.any()) and not self.tool_used,
            "points_in_target_m": points.tolist(),
            "inside_points": inside.tolist(),
            "excluded_tool_used": self.tool_used,
        }
