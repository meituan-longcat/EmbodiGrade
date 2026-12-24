"""Result-based success terms for the C04 clear-table task."""

from __future__ import annotations

from functools import partial
from math import radians
from typing import Any

import torch
from pxr import Usd, UsdGeom

from eva_sim.content import OBJECTS, Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.atom.flip import _patch_normals
from eva_sim.tasks.library.atom.fold_unfold import (
    FoldClothObservation,
    fold_geometry_metrics,
    fold_geometry_passes,
)
from eva_sim.tasks.library.atom.pickplace import PoseStabilityWindow
from eva_sim.tasks.library.task_terms import SensorRequirement, TaskTerm, register_term

_ROLES = ("plate", "bowl", "cup", "knife", "fork")
_STAGES = ("fold", *_ROLES)
_MILESTONES = (
    "cloth_folded",
    "plate_placed",
    "bowl_placed",
    "cup_placed",
    "knife_placed",
    "fork_placed",
)


def _initialize(term: TaskTerm, scene, robot, params: dict, subjects: list[str]) -> None:
    """Initialize result milestones and finger sensors for release checks."""
    arms = {subject: params.get("execution_arm", "either") for subject in subjects}
    arms.update(params.get("subject_arms", {}))
    TaskTerm.__init__(
        term,
        scene,
        robot,
        {
            **params,
            "subjects": subjects,
            "subject_arms": arms,
            "required_stable_steps": params.get("required_stable_steps", 6),
        },
    )
    term.phase_steps = int(params.get("phase_stable_steps", 6))
    if term.phase_steps < 1:
        raise ValueError("phase_stable_steps must be positive")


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


class _Placement:
    """Measure one destination relation, support contact, and release state."""

    def __init__(
        self,
        term: TaskTerm,
        subject: str,
        spec: dict,
        geometry: str,
        upright: bool = False,
        flat: bool = False,
        axis_constraints: tuple = (),
    ) -> None:
        self.term = term
        self.subject = subject
        self.target = str(spec["target"])
        self.support_force_threshold = float(
            spec.get(
                "support_force_threshold_n", term.params.get("support_force_threshold_n", 0.01)
            )
        )
        self.geometry = geometry
        self.upright = upright
        self.flat = flat
        self.target_link = spec.get("target_link")
        self.position_reference = spec.get("position_reference")
        if geometry == "beside":
            self.side = {"left": 1.0, "right": -1.0}[spec["side"]]
            self.side_gap_range = tuple(spec["side_gap_range_m"])
            self.longitudinal_tolerance = float(spec["longitudinal_tolerance_m"])
            self.vertical_tolerance = float(spec["vertical_tolerance_m"])
        else:
            self.bounds = term.resolve_region_bounds(term.scene, self.target, spec.get("region"))
        self.footprint_radius = float(
            spec.get(
                "footprint_radius_m",
                term.params.get("cup_footprint_radius_m", 0.0284),
            )
        )
        self.footprint_samples = int(term.params.get("cup_footprint_samples", 16))
        if self.geometry == "footprint" and (
            self.footprint_radius <= 0 or self.footprint_samples < 8
        ):
            raise ValueError("Cup footprint radius must be positive with at least 8 samples")
        target_radius = spec.get("target_footprint_radius_m")
        self.target_footprint_radius = (
            None if target_radius is None else float(target_radius)
        )
        if self.target_footprint_radius is not None and self.target_footprint_radius <= 0:
            raise ValueError("Target footprint radius must be positive")
        term.require_entities(subject, self.target)
        if self.position_reference is not None:
            term.require_entities(self.position_reference)
        if subject == self.target:
            raise ValueError("A placement subject must differ from its target")
        if term.scene.entity(subject).fixed:
            raise ValueError("C04 clear-table subjects must be dynamic")
        if self.target_link is not None:
            term.require_link(self.target, self.target_link)
        self.axes = tuple(axis_constraints or spec.get("axis_constraints", ()))
        self.sensor = f"composite_support_{subject}_{self.target}"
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

    def _center_ok(self, scene) -> bool:
        if self.position_reference is not None:
            centers = torch.stack(
                (
                    self.term.entity_bounds_center_world(scene, self.term.scene, self.subject),
                    self.term.entity_bounds_center_world(
                        scene, self.term.scene, self.position_reference
                    ),
                )
            )
            local = self.term.world_points_in_entity_link_frame(
                scene, self.target, centers, self.target_link
            )
            offset = local[0] - local[1]
            lower, upper = (bound.to(offset) for bound in self.bounds)
            return bool(((offset >= lower) & (offset <= upper)).all())
        return self.term.is_entity_within_region(
            scene, self.term.scene, self.subject, self.target, self.bounds
        )

    def _footprint_ok(self, scene) -> bool:
        corners = self.term.entity_bounds_corners_world(scene, self.term.scene, self.subject)
        local_subject = self.term.world_points_in_entity_frame(scene, self.subject, corners)
        bottom = local_subject[:, 2].min()
        center_xy = (
            local_subject[:, :2].min(0).values + local_subject[:, :2].max(0).values
        ) / 2
        angles = torch.arange(
            self.footprint_samples, device=corners.device, dtype=corners.dtype
        ) * (2 * torch.pi / self.footprint_samples)
        points_local = torch.zeros(
            (self.footprint_samples, 3), device=corners.device, dtype=corners.dtype
        )
        points_local[:, 0] = center_xy[0] + self.footprint_radius * torch.cos(angles)
        points_local[:, 1] = center_xy[1] + self.footprint_radius * torch.sin(angles)
        points_local[:, 2] = bottom
        points = self.term.entity_frame_points_in_world(scene, self.subject, points_local)
        local_target = self.term.world_points_in_entity_link_frame(
            scene, self.target, points, self.target_link
        )
        lower, upper = (value.to(local_target) for value in self.bounds)
        horizontal = ((local_target[:, :2] >= lower[:2]) & (local_target[:, :2] <= upper[:2])).all()
        vertical = ((local_target[:, 2] >= lower[2]) & (local_target[:, 2] <= upper[2])).all()
        if self.target_footprint_radius is None:
            radial = True
        else:
            region_center = (lower[:2] + upper[:2]) / 2
            footprint_center = local_target[:, :2].mean(dim=0)
            radial = (
                torch.linalg.vector_norm(footprint_center - region_center)
                + self.footprint_radius
                <= self.target_footprint_radius
            )
        return bool(horizontal and vertical and radial)

    def _beside_ok(self, scene) -> bool:
        """Measure adjacency to the circular plate rim in the table frame."""
        reference = self.term.entity_bounds_corners_world(
            scene, self.term.scene, self.position_reference
        )
        local_reference = self.term.world_points_in_entity_frame(
            scene, self.position_reference, reference
        )
        radius = (
            local_reference[:, :2].max(0).values - local_reference[:, :2].min(0).values
        ).min() / 2
        reference = self.term.world_points_in_entity_link_frame(
            scene, self.target, reference, self.target_link
        )
        center = self.term.entity_bounds_center_world(scene, self.term.scene, self.subject)
        center = self.term.world_points_in_entity_link_frame(
            scene, self.target, center, self.target_link
        )
        lower, upper = reference.min(0).values, reference.max(0).values
        reference_center = (lower + upper) / 2
        edge = reference_center[1] + self.side * radius
        gap = self.side * (center[1] - edge)
        return bool(
            abs(center[0] - reference_center[0]) <= self.longitudinal_tolerance
            and self.side_gap_range[0] <= gap <= self.side_gap_range[1]
            and abs(center[2] - reference_center[2]) <= self.vertical_tolerance
        )

    def _relation_ok(self, scene) -> bool:
        if self.geometry == "beside":
            return self._beside_ok(scene)
        if self.geometry == "footprint":
            return self._footprint_ok(scene)
        return self._center_ok(scene)

    def _axis_ok(self, scene) -> bool:
        orientation = self.term.entity_root_orientation(scene, self.subject)
        _, target_orientation = self.term.entity_link_pose(scene, self.target, self.target_link)
        for item in self.axes:
            subject_axis = self.term.rotate_vector(
                orientation, orientation.new_tensor(item["subject_axis"])
            )
            target_axis = self.term.rotate_vector(
                target_orientation, orientation.new_tensor(item["target_axis"])
            )
            minimum = float(item.get("min_cosine", 0.9))
            if item.get("mode", "parallel") == "parallel":
                passed = self.term.is_axis_parallel(subject_axis, target_axis, minimum)
            else:
                passed = self.term.is_axis_aligned(subject_axis, target_axis, minimum)
            if not passed:
                return False
        return True

    def relation_ok(self, scene) -> bool:
        orientation = self.term.entity_root_orientation(scene, self.subject)
        local_z = self.term.rotate_vector(
            orientation, orientation.new_tensor([0.0, 0.0, 1.0])
        )
        min_cosine = float(self.term.params.get("upright_min_cosine", 0.9))
        orientation_ok = True
        if self.upright:
            orientation_ok = self.term.is_axis_aligned(
                local_z, orientation.new_tensor([0.0, 0.0, 1.0]), min_cosine
            )
        elif self.flat:
            orientation_ok = self.term.is_axis_parallel(
                local_z, orientation.new_tensor([0.0, 0.0, 1.0]), min_cosine
            )
        return bool(self._relation_ok(scene) and self._axis_ok(scene) and orientation_ok)

    def observe(self, scene) -> dict[str, Any]:
        """Report placement geometry, support, release, and pose stability."""
        term = self.term
        self.window.update(
            term.entity_root_position(scene, self.subject),
            term.entity_root_orientation(scene, self.subject),
        )
        support = float(term.contact_force(scene, self.sensor)) > self.support_force_threshold
        released = term.is_released(scene, self.subject)
        relation = self.relation_ok(scene)
        settled = self.window.diagnostics()["motion_settled"]
        return {
            "relation_ok": relation,
            "supported": support,
            "released": released,
            "placed": bool(relation and support and settled),
            "completed": bool(relation and support and settled and released),
            **self.window.diagnostics(),
        }


def _rest_shape_points(scene: Scene, subject: str) -> torch.Tensor:
    """Read the canonical deformable rest shape while preserving node IDs."""
    entity = scene.entity(subject)
    asset = OBJECTS.get(entity.asset_id)
    stage = Usd.Stage.Open(str(entity.asset_path or asset.usd_path))
    for prim in stage.Traverse():
        attribute = prim.GetAttribute("omniphysics:restShapePoints")
        if attribute.IsValid():
            points = attribute.Get()
            if points is not None:
                return torch.tensor(
                    [(float(point[0]), float(point[1]), float(point[2])) for point in points],
                    dtype=torch.float32,
                )
    raise ValueError(f"Deformable asset {asset.asset_id!r} has no restShapePoints")


def _simulation_triangles(asset_path: str) -> torch.Tensor:
    """Read triangles from the simulation mesh, excluding a render shell."""
    stage = Usd.Stage.Open(asset_path)
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if not prim.GetAttribute("omniphysics:restShapePoints").IsValid():
            continue
        indices = list(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get())
        counts = list(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
        triangles = []
        offset = 0
        for count in counts:
            for index in range(1, count - 1):
                triangles.append(
                    (indices[offset], indices[offset + index], indices[offset + index + 1])
                )
            offset += count
        return torch.tensor(triangles, dtype=torch.long)
    raise ValueError(f"Deformable asset {asset_path!r} has no simulation mesh")


def _world_rest_shape(scene: Scene, subject: str, points: torch.Tensor) -> torch.Tensor:
    """Apply the authored layout transform to canonical deformable rest points."""
    entity = scene.entity(subject)
    if entity.pose is None:
        raise ValueError(f"Deformable entity {subject!r} has no authored pose")
    asset = OBJECTS.get(entity.asset_id)
    scale = entity.scale or asset.scale or (1.0, 1.0, 1.0)
    scaled = points * points.new_tensor(scale)
    position = points.new_tensor(entity.pose.position)
    orientation = points.new_tensor(entity.pose.quaternion_xyzw)
    return TaskTerm.rotate_vector(orientation, scaled) + position


def _cloth_nodes(scene, subject: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return current deformable nodes and their velocities."""
    deformable = scene[subject].data
    return deformable.nodal_pos_w.torch[0], deformable.nodal_vel_w.torch[0]


class _CanonicalFoldState:
    """Measure a world-Y half fold against the canonical flat rest shape."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        params = {
            "fold_axis": (1.0, 0.0, 0.0),
            "fold_direction": (0.0, 1.0, 0.0),
            "minimum_overlap_coverage": 0.55,
            "maximum_folded_thickness_m": 0.03,
            "max_table_gap_m": 0.025,
            **params,
        }
        self.scene = scene
        self.subject = str(params["subject"])
        self.support_surface = str(params["support_surface"])
        self.grasp_observation = FoldClothObservation(scene, robot, params)
        self.reference_positions = torch.empty((0, 3))
        self.moving_indices = torch.empty(0, dtype=torch.long)
        self.target_indices = torch.empty(0, dtype=torch.long)
        self.moving_patches = torch.empty((0, 3), dtype=torch.long)
        self.target_patches = torch.empty((0, 3), dtype=torch.long)
        self.table_height = 0.0
        self.table_bounds = TaskTerm.resolve_region_bounds(scene, self.support_surface, None)

    def reset(self, scene) -> None:
        """Cache canonical halves independently of the initial folded state."""
        current = _cloth_nodes(scene, self.subject)[0]
        reference = _world_rest_shape(
            self.scene, self.subject, _rest_shape_points(self.scene, self.subject)
        )
        if reference.shape != current.shape:
            raise ValueError(
                f"Cloth rest/reference node count mismatch: "
                f"{reference.shape[0]} != {current.shape[0]}"
            )
        self.reference_positions = reference.to(device=current.device, dtype=current.dtype)
        fold_normal = self.grasp_observation.fold_normal.to(current)
        crease = (
            self.reference_positions.min(0).values + self.reference_positions.max(0).values
        ) / 2
        signed = (self.reference_positions - crease) @ fold_normal
        self.moving_indices = torch.nonzero(signed >= 0, as_tuple=False).flatten()
        self.target_indices = torch.nonzero(signed < 0, as_tuple=False).flatten()
        subject = self.scene.entity(self.subject)
        asset = OBJECTS.get(subject.asset_id)
        patches = _simulation_triangles(str(subject.asset_path or asset.usd_path)).to(
            current.device
        )
        horizontal = _patch_normals(self.reference_positions, patches)[:, 2].abs() >= 0.7
        self.moving_patches = patches[horizontal & (signed[patches] >= 0).all(dim=-1)]
        self.target_patches = patches[horizontal & (signed[patches] <= 0).all(dim=-1)]
        if not self.moving_patches.numel() or not self.target_patches.numel():
            raise ValueError("Prefolded cloth must expose horizontal patches on both halves")
        corners = TaskTerm.entity_bounds_corners_world(scene, self.scene, self.support_surface)
        self.table_height = float(corners[:, 2].max())

    def observe(self, scene) -> dict[str, Any]:
        """Return folded-state geometry, release, and settling."""
        positions, velocities = _cloth_nodes(scene, self.subject)
        metrics = fold_geometry_metrics(
            self.reference_positions,
            positions,
            self.moving_indices,
            self.target_indices,
            self.moving_patches,
            self.target_patches,
            self.grasp_observation.fold_axis.to(positions),
            self.grasp_observation.fold_normal.to(positions),
            self.table_height,
            self.grasp_observation.landing_tolerance,
            self.grasp_observation.maximum_overlap_points,
            self.grasp_observation.overlap_tolerance,
            self.grasp_observation.orientation_cosine_threshold,
        )
        speed_q95 = float(torch.quantile(torch.linalg.vector_norm(velocities, dim=-1), 0.95))
        released = self.grasp_observation.is_released(scene, self.subject)
        local = TaskTerm.world_points_in_entity_frame(scene, self.support_surface, positions)
        lower, upper = (bound.to(local) for bound in self.table_bounds)
        center = local.mean(dim=0)
        on_surface = bool(((center[:2] >= lower[:2]) & (center[:2] <= upper[:2])).all())
        geometry_ok = fold_geometry_passes(
            metrics,
            minimum_flipped_patch_fraction=0.0,
            minimum_preserved_patch_fraction=0.0,
            minimum_overlap_coverage=self.grasp_observation.minimum_overlap_coverage,
            width_ratio_range=self.grasp_observation.width_ratio_range,
            folded_length_ratio_range=self.grasp_observation.folded_length_ratio_range,
            maximum_table_penetration_m=self.grasp_observation.maximum_table_penetration,
            max_table_gap_m=self.grasp_observation.max_table_gap,
            maximum_folded_thickness_m=self.grasp_observation.maximum_folded_thickness,
            minimum_table_landing_fraction=self.grasp_observation.minimum_table_landing_fraction,
            support_surface_ok=on_surface,
        )
        settled = speed_q95 < self.grasp_observation.nodal_velocity_threshold
        return {
            **metrics,
            "geometry_ok": geometry_ok,
            "released": released,
            "on_support_surface": on_surface,
            "nodal_speed_q95_mps": speed_q95,
            "nodal_motion_settled": settled,
            "completed": bool(geometry_ok and released and settled),
            "node_positions_w": positions,
        }


class _C04ClearTableTerm(TaskTerm):
    """Confirm ordered step results and require the complete final arrangement."""

    def __init__(self, scene: Scene, robot: Robot, params: dict, full: bool) -> None:
        self.full = full
        self.phase = "full" if full else str(params["phase"])
        if self.phase not in _STAGES and self.phase != "full":
            raise ValueError(f"Unknown C04 clear-table phase {self.phase!r}")
        self.cloth = str(params["cloth"])
        self.support_surface = str(params["support_surface"])
        self.objects = {role: str(params[role]) for role in _ROLES}
        subjects = (
            list(self.objects.values())
            if full
            else [] if self.phase == "fold" else [self.objects[self.phase]]
        )
        _initialize(self, scene, robot, params, subjects)
        self.require_entities(self.cloth, self.support_surface, *self.objects.values())
        self.cloth_state = (
            _CanonicalFoldState(
                scene,
                robot,
                {**params["fold"], "subject": self.cloth, "support_surface": self.support_surface},
            )
            if full or self.phase == "fold"
            else None
        )
        self.placements = self._make_placements(params)
        if not full:
            self.placements = (
                {} if self.phase == "fold" else {self.phase: self.placements[self.phase]}
            )
        self.item_states: dict[str, dict[str, Any]] = {}
        self.cloth_observation: dict[str, Any] = {}
        if self.full:
            for index, name in enumerate(_MILESTONES):
                visual_target = self.cloth if index == 0 else self.objects[_ROLES[index - 1]]
                _register(
                    self,
                    name,
                    () if index == 0 else (_MILESTONES[index - 1],),
                    visual_target,
                )
        else:
            _register(self, _MILESTONES[_STAGES.index(self.phase)])

    def _make_placements(self, params: dict) -> dict[str, _Placement]:
        axis = (
            {
                "subject_axis": [1.0, 0.0, 0.0],
                "target_axis": [1.0, 0.0, 0.0],
                "min_cosine": float(params.get("utensil_axis_min_cosine", 0.8660254037844386)),
            },
        )
        return {
            "plate": _Placement(
                self, self.objects["plate"], params["plate_destination"], "center", upright=True
            ),
            "bowl": _Placement(
                self, self.objects["bowl"], params["bowl_destination"], "footprint", upright=True
            ),
            "cup": _Placement(
                self, self.objects["cup"], params["cup_destination"], "footprint", upright=True
            ),
            "knife": _Placement(
                self,
                self.objects["knife"],
                params["knife_destination"],
                "beside",
                flat=True,
                axis_constraints=axis,
            ),
            "fork": _Placement(
                self,
                self.objects["fork"],
                params["fork_destination"],
                "beside",
                flat=True,
                axis_constraints=axis,
            ),
        }

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        sensors = (*super().sensor_requirements(),)
        sensors += tuple(
            sensor for placement in self.placements.values() for sensor in placement.sensors()
        )
        return tuple(dict.fromkeys(sensors))

    def reset(self, scene) -> None:
        """Reset milestone history and stability observations."""
        super().reset(scene)
        if self.cloth_state is not None:
            self.cloth_state.reset(scene)
        for placement in self.placements.values():
            placement.reset(scene)
        self.item_states = {}
        self.cloth_observation = {}

    def update(self, scene) -> None:
        """Advance one evaluation while sharing deformable grasp measurements."""
        if self.cloth_state is None:
            super().update(scene)
            return
        observation = self.cloth_state.grasp_observation
        observation.begin_update()
        try:
            super().update(scene)
        finally:
            observation.end_update()

    def is_arm_contact(self, scene, subject: str, arm: str, grasp: bool = False) -> bool:
        if subject == self.cloth:
            return bool(
                self.cloth_state is not None
                and self.cloth_state.grasp_observation.is_arm_contact(scene, subject, arm, grasp)
            )
        return super().is_arm_contact(scene, subject, arm, grasp)

    def is_released(self, scene, subject: str) -> bool:
        if subject == self.cloth:
            return self.cloth_state is None or self.cloth_state.grasp_observation.is_released(
                scene, subject
            )
        return super().is_released(scene, subject)

    def _active_stage_index(self) -> int:
        """Find the next stage for progress reporting only."""
        if not self.full:
            return _STAGES.index(self.phase)
        for index, name in enumerate(_MILESTONES):
            if self._milestones[name].first_step is None:
                return index
        return len(_STAGES) - 1

    def _stage_result(self, index: int) -> bool:
        if index == 0:
            return bool(self.cloth_observation["completed"])
        return bool(self.item_states[_ROLES[index - 1]]["completed"])

    def prepare_update(self, scene) -> None:
        """Observe every stage; registered dependencies control confirmation order."""
        self.cloth_observation = (
            {} if self.cloth_state is None else self.cloth_state.observe(scene)
        )
        self.item_states = {
            role: placement.observe(scene) for role, placement in self.placements.items()
        }
        active_index = self._active_stage_index()
        if self.full:
            phases = {
                name: self._stage_result(index)
                for index, name in enumerate(_MILESTONES)
            }
        else:
            phases = {_MILESTONES[active_index]: self._stage_result(active_index)}
        self._diagnostics = {
            "cloth": {
                key: value for key, value in self.cloth_observation.items()
                if key not in FoldClothObservation._NON_DIAGNOSTIC_KEYS
            },
            "items": self.item_states,
            "current_stage": _STAGES[active_index],
            "phases": phases,
        }

    def final_condition(self, scene) -> bool:
        """Require the complete current arrangement after historical milestones."""
        del scene
        cloth_ok = self.cloth_state is None or self.cloth_observation["completed"]
        return bool(cloth_ok and all(state["completed"] for state in self.item_states.values()))


@register_term("composite_04_home_dining")
class C04CompositeClearTableTerm(_C04ClearTableTerm):
    """Evaluate the complete fold and clear-table sequence."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params, full=True)


__all__ = [
    "C04CompositeClearTableTerm",
]
