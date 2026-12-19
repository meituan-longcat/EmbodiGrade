"""Success term and geometry checks for folding one deformable garment."""

from __future__ import annotations

from typing import Any

import torch

from eva_sim.content import OBJECTS, Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.atom.flip import _asset_triangles, _patch_normals
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


def _unit_vector(value: Any, name: str) -> torch.Tensor:
    """Return a finite nonzero XYZ vector with unit length."""
    vector = torch.as_tensor(value, dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError(f"{name} must be a finite nonzero XYZ vector")
    return vector / vector.norm()


def _sample_points(points: torch.Tensor, maximum: int) -> torch.Tensor:
    """Select deterministic evenly spaced points for a bounded nearest search."""
    if points.shape[0] <= maximum:
        return points
    indices = (
        torch.linspace(0, points.shape[0] - 1, maximum, device=points.device, dtype=torch.float32)
        .round()
        .long()
    )
    return points[indices]


def _orientation_fraction(
    initial_positions: torch.Tensor,
    current_positions: torch.Tensor,
    patches: torch.Tensor,
    orientation_cosine_threshold: float,
    flipped: bool,
) -> torch.Tensor:
    """Measure the initial-area fraction whose material normal meets the target."""
    initial_normals = _patch_normals(initial_positions, patches)
    current_normals = _patch_normals(current_positions, patches)
    cosines = (initial_normals * current_normals).sum(dim=-1)
    points = initial_positions[patches]
    weights = torch.linalg.vector_norm(
        torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), dim=-1
    )
    aligned = (-cosines if flipped else cosines) >= orientation_cosine_threshold
    return (weights * aligned).sum() / weights.sum()


def fold_geometry_metrics(
    initial_positions: torch.Tensor,
    current_positions: torch.Tensor,
    moving_indices: torch.Tensor,
    target_indices: torch.Tensor,
    moving_patches: torch.Tensor,
    target_patches: torch.Tensor,
    fold_axis: torch.Tensor,
    fold_normal: torch.Tensor,
    table_height: float,
    landing_tolerance: float = 0.025,
    maximum_overlap_points: int = 1024,
    overlap_radius: float = 0.035,
    orientation_cosine_threshold: float = 0.8,
) -> dict[str, float]:
    """Measure a directional half fold while allowing translation on the table.

    Node and material-patch identities belong to the reset halves. Orientation
    separates a fold from compression or a whole-cloth flip; overlap compares
    the two current halves instead of their positions relative to the old crease.
    """
    plane = torch.stack((fold_axis, fold_normal), dim=-1).to(current_positions)
    initial_plane = initial_positions @ plane
    current_plane = current_positions @ plane
    initial_extent = initial_plane.max(dim=0).values - initial_plane.min(dim=0).values
    current_extent = current_plane.max(dim=0).values - current_plane.min(dim=0).values
    extent_ratio = current_extent / initial_extent.clamp_min(1e-6)
    distances = torch.cdist(
        _sample_points(current_plane[moving_indices], maximum_overlap_points),
        _sample_points(current_plane[target_indices], maximum_overlap_points),
    )
    coverage = torch.minimum(
        (distances.min(dim=1).values <= overlap_radius).float().mean(),
        (distances.min(dim=0).values <= overlap_radius).float().mean(),
    )
    z_values = current_positions[:, 2]
    z_bottom = torch.quantile(z_values, 0.05)
    values = {
        "moving_flipped_fraction": _orientation_fraction(
            initial_positions,
            current_positions,
            moving_patches,
            orientation_cosine_threshold,
            flipped=True,
        ),
        "target_preserved_fraction": _orientation_fraction(
            initial_positions,
            current_positions,
            target_patches,
            orientation_cosine_threshold,
            flipped=False,
        ),
        "overlap_coverage": coverage,
        "width_ratio": extent_ratio[0],
        "folded_length_ratio": extent_ratio[1],
        "table_bottom_gap_m": z_bottom - table_height,
        "folded_thickness_m": torch.quantile(z_values, 0.95) - z_bottom,
        "table_landing_fraction": (z_values <= table_height + landing_tolerance).float().mean(),
    }
    return dict(zip(values, torch.stack(tuple(values.values())).tolist(), strict=True))


def fold_geometry_passes(
    metrics: dict[str, float],
    *,
    minimum_flipped_patch_fraction: float = 0.75,
    minimum_preserved_patch_fraction: float = 0.75,
    minimum_overlap_coverage: float = 0.80,
    width_ratio_range: tuple[float, float] = (0.75, 1.50),
    folded_length_ratio_range: tuple[float, float] = (0.42, 0.72),
    maximum_table_penetration_m: float = 0.01,
    max_table_gap_m: float = 0.006,
    maximum_folded_thickness_m: float = 0.09,
    minimum_table_landing_fraction: float = 0.85,
    support_surface_ok: bool = True,
) -> bool:
    """Require a folded moving half over an upright target half, landed on the table."""
    width_min, width_max = width_ratio_range
    length_min, length_max = folded_length_ratio_range
    return bool(
        metrics["moving_flipped_fraction"] >= minimum_flipped_patch_fraction
        and metrics["target_preserved_fraction"] >= minimum_preserved_patch_fraction
        and metrics["overlap_coverage"] >= minimum_overlap_coverage
        and width_min <= metrics["width_ratio"] <= width_max
        and length_min <= metrics["folded_length_ratio"] <= length_max
        and -maximum_table_penetration_m <= metrics["table_bottom_gap_m"] <= max_table_gap_m
        and metrics["table_landing_fraction"] >= minimum_table_landing_fraction
        and metrics["folded_thickness_m"] <= maximum_folded_thickness_m
        and support_surface_ok
    )


class FoldClothObservation:
    """Read fold geometry and deformable grasp evidence without task state."""

    _NON_DIAGNOSTIC_KEYS = frozenset(
        {
            "node_positions_w",
            "initial_node_positions_w",
            "moving_node_indices",
            "target_node_indices",
        }
    )

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        self.scene = scene
        self.robot = robot
        self.subject = str(params["subject"])
        self.support_surface = str(params["support_surface"])
        if self.subject not in scene.entity_ids or self.support_surface not in scene.entity_ids:
            missing = {self.subject, self.support_surface} - scene.entity_ids
            raise ValueError(f"Unknown fold entities: {sorted(missing)}")
        subject = scene.entity(self.subject)
        if subject.fixed or OBJECTS.get(subject.asset_id).load_type != "deformable":
            raise ValueError("Fold subject must be an unfixed deformable garment")
        self.execution_arm = params["execution_arm"]
        if self.execution_arm != "either":
            self.execution_arm = TaskTerm.resolve_arm_name(robot, self.execution_arm)
        self.fold_axis = _unit_vector(params.get("fold_axis", (1.0, 0.0, 0.0)), "fold_axis")
        direction = _unit_vector(params.get("fold_direction", (0.0, 1.0, 0.0)), "fold_direction")
        self.fold_normal = _unit_vector(
            direction - torch.dot(direction, self.fold_axis) * self.fold_axis, "fold_normal"
        )
        self.fold_center = params.get("fold_center")
        self.gripper_tip_offset = torch.as_tensor(
            params.get("gripper_tip_offset_m", (0.0, 0.0, -0.14593)), dtype=torch.float32
        )
        self.orientation_cosine_threshold = float(params.get("orientation_cosine_threshold", 0.8))
        self.minimum_flipped_patch_fraction = float(
            params.get("minimum_flipped_patch_fraction", 0.75)
        )
        self.minimum_preserved_patch_fraction = float(
            params.get("minimum_preserved_patch_fraction", 0.75)
        )
        self.maximum_overlap_points = int(params.get("maximum_overlap_points", 1024))
        self.overlap_tolerance = float(params.get("overlap_tolerance_m", 0.035))
        self.minimum_overlap_coverage = float(params.get("minimum_overlap_coverage", 0.80))
        self.width_ratio_range = (
            float(params.get("minimum_width_ratio", 0.75)),
            float(params.get("maximum_width_ratio", 1.50)),
        )
        self.folded_length_ratio_range = (
            float(params.get("minimum_folded_length_ratio", 0.42)),
            float(params.get("maximum_folded_length_ratio", 0.72)),
        )
        self.landing_tolerance = float(params.get("landing_tolerance_m", 0.025))
        self.maximum_table_penetration = float(params.get("maximum_table_penetration_m", 0.01))
        self.max_table_gap = float(params.get("max_table_gap_m", 0.006))
        self.maximum_folded_thickness = float(params.get("maximum_folded_thickness_m", 0.09))
        self.minimum_table_landing_fraction = float(
            params.get("minimum_table_landing_fraction", 0.85)
        )
        self.grasp_proximity = float(params.get("grasp_proximity_m", 0.06))
        self.gripper_closed_fraction = float(params.get("gripper_closed_fraction", 0.60))
        self.nodal_velocity_threshold = float(params.get("nodal_velocity_threshold_mps", 0.08))
        self._grasp_evidence_cache: dict[str, tuple[bool, float, bool]] | None = None
        self._initial_positions = torch.empty((0, 3))
        self._fold_axis = self.fold_axis
        self._fold_normal = self.fold_normal
        self._moving_indices = self._target_indices = torch.empty(0, dtype=torch.long)
        self._moving_patches = self._target_patches = torch.empty((0, 3), dtype=torch.long)
        self._table_bounds = torch.empty((2, 3))
        self._table_height = 0.0
        self.positions = torch.empty((0, 3))
        self.initial_positions = torch.empty((0, 3))

    @staticmethod
    def _nodal_positions(scene, subject: str) -> torch.Tensor:
        """Read deformable nodal positions for environment zero."""
        return scene[subject].data.nodal_pos_w.torch[0]

    @staticmethod
    def _nodal_velocities(scene, subject: str) -> torch.Tensor:
        """Read deformable nodal velocities for environment zero."""
        return scene[subject].data.nodal_vel_w.torch[0]

    def begin_update(self) -> None:
        """Reuse grasp measurements during one task-term update."""
        self._grasp_evidence_cache = {}

    def end_update(self) -> None:
        """Release the per-update grasp cache."""
        self._grasp_evidence_cache = None

    def _cloth_grasp_evidence(self, scene, arm: str) -> tuple[bool, float, bool]:
        """Approximate grasp evidence from aperture and calibrated fingertip."""
        if arm == "either":
            evidence = [self._cloth_grasp_evidence(scene, name) for name in self.robot.arms]
            return max(evidence, key=lambda value: (value[0], -value[1]))
        if self._grasp_evidence_cache is not None and arm in self._grasp_evidence_cache:
            return self._grasp_evidence_cache[arm]
        config = self.robot.arms[arm]
        articulation = scene[arm]
        finger_indices = [articulation.joint_names.index(name) for name in config.finger_joints]
        finger_qpos = articulation.data.joint_pos.torch[0, finger_indices]
        closure = (finger_qpos - config.gripper_closed) / (
            config.gripper_open - config.gripper_closed
        )
        closed = bool(closure.mean() <= self.gripper_closed_fraction)
        body_ids, _ = scene[arm].find_bodies([config.eef_link], preserve_order=True)
        eef_position = scene[arm].data.body_pos_w.torch[0, body_ids[0]]
        eef_quaternion = scene[arm].data.body_quat_w.torch[0, body_ids[0]]
        fingertip = eef_position + TaskTerm.rotate_vector(
            eef_quaternion, self.gripper_tip_offset.to(eef_position)
        )
        nodal_positions = self._nodal_positions(scene, self.subject)
        nearest_distance = float(torch.cdist(fingertip.unsqueeze(0), nodal_positions).min())
        result = (closed and nearest_distance <= self.grasp_proximity, nearest_distance, closed)
        if self._grasp_evidence_cache is not None:
            self._grasp_evidence_cache[arm] = result
        return result

    def is_arm_contact(self, scene, subject: str, arm: str, grasp: bool = False) -> bool:
        """Use explicit proximity evidence because deformable contacts lack sensors."""
        del grasp
        return subject == self.subject and self._cloth_grasp_evidence(scene, arm)[0]

    def is_released(self, scene, subject: str) -> bool:
        """Require that no arm still has closed fingers close to the garment."""
        return subject != self.subject or not any(
            self._cloth_grasp_evidence(scene, arm)[0] for arm in self.robot.arms
        )

    def reset(self, scene) -> None:
        """Capture fold halves, material patches, and support-surface geometry."""
        self.end_update()
        positions = self._nodal_positions(scene, self.subject).detach().clone()
        self._initial_positions = positions
        self.initial_positions = positions
        self.positions = positions
        self._fold_axis = self.fold_axis.to(positions)
        self._fold_normal = self.fold_normal.to(positions)
        crease = (
            torch.as_tensor(self.fold_center, device=positions.device, dtype=positions.dtype)
            if self.fold_center is not None
            else (positions.min(dim=0).values + positions.max(dim=0).values) / 2
        )
        signed = (positions - crease) @ self._fold_normal
        self._moving_indices = torch.nonzero(signed >= 0, as_tuple=False).flatten()
        self._target_indices = torch.nonzero(signed < 0, as_tuple=False).flatten()
        subject = self.scene.entity(self.subject)
        asset = OBJECTS.get(subject.asset_id)
        patches = _asset_triangles(str(subject.asset_path or asset.usd_path)).to(positions.device)
        horizontal = _patch_normals(positions, patches)[:, 2].abs() >= 0.70
        self._moving_patches = patches[horizontal & (signed[patches] >= 0).all(dim=-1)]
        self._target_patches = patches[horizontal & (signed[patches] <= 0).all(dim=-1)]
        if not self._moving_patches.numel() or not self._target_patches.numel():
            raise ValueError("Fold subject must expose horizontal material patches on both halves")
        self._table_bounds = TaskTerm.resolve_region_bounds(self.scene, self.support_surface, None)
        corners = TaskTerm.entity_bounds_corners_world(scene, self.scene, self.support_surface)
        self._table_height = float(corners[:, 2].max())

    def observe(self, scene) -> dict[str, Any]:
        """Return current fold geometry, release, grasp, and nodal-motion evidence."""
        owns_cache = self._grasp_evidence_cache is None
        if owns_cache:
            self.begin_update()
        try:
            positions = self._nodal_positions(scene, self.subject)
            self.positions = positions
            velocities = self._nodal_velocities(scene, self.subject)
            metrics = fold_geometry_metrics(
                self._initial_positions,
                positions,
                self._moving_indices,
                self._target_indices,
                self._moving_patches,
                self._target_patches,
                self._fold_axis,
                self._fold_normal,
                self._table_height,
                self.landing_tolerance,
                self.maximum_overlap_points,
                self.overlap_tolerance,
                self.orientation_cosine_threshold,
            )
            local = TaskTerm.world_points_in_entity_frame(scene, self.support_surface, positions)
            lower, upper = (value.to(local) for value in self._table_bounds)
            center = local.mean(dim=0)
            on_surface = bool(((center[:2] >= lower[:2]) & (center[:2] <= upper[:2])).all())
            speed_q95 = float(torch.quantile(torch.linalg.vector_norm(velocities, dim=-1), 0.95))
            grasp, proximity, closed = self._cloth_grasp_evidence(scene, self.execution_arm)
            values = {
                **metrics,
                "geometry_ok": self.geometry_passes(metrics, on_surface),
                "on_support_surface": on_surface,
                "released": self.is_released(scene, self.subject),
                "execution_arm_contact": grasp,
                "fingertip_nearest_distance_m": proximity,
                "execution_gripper_closed": closed,
                "nodal_speed_q95_mps": speed_q95,
                "nodal_motion_settled": speed_q95 < self.nodal_velocity_threshold,
                "node_positions_w": positions,
                "initial_node_positions_w": self._initial_positions,
                "moving_node_indices": self._moving_indices,
                "target_node_indices": self._target_indices,
            }
            return values
        finally:
            if owns_cache:
                self.end_update()

    def geometry_passes(self, metrics: dict[str, float], on_surface: bool) -> bool:
        """Apply this task's thresholds to one fold direction's measurements."""
        return fold_geometry_passes(
            metrics,
            minimum_flipped_patch_fraction=self.minimum_flipped_patch_fraction,
            minimum_preserved_patch_fraction=self.minimum_preserved_patch_fraction,
            minimum_overlap_coverage=self.minimum_overlap_coverage,
            width_ratio_range=self.width_ratio_range,
            folded_length_ratio_range=self.folded_length_ratio_range,
            maximum_table_penetration_m=self.maximum_table_penetration,
            max_table_gap_m=self.max_table_gap,
            maximum_folded_thickness_m=self.maximum_folded_thickness,
            minimum_table_landing_fraction=self.minimum_table_landing_fraction,
            support_surface_ok=on_surface,
        )


@register_term("fold_unfold")
class FoldClothTerm(TaskTerm):
    """Evaluate grasp history and a released, settled directional half fold.

    ``fold_axis`` follows the crease. ``fold_direction`` points from the reset
    crease toward the moving half, whose material normal must end up flipped.
    """

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        # Allow passive finger displacement without relaxing stationary arm joints.
        super().__init__(scene, robot, {"stationary_gripper_tolerance_m": 0.01, **params})
        self.observation = FoldClothObservation(scene, robot, params)
        self.subject = self.observation.subject
        self.support_surface = self.observation.support_surface
        self.execution_arm = self.observation.execution_arm
        self.required_stable_steps = int(params.get("required_stable_steps", 10))
        if self.subject_arms[self.subject] != self.execution_arm:
            raise ValueError("Fold requires its execution_arm for subject")
        self.contact_subjects.add(self.subject)
        self.register_milestone("grasped", self.milestone_grasped)

    @staticmethod
    def _nodal_positions(scene, subject: str) -> torch.Tensor:
        """Read the IsaacLab deformable nodal positions for environment zero."""
        return scene[subject].data.nodal_pos_w.torch[0]

    @staticmethod
    def _nodal_velocities(scene, subject: str) -> torch.Tensor:
        """Read the IsaacLab deformable nodal velocities for environment zero."""
        return scene[subject].data.nodal_vel_w.torch[0]

    def update(self, scene) -> None:
        """Evaluate the term while reusing grasp evidence within one update."""
        self.observation.begin_update()
        try:
            super().update(scene)
        finally:
            self.observation.end_update()

    def sensor_requirements(self):
        """Do not request rigid ContactSensor data for a deformable garment."""
        return ()

    def _cloth_grasp_evidence(self, scene, arm: str) -> tuple[bool, float, bool]:
        """Approximate grasp evidence from aperture and the calibrated fingertip."""
        return self.observation._cloth_grasp_evidence(scene, arm)

    def is_arm_contact(self, scene, subject: str, arm: str, grasp: bool = False) -> bool:
        """Use explicit proximity evidence because deformable contacts have no sensor."""
        return self.observation.is_arm_contact(scene, subject, arm, grasp)

    def is_released(self, scene, subject: str) -> bool:
        """Require that no arm still has closed fingers close to the garment."""
        return self.observation.is_released(scene, subject)

    def reset(self, scene) -> None:
        super().reset(scene)
        self.observation.reset(scene)

    def prepare_update(self, scene) -> None:
        """Cache current fold geometry, grasp evidence, and nodal motion."""
        observed = self.observation.observe(scene)
        self._diagnostics = {
            key: value
            for key, value in observed.items()
            if key not in FoldClothObservation._NON_DIAGNOSTIC_KEYS
        }

    def milestone_grasped(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["execution_arm_contact"])

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["geometry_ok"]
            and values["released"]
            and values["nodal_motion_settled"]

        )


@register_term("fold_unfold_either")
class EitherFoldClothTerm(FoldClothTerm):
    """Require one grasp milestone, then a released, stable fold in either direction."""

    def prepare_update(self, scene) -> None:
        """Reuse final-state measurements and also accept the reversed fold halves."""
        super().prepare_update(scene)
        observation = self.observation
        values = self._diagnostics
        values["reverse_moving_flipped_fraction"] = float(_orientation_fraction(
            observation._initial_positions, observation.positions, observation._target_patches,
            observation.orientation_cosine_threshold, flipped=True,
        ))
        values["reverse_target_preserved_fraction"] = float(_orientation_fraction(
            observation._initial_positions, observation.positions, observation._moving_patches,
            observation.orientation_cosine_threshold, flipped=False,
        ))
        reverse = {
            **values,
            "moving_flipped_fraction": values["reverse_moving_flipped_fraction"],
            "target_preserved_fraction": values["reverse_target_preserved_fraction"],
        }
        values["geometry_ok"] = values["geometry_ok"] or observation.geometry_passes(
            reverse, values["on_support_surface"],
        )


__all__ = [
    "EitherFoldClothTerm",
    "FoldClothObservation",
    "FoldClothTerm",
    "fold_geometry_metrics",
    "fold_geometry_passes",
]
