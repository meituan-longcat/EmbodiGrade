"""Flip task terms for rigid objects and deformable garments."""

from __future__ import annotations

from typing import Any

import torch
from pxr import Usd, UsdGeom

from eva_sim.content import OBJECTS, Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


def _unit_vector(params: dict, name: str, default: tuple[float, float, float]) -> torch.Tensor:
    vector = torch.tensor(params.get(name, default), dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError(f"{name} must be a finite nonzero XYZ vector")
    return vector / vector.norm()


@register_term("flip_entity_orientation")
class FlipEntityOrientationTerm(TaskTerm):
    """Evaluate a one-arm flip of a rigid, flat entity."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.require_entities(self.subject)
        self.support_surface = str(params["support_surface"])
        self.require_entities(self.support_surface)
        if self.support_surface == self.subject:
            raise ValueError("Flip subject and support surface must be distinct")
        if scene.entity(self.subject).fixed:
            raise ValueError("Flip subject cannot be fixed")
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("flip_entity_orientation requires its execution_arm for subject")
        self.contact_subjects.add(self.subject)
        self.surface_normal_axis = _unit_vector(
            params, "surface_normal_axis", (0.0, 0.0, 1.0)
        )
        self.hinge_axis = _unit_vector(params, "hinge_axis", (1.0, 0.0, 0.0))
        self.require_hinge_axis_preserved = bool(
            params.get("require_hinge_axis_preserved", True)
        )
        self.min_axis_cosine = float(params.get("min_axis_cosine", 0.8))
        self.support_surface_height_tolerance = float(
            params.get("support_surface_height_tolerance_m", 0.03)
        )
        self.linear_velocity_threshold = float(
            params.get("linear_velocity_threshold_mps", 0.08)
        )
        self.angular_velocity_threshold = float(
            params.get("angular_velocity_threshold_radps", 0.8)
        )
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            not 0.0 <= self.min_axis_cosine <= 1.0
            or self.support_surface_height_tolerance < 0
            or self.linear_velocity_threshold < 0
            or self.angular_velocity_threshold < 0
        ):
            raise ValueError("Flip thresholds must be nonnegative and cosine within [0, 1]")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "grasp", self.milestone_grasp, int(params.get("grasp_stable_steps", 1))
        )
        self.register_milestone(
            "flipped",
            self.milestone_flipped,
            int(params.get("flip_stable_steps", 1)),
            after=("grasp",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._support_surface_bounds = self.resolve_region_bounds(
            self.scene, self.support_surface, None
        )
        orientation = self.entity_root_orientation(scene, self.subject)
        self._initial_normal = self.rotate_vector(
            orientation, self.surface_normal_axis.to(orientation)
        )
        self._initial_hinge = self.rotate_vector(orientation, self.hinge_axis.to(orientation))

    def prepare_update(self, scene) -> None:
        """Cache flip geometry, contacts, and final-state observations."""
        orientation = self.entity_root_orientation(scene, self.subject)
        current_normal = self.rotate_vector(
            orientation, self.surface_normal_axis.to(orientation)
        )
        current_hinge = self.rotate_vector(orientation, self.hinge_axis.to(orientation))
        self._diagnostics = {
            "execution_arm_grasp": self.is_arm_contact(
                scene, self.subject, self.execution_arm, grasp=True
            ),
            "normal_flipped": self.is_axis_aligned(
                current_normal, -self._initial_normal, self.min_axis_cosine
            ),
            "hinge_axis_preserved": self.is_axis_aligned(
                current_hinge, self._initial_hinge, self.min_axis_cosine
            ),
            "on_support_surface": self.is_on_surface(
                scene,
                self.scene,
                self.subject,
                self.support_surface,
                self._support_surface_bounds,
                self.support_surface_height_tolerance,
            ),
            "released": self.is_released(scene, self.subject),
            "motion_settled": self.is_motion_settled(
                scene,
                self.subject,
                self.linear_velocity_threshold,
                self.angular_velocity_threshold,
            ),
        }

    def milestone_grasp(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["execution_arm_grasp"])

    def milestone_flipped(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["normal_flipped"]
            and (
                not self.require_hinge_axis_preserved
                or self._diagnostics["hinge_axis_preserved"]
            )
        )

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["normal_flipped"]
            and (
                not self.require_hinge_axis_preserved
                or values["hinge_axis_preserved"]
            )
            and values["on_support_surface"]
            and values["released"]
            and values["motion_settled"]

        )


@register_term("flip_handover_upright")
class FlipHandoverUprightTerm(TaskTerm):
    """Evaluate a two-arm handover that places an inverted entity upright."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.require_entities(self.subject)
        self.support_surface = str(params["support_surface"])
        self.require_entities(self.support_surface)
        if self.support_surface == self.subject:
            raise ValueError("Flip subject and support surface must be distinct")
        if scene.entity(self.subject).fixed:
            raise ValueError("Flip subject cannot be fixed")
        self.donor_arm = self.resolve_arm_name(robot, params["donor_arm"])
        self.receiver_arm = self.resolve_arm_name(robot, params["receiver_arm"])
        if self.donor_arm == self.receiver_arm:
            raise ValueError("Flip handover requires distinct donor and receiver arms")
        self.contact_subjects.add(self.subject)
        self.upright_axis = _unit_vector(params, "upright_axis", (0.0, 0.0, 1.0))
        self.world_up_axis = _unit_vector(params, "world_up_axis", (0.0, 0.0, 1.0))
        self.lift_clearance = float(params.get("lift_clearance_m", 0.02))
        self.original_xy_tolerance = float(params.get("original_xy_tolerance_m", 0.08))
        self.min_axis_cosine = float(params.get("min_axis_cosine", 0.8))
        self.support_surface_height_tolerance = float(
            params.get("support_surface_height_tolerance_m", 0.03)
        )
        self.linear_velocity_threshold = float(
            params.get("linear_velocity_threshold_mps", 0.08)
        )
        self.angular_velocity_threshold = float(
            params.get("angular_velocity_threshold_radps", 0.8)
        )
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            self.lift_clearance < 0
            or self.original_xy_tolerance < 0
            or not 0.0 <= self.min_axis_cosine <= 1.0
            or self.support_surface_height_tolerance < 0
            or self.linear_velocity_threshold < 0
            or self.angular_velocity_threshold < 0
        ):
            raise ValueError("Flip thresholds must be nonnegative and cosine within [0, 1]")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "donor_lift", self.milestone_donor_lift, int(params.get("lift_stable_steps", 1))
        )
        self.register_milestone(
            "receiver_grasp",
            self.milestone_receiver_grasp,
            int(params.get("grasp_stable_steps", 1)),
            after=("donor_lift",),
        )
        self.register_milestone(
            "donor_release",
            self.milestone_donor_release,
            int(params.get("release_stable_steps", 1)),
            after=("receiver_grasp",),
        )
        self.register_milestone(
            "upright_place",
            self.milestone_upright_place,
            int(params.get("place_stable_steps", 1)),
            after=("donor_release",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._support_surface_bounds = self.resolve_region_bounds(
            self.scene, self.support_surface, None
        )
        self._initial_position = self.entity_root_position(scene, self.subject).clone()
        self._initial_lowest_z = float(
            self.entity_bounds_corners_world(scene, self.scene, self.subject)[:, 2].min()
        )

    def prepare_update(self, scene) -> None:
        """Cache handover contacts, lift clearance, and upright final state."""
        position = self.entity_root_position(scene, self.subject)
        orientation = self.entity_root_orientation(scene, self.subject)
        current_up = self.rotate_vector(orientation, self.upright_axis.to(orientation))
        lowest_z = float(
            self.entity_bounds_corners_world(scene, self.scene, self.subject)[:, 2].min()
        )
        donor_contact = self.is_arm_contact(scene, self.subject, self.donor_arm)
        receiver_contact = self.is_arm_contact(scene, self.subject, self.receiver_arm)
        receiver_grasp = self.is_arm_contact(
            scene, self.subject, self.receiver_arm, grasp=True
        )
        self._diagnostics = {
            "donor_grasp": self.is_arm_contact(
                scene, self.subject, self.donor_arm, grasp=True
            ),
            "donor_contact": donor_contact,
            "receiver_grasp": receiver_grasp,
            "lift_clearance_m": lowest_z - self._initial_lowest_z,
            "upright": self.is_axis_aligned(
                current_up, self.world_up_axis.to(current_up), self.min_axis_cosine
            ),
            "original_xy_distance_m": float(
                self.distance(position[:2], self._initial_position[:2])
            ),
            "on_support_surface": self.is_on_surface(
                scene,
                self.scene,
                self.subject,
                self.support_surface,
                self._support_surface_bounds,
                self.support_surface_height_tolerance,
            ),
            "released": not donor_contact and not receiver_contact,
            "motion_settled": self.is_motion_settled(
                scene,
                self.subject,
                self.linear_velocity_threshold,
                self.angular_velocity_threshold,
            ),
        }

    def milestone_donor_lift(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["donor_grasp"]
            and self._diagnostics["lift_clearance_m"] >= self.lift_clearance
        )

    def milestone_receiver_grasp(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["receiver_grasp"])

    def milestone_donor_release(self, scene) -> bool:
        del scene
        return bool(
            not self._diagnostics["donor_contact"]
            and self._diagnostics["receiver_grasp"]
        )

    def milestone_upright_place(self, scene) -> bool:
        return self.final_condition(scene)

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["upright"]
            and values["original_xy_distance_m"] <= self.original_xy_tolerance
            and values["on_support_surface"]
            and values["released"]
            and values["motion_settled"]
        )


def _normalized_axis(value: Any, name: str) -> torch.Tensor:
    """Return a finite nonzero XYZ vector with unit length."""
    vector = torch.as_tensor(value, dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError(f"{name} must be a finite nonzero XYZ vector")
    return vector / vector.norm()


def _patch_normals(positions: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    """Compute one signed normal for each ordered material patch triangle."""
    points = positions[patches]
    normals = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    return normals / torch.linalg.vector_norm(normals, dim=-1, keepdim=True).clamp_min(1e-8)


def _asset_triangles(asset_path: str) -> torch.Tensor:
    """Read authored mesh triangles whose indices match deformable simulation nodes."""
    stage = Usd.Stage.Open(asset_path)
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if prim.IsA(UsdGeom.TetMesh):
            surface = UsdGeom.TetMesh.ComputeSurfaceFaces(
                UsdGeom.TetMesh(prim), Usd.TimeCode.Default()
            )
            return torch.tensor(list(surface), dtype=torch.long)
    meshes = [
        UsdGeom.Mesh(prim)
        for prim in Usd.PrimRange(stage.GetPseudoRoot())
        if prim.IsA(UsdGeom.Mesh)
    ]
    mesh = meshes[0]
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    triangles: list[tuple[int, int, int]] = []
    offset = 0
    for count in counts:
        for index in range(1, count - 1):
            triangles.append(
                (indices[offset], indices[offset + index], indices[offset + index + 1])
            )
        offset += count
    return torch.tensor(triangles, dtype=torch.long)


def flip_geometry_metrics(
    initial_positions: torch.Tensor,
    current_positions: torch.Tensor,
    orientation_patches: torch.Tensor,
    table_height: float,
    landing_tolerance: float = 0.025,
    orientation_cosine_threshold: float = -0.8,
    surface_normal: torch.Tensor | None = None,
    hinge_axis: torch.Tensor | None = None,
) -> dict[str, float]:
    """Measure material orientation and landing without a deformable root pose.

    Each patch is evaluated against its own reset normal.  The patch decisions
    are then counted, so opposite triangle windings or opposite visible sides
    cannot cancel in one averaged normal.
    """
    initial_normals = _patch_normals(initial_positions, orientation_patches)
    current_normals = _patch_normals(current_positions, orientation_patches)
    orientation_cosines = (initial_normals * current_normals).sum(dim=-1)
    flipped = orientation_cosines <= orientation_cosine_threshold
    initial_area = torch.linalg.vector_norm(
        torch.linalg.cross(
            initial_positions[orientation_patches][:, 1]
            - initial_positions[orientation_patches][:, 0],
            initial_positions[orientation_patches][:, 2]
            - initial_positions[orientation_patches][:, 0],
        ),
        dim=-1,
    ) / 2
    current_area = torch.linalg.vector_norm(
        torch.linalg.cross(
            current_positions[orientation_patches][:, 1]
            - current_positions[orientation_patches][:, 0],
            current_positions[orientation_patches][:, 2]
            - current_positions[orientation_patches][:, 0],
        ),
        dim=-1,
    ) / 2
    patch_weights = initial_area / initial_area.sum().clamp_min(1e-8)
    if surface_normal is None:
        surface_normal = initial_positions.new_tensor((0.0, 0.0, 1.0))
    surface_normal = surface_normal.to(initial_positions)
    if hinge_axis is None:
        hinge_axis = initial_positions.new_tensor((1.0, 0.0, 0.0))
    hinge_axis = hinge_axis.to(initial_positions)
    hinge_axis = hinge_axis / hinge_axis.norm()
    side_axis = torch.linalg.cross(surface_normal, hinge_axis)
    side_axis = side_axis / side_axis.norm()
    z_values = current_positions[:, 2]
    initial_hinge_extent = float(
        (initial_positions @ hinge_axis).max() - (initial_positions @ hinge_axis).min()
    )
    current_hinge_extent = float(
        (current_positions @ hinge_axis).max() - (current_positions @ hinge_axis).min()
    )
    initial_side_extent = float(
        (initial_positions @ side_axis).max() - (initial_positions @ side_axis).min()
    )
    current_side_extent = float(
        (current_positions @ side_axis).max() - (current_positions @ side_axis).min()
    )
    return {
        "flipped_patch_fraction": float((patch_weights * flipped).sum()),
        "surface_area_ratio": float(current_area.sum() / initial_area.sum().clamp_min(1e-8)),
        "hinge_extent_ratio": current_hinge_extent / max(initial_hinge_extent, 1e-8),
        "side_extent_ratio": current_side_extent / max(initial_side_extent, 1e-8),
        "orientation_cosine_q10": float(torch.quantile(orientation_cosines, 0.10)),
        "orientation_cosine_median": float(torch.median(orientation_cosines)),
        "table_bottom_gap_m": float(z_values.min() - table_height),
        "table_landing_fraction": float(
            (z_values <= table_height + landing_tolerance).float().mean()
        ),
        "landed_thickness_m": float(z_values.max() - z_values.min()),
    }


def flip_geometry_passes(
    metrics: dict[str, float],
    *,
    minimum_flipped_patch_fraction: float = 0.75,
    maximum_table_penetration_m: float = 0.01,
    max_table_gap_m: float = 0.006,
    minimum_table_landing_fraction: float = 0.85,
    surface_area_ratio_range: tuple[float, float] = (0.50, 1.50),
    maximum_landed_thickness_m: float = 0.12,
    planar_extent_ratio_range: tuple[float, float] = (0.70, 1.35),
    support_surface_ok: bool = True,
) -> bool:
    """Apply the final material-orientation and support geometry gates."""
    area_min, area_max = surface_area_ratio_range
    extent_min, extent_max = planar_extent_ratio_range
    return bool(
        metrics["flipped_patch_fraction"] >= minimum_flipped_patch_fraction
        and metrics["table_bottom_gap_m"] >= -maximum_table_penetration_m
        and metrics["table_bottom_gap_m"] <= max_table_gap_m
        and metrics["table_landing_fraction"] >= minimum_table_landing_fraction
        and area_min <= metrics["surface_area_ratio"] <= area_max
        and metrics["landed_thickness_m"] <= maximum_landed_thickness_m
        and extent_min <= metrics["hinge_extent_ratio"] <= extent_max
        and extent_min <= metrics["side_extent_ratio"] <= extent_max
        and support_surface_ok
    )


@register_term("flip_deformable")
class FlipDeformableTerm(TaskTerm):
    """Evaluate a one-arm flip of a deformable shirt, bag, or similar sheet.

    ``orientation_patches`` may contain ordered node triples from the material
    surface; when omitted, horizontal triangles are loaded from the subject
    USD. Every patch keeps its own signed reset normal.
    """

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.require_entities(self.subject)
        self.support_surface = str(params["support_surface"])
        self.require_entities(self.support_surface)
        if self.subject == self.support_surface:
            raise ValueError("Flip subject and support surface must be distinct")
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("flip_deformable requires its execution_arm for subject")
        self.contact_subjects.add(self.subject)

        self.flip_axis = _normalized_axis(
            params.get("flip_axis", (1.0, 0.0, 0.0)), "flip_axis"
        )
        self.surface_normal = _normalized_axis(
            params.get("surface_normal", (0.0, 0.0, 1.0)), "surface_normal"
        )
        patch_values = params.get("orientation_patches")
        self.orientation_patches = (
            None if patch_values is None else torch.as_tensor(patch_values, dtype=torch.long)
        )
        if self.orientation_patches is not None and (
            self.orientation_patches.ndim != 2
            or self.orientation_patches.shape[1] != 3
            or self.orientation_patches.shape[0] < 1
        ):
            raise ValueError("orientation_patches must contain ordered node triples")
        self.surface_region = params.get("support_region")
        self.horizontal_normal_cosine = float(
            params.get("horizontal_normal_cosine", 0.70)
        )
        self.grasp_proximity = float(params.get("grasp_proximity_m", 0.06))
        self.gripper_closed_fraction = float(params.get("gripper_closed_fraction", 0.60))
        self.orientation_cosine_threshold = float(
            params.get("orientation_cosine_threshold", -0.8)
        )
        self.minimum_flipped_patch_fraction = float(
            params.get("minimum_flipped_patch_fraction", 0.75)
        )
        self.landing_tolerance = float(params.get("landing_tolerance_m", 0.025))
        self.maximum_table_penetration = float(
            params.get("maximum_table_penetration_m", 0.01)
        )
        self.max_table_gap = float(params.get("max_table_gap_m", 0.006))
        self.minimum_table_landing_fraction = float(
            params.get("minimum_table_landing_fraction", 0.85)
        )
        self.surface_area_ratio_range = (
            float(params.get("minimum_surface_area_ratio", 0.50)),
            float(params.get("maximum_surface_area_ratio", 1.50)),
        )
        self.planar_extent_ratio_range = (
            float(params.get("minimum_planar_extent_ratio", 0.70)),
            float(params.get("maximum_planar_extent_ratio", 1.35)),
        )
        self.maximum_landed_thickness = float(
            params.get("maximum_landed_thickness_m", 0.12)
        )
        self.nodal_velocity_threshold = float(
            params.get("nodal_velocity_threshold_mps", 0.08)
        )
        self.required_stable_steps = int(params.get("required_stable_steps", 8))
        if (
            self.grasp_proximity < 0
            or not 0 <= self.gripper_closed_fraction <= 1
            or not -1 <= self.orientation_cosine_threshold <= 1
            or not 0 <= self.minimum_flipped_patch_fraction <= 1
            or self.landing_tolerance < 0
            or self.maximum_table_penetration < 0
            or self.max_table_gap < 0
            or not 0 <= self.minimum_table_landing_fraction <= 1
            or self.surface_area_ratio_range[0] <= 0
            or self.surface_area_ratio_range[0] > self.surface_area_ratio_range[1]
            or self.planar_extent_ratio_range[0] <= 0
            or self.planar_extent_ratio_range[0] > self.planar_extent_ratio_range[1]
            or self.maximum_landed_thickness < 0
            or not 0 <= self.horizontal_normal_cosine <= 1
            or self.nodal_velocity_threshold < 0
        ):
            raise ValueError("Invalid deformable flip geometry or thresholds")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "grasped", self.milestone_grasped, int(params.get("grasp_stable_steps", 1))
        )
        self.register_milestone(
            "flipped",
            self.milestone_flipped,
            int(params.get("flip_stable_steps", 1)),
            after=("grasped",),
        )

    @staticmethod
    def _nodal_positions(scene, subject: str) -> torch.Tensor:
        """Read deformable nodal positions for environment zero."""
        return scene[subject].data.nodal_pos_w.torch[0]

    @staticmethod
    def _nodal_velocities(scene, subject: str) -> torch.Tensor:
        """Read deformable nodal velocities for environment zero."""
        return scene[subject].data.nodal_vel_w.torch[0]

    def sensor_requirements(self):
        """Do not request rigid contact sensors for deformable material."""
        return ()

    def _cloth_grasp_evidence(self, scene, arm: str) -> tuple[bool, float, bool]:
        """Approximate grasp from gripper closure and nearest material node."""
        config = self.robot.arms[arm]
        _, finger_qpos = self.arm_joint_positions(scene, arm)
        closure = (finger_qpos - config.gripper_closed) / (
            config.gripper_open - config.gripper_closed
        )
        closed = bool(closure.mean() <= self.gripper_closed_fraction)
        body_ids, _ = scene[arm].find_bodies([config.eef_link], preserve_order=True)
        eef_position = scene[arm].data.body_pos_w.torch[0, body_ids[0]]
        eef_quaternion = scene[arm].data.body_quat_w.torch[0, body_ids[0]]
        fingertip = eef_position + self.rotate_vector(
            eef_quaternion, torch.tensor((0.0, 0.0, -0.14593), device=eef_position.device)
        )
        distance = float(
            torch.cdist(fingertip.unsqueeze(0), self._nodal_positions(scene, self.subject)).min()
        )
        return closed and distance <= self.grasp_proximity, distance, closed

    def is_arm_contact(self, scene, subject: str, arm: str, grasp: bool = False) -> bool:
        """Use proximity evidence because deformable bodies have no force sensor."""
        del grasp
        return subject == self.subject and self._cloth_grasp_evidence(scene, arm)[0]

    def is_released(self, scene, subject: str) -> bool:
        """Require every arm to be open or away from the material."""
        return subject != self.subject or not any(
            self._cloth_grasp_evidence(scene, arm)[0] for arm in self.robot.arms
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_positions = self._nodal_positions(scene, self.subject).detach().clone()
        if self._initial_positions.ndim != 2 or self._initial_positions.shape[1] != 3:
            raise ValueError("Flip subject must expose nodal positions with shape [V, 3]")
        if self.orientation_patches is None:
            obj = self.scene.entity(self.subject)
            asset = OBJECTS.get(obj.asset_id)
            triangles = _asset_triangles(str(obj.asset_path or asset.usd_path)).to(
                self._initial_positions.device
            )
            normals = _patch_normals(self._initial_positions, triangles)
            horizontal = (normals * self.surface_normal.to(normals)).sum(dim=-1).abs()
            self.orientation_patches = triangles[horizontal >= self.horizontal_normal_cosine]
            if not self.orientation_patches.numel():
                raise ValueError("Subject USD has no horizontal orientation patches")
        if int(self.orientation_patches.max()) >= self._initial_positions.shape[0]:
            raise ValueError("orientation_patches contains an out-of-range node index")
        self._table_bounds = self.resolve_region_bounds(
            self.scene, self.support_surface, self.surface_region
        )
        if self.surface_region is None:
            self._table_height = float(
                self.entity_bounds_corners_world(scene, self.scene, self.support_surface)[
                    :, 2
                ].max()
            )
        else:
            upper_world = self.entity_frame_points_in_world(
                scene, self.support_surface, self._table_bounds[1].unsqueeze(0)
            )
            self._table_height = float(upper_world[0, 2])
        self._diagnostics = {"point_count": int(self._initial_positions.shape[0])}

    def _surface_metrics(self, scene, positions: torch.Tensor) -> dict[str, float | bool]:
        """Measure nodal landing in the support surface's local frame."""
        local = self.world_points_in_entity_frame(scene, self.support_surface, positions)
        lower, upper = (value.to(local) for value in self._table_bounds)
        center = local.mean(dim=0)
        return {
            "on_support_surface": bool(
                ((center[:2] >= lower[:2]) & (center[:2] <= upper[:2])).all()
            ),
            "table_bottom_gap_m": float(local[:, 2].min() - upper[2]),
            "table_landing_fraction": float(
                (local[:, 2] <= upper[2] + self.landing_tolerance).float().mean()
            ),
        }

    def prepare_update(self, scene) -> None:
        positions = self._nodal_positions(scene, self.subject)
        velocities = self._nodal_velocities(scene, self.subject)
        metrics = flip_geometry_metrics(
            self._initial_positions,
            positions,
            self.orientation_patches.to(positions.device),
            self._table_height,
            self.landing_tolerance,
            self.orientation_cosine_threshold,
            self.surface_normal,
            self.flip_axis,
        )
        speed_q95 = float(torch.quantile(torch.linalg.vector_norm(velocities, dim=-1), 0.95))
        grasp, distance, closed = self._cloth_grasp_evidence(scene, self.execution_arm)
        surface_metrics = self._surface_metrics(scene, positions)
        self._diagnostics = {
            **metrics,
            **surface_metrics,
            "nodal_speed_q95_mps": speed_q95,
            "nodal_motion_settled": speed_q95 < self.nodal_velocity_threshold,
            "geometry_ok": flip_geometry_passes(
                metrics,
                minimum_flipped_patch_fraction=self.minimum_flipped_patch_fraction,
                maximum_table_penetration_m=self.maximum_table_penetration,
                max_table_gap_m=self.max_table_gap,
                minimum_table_landing_fraction=self.minimum_table_landing_fraction,
                surface_area_ratio_range=self.surface_area_ratio_range,
                maximum_landed_thickness_m=self.maximum_landed_thickness,
                planar_extent_ratio_range=self.planar_extent_ratio_range,
                support_surface_ok=surface_metrics["on_support_surface"],
            ),
            "execution_arm_contact": grasp,
            "grasp_evidence": grasp,
            "fingertip_nearest_distance_m": distance,
            "execution_gripper_closed": closed,
            "released": self.is_released(scene, self.subject),
            "subject_arm_satisfied": self.is_subject_arm_satisfied(self.subject),
        }

    def milestone_grasped(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["execution_arm_contact"]
            and self._diagnostics["subject_arm_satisfied"]
        )

    def milestone_flipped(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["geometry_ok"]
            and self._diagnostics["on_support_surface"]
            and self._diagnostics["flipped_patch_fraction"]
            >= self.minimum_flipped_patch_fraction
        )

    def final_condition(self, scene) -> bool:
        del scene
        values = self._diagnostics
        return bool(
            values["geometry_ok"]
            and values["on_support_surface"]
            and values["released"]
            and values["nodal_motion_settled"]

        )


__all__ = [
    "FlipDeformableTerm",
    "FlipEntityOrientationTerm",
    "FlipHandoverUprightTerm",
    "flip_geometry_metrics",
    "flip_geometry_passes",
]
