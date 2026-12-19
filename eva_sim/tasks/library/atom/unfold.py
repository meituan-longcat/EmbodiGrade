"""Unfold cloth through a robot grasp/lift into a released, flat material sheet."""

from __future__ import annotations

import torch
from pxr import Usd, UsdGeom

from eva_sim.content import OBJECTS, Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.atom.fold_unfold import FoldClothObservation, _orientation_fraction
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


def projected_material_area(positions: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    """Rasterize the XY triangle union on a bounded 32 by 32 cell-center grid.

    Unlike the sum of projected triangle areas, the union counts overlapping
    material once. Its grid follows the current bounds, allowing translation
    and in-plane rotation without introducing a world-grid alignment bias.
    """
    lower = positions[:, :2].min(dim=0).values
    extent = positions[:, :2].max(dim=0).values - lower
    samples = (torch.arange(32, device=positions.device, dtype=positions.dtype) + 0.5) / 32
    grid = torch.stack(torch.meshgrid(samples, samples, indexing="ij"), dim=-1)
    points = (lower + grid.reshape(-1, 2) * extent)[:, None, :]
    triangles = positions[patches, :2]
    origin = triangles[:, 0]
    first, second = triangles[:, 1] - origin, triangles[:, 2] - origin
    determinant = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    valid = determinant.abs() > 1e-10
    divisor = torch.where(valid, determinant, torch.ones_like(determinant))
    delta = points - origin
    u = (delta[..., 0] * second[:, 1] - delta[..., 1] * second[:, 0]) / divisor
    v = (first[:, 0] * delta[..., 1] - first[:, 1] * delta[..., 0]) / divisor
    occupied = (valid & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)).any(dim=1)
    return occupied.float().mean() * extent.prod()


def unfold_geometry_metrics(
    rest_positions: torch.Tensor,
    positions: torch.Tensor,
    patches: torch.Tensor,
    moving_patches: torch.Tensor,
    target_patches: torch.Tensor,
    table_height: float,
) -> dict[str, float]:
    """Compare live cloth to its unfolded material rest shape, never to folded bounds."""
    rest_triangles, triangles = rest_positions[patches], positions[patches]
    rest_cross = torch.linalg.cross(
        rest_triangles[:, 1] - rest_triangles[:, 0],
        rest_triangles[:, 2] - rest_triangles[:, 0],
    )
    current_cross = torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    rest_area = rest_cross.norm(dim=-1).sum() / 2
    material_area = current_cross.norm(dim=-1).sum() / 2
    coverage = projected_material_area(positions, patches)
    z = positions[:, 2]
    bottom = torch.quantile(z, 0.05)
    values = {
        "rest_material_area_m2": rest_area,
        "material_area_ratio": material_area / rest_area,
        "projected_union_area_m2": coverage,
        "unfolded_coverage": coverage / rest_area,
        "projected_overlap_fraction": (
            1 - coverage / (current_cross[:, 2].abs().sum() / 2).clamp_min(1e-8)
        ).clamp_min(0),
        "moving_normal_aligned_fraction": _orientation_fraction(
            rest_positions,
            positions,
            moving_patches,
            0.85,
            flipped=False,
        ),
        "target_normal_aligned_fraction": _orientation_fraction(
            rest_positions,
            positions,
            target_patches,
            0.85,
            flipped=False,
        ),
        "flat_thickness_m": torch.quantile(z, 0.95) - bottom,
        "table_bottom_gap_m": bottom - table_height,
        "table_landing_fraction": ((z >= table_height - 0.005) & (z <= table_height + 0.025))
        .float()
        .mean(),
    }
    return dict(zip(values, torch.stack(tuple(values.values())).tolist(), strict=True))


def is_unfolded_geometry(
    metrics: dict[str, float],
    minimum_coverage: float = 0.88,
    maximum_overlap_fraction: float = 0.08,
    minimum_normal_fraction: float = 0.90,
) -> bool:
    """Require preserved material area, upright patches and broad nonoverlapping coverage."""
    return bool(
        0.90 <= metrics["material_area_ratio"] <= 1.10
        and metrics["unfolded_coverage"] >= minimum_coverage
        and metrics["projected_overlap_fraction"] <= maximum_overlap_fraction
        and metrics["moving_normal_aligned_fraction"] >= minimum_normal_fraction
        and metrics["target_normal_aligned_fraction"] >= minimum_normal_fraction
        and metrics["flat_thickness_m"] <= 0.025
        and -0.005 <= metrics["table_bottom_gap_m"] <= 0.008
        and metrics["table_landing_fraction"] >= 0.95
    )


class UnfoldClothObservation(FoldClothObservation):
    """Reuse cloth contact observations while identifying halves in material coordinates."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.rest_positions = torch.empty((0, 3))
        self.patches = torch.empty((0, 3), dtype=torch.long)
        self.minimum_coverage = float(params.get("minimum_unfolded_coverage", 0.88))
        self.maximum_overlap = float(params.get("maximum_overlap_fraction", 0.08))
        self.minimum_normal_fraction = float(params.get("minimum_normal_aligned_fraction", 0.90))

    def reset(self, scene) -> None:
        """Read canonical rest points and capture the reset pose as the lift baseline."""
        self.end_update()
        positions = self._nodal_positions(scene, self.subject).detach().clone()
        self._initial_positions = positions
        entity = self.scene.entity(self.subject)
        asset = OBJECTS.get(entity.asset_id)
        stage = Usd.Stage.Open(str(entity.asset_path or asset.usd_path))
        prim = next(
            p for p in stage.Traverse() if p.GetAttribute("omniphysics:restShapePoints").IsValid()
        )
        mesh = UsdGeom.Mesh(prim)
        rest = positions.new_tensor(prim.GetAttribute("omniphysics:restShapePoints").Get())
        self.patches = torch.tensor(
            mesh.GetFaceVertexIndicesAttr().Get(), device=positions.device
        ).reshape(-1, 3)
        scale = entity.scale or asset.scale or (1.0, 1.0, 1.0)
        self.rest_positions = TaskTerm.rotate_vector(
            positions.new_tensor(entity.pose.quaternion_xyzw),
            rest * positions.new_tensor(scale),
        ) + positions.new_tensor(entity.pose.position)
        # Folded world-space positions cannot distinguish the overlapping halves.
        signed = rest[:, 1] - (rest[:, 1].min() + rest[:, 1].max()) / 2
        self._moving_indices = torch.nonzero(signed > 0, as_tuple=False).flatten()
        self._target_indices = torch.nonzero(signed < 0, as_tuple=False).flatten()
        self._moving_patches = self.patches[(signed[self.patches] >= 0).all(dim=-1)]
        self._target_patches = self.patches[(signed[self.patches] <= 0).all(dim=-1)]
        self._table_bounds = TaskTerm.resolve_region_bounds(self.scene, self.support_surface, None)
        corners = TaskTerm.entity_bounds_corners_world(scene, self.scene, self.support_surface)
        self._table_height = float(corners[:, 2].max())

    def geometry(self, positions: torch.Tensor) -> dict[str, float]:
        """Measure unfolded material geometry from the current simulation nodes."""
        return unfold_geometry_metrics(
            self.rest_positions,
            positions,
            self.patches,
            self._moving_patches,
            self._target_patches,
            self._table_height,
        )

    def observe(self, scene) -> dict:
        """Read geometry, tabletop support, grasp, release, lift and material speed."""
        positions = self._nodal_positions(scene, self.subject)
        metrics = self.geometry(positions)
        local = TaskTerm.world_points_in_entity_frame(scene, self.support_surface, positions)
        lower, upper = (value.to(local) for value in self._table_bounds)
        on_support = bool(((local[:, :2] >= lower[:2]) & (local[:, :2] <= upper[:2])).all())
        velocity = self._nodal_velocities(scene, self.subject)
        speed = float(torch.quantile(velocity.norm(dim=-1), 0.95))
        grasp, proximity, closed = self._cloth_grasp_evidence(scene, self.execution_arm)
        moving_z = positions[self._moving_indices, 2]
        initial_z = self._initial_positions[self._moving_indices, 2]
        return {
            **metrics,
            "geometry_ok": is_unfolded_geometry(
                metrics, self.minimum_coverage, self.maximum_overlap, self.minimum_normal_fraction
            )
            and on_support,
            "on_support_surface": on_support,
            "execution_arm_contact": grasp,
            "execution_gripper_closed": closed,
            "fingertip_nearest_distance_m": proximity,
            "moving_lift_m": float(
                torch.quantile(moving_z, 0.95) - torch.quantile(initial_z, 0.95)
            ),
            "moving_height_q95_m": float(torch.quantile(moving_z, 0.95) - self._table_height),
            "moving_height_max_m": float(moving_z.max() - self._table_height),
            "moving_fraction_above_5cm": float(
                (moving_z > self._table_height + 0.05).float().mean()
            ),
            "released": self.is_released(scene, self.subject),
            "nodal_speed_q95_mps": speed,
            "nodal_motion_settled": speed < self.nodal_velocity_threshold,
        }


@register_term("unfold_cloth")
class UnfoldClothTerm(TaskTerm):
    """Require robot grasp/lift and released stable full unfolding."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.observation = UnfoldClothObservation(scene, robot, params)
        self.subject = self.observation.subject
        self.required_stable_steps = int(params.get("required_stable_steps", 15))
        self.lift_height = float(params.get("lift_height_m", 0.04))
        self.register_milestone("grasped", self.milestone_grasped)
        self.register_milestone("lifted_flap", self.milestone_lifted, after=("grasped",))
        self.register_milestone("spread_material", self.milestone_spread, after=("lifted_flap",))

    def sensor_requirements(self):
        """Deformable contact uses the existing fingertip proximity observation."""
        return ()

    def is_arm_contact(self, scene, subject: str, arm: str, grasp: bool = False) -> bool:
        """Reuse the existing cloth gripper closure and fingertip distance contract."""
        return self.observation.is_arm_contact(scene, subject, arm, grasp)

    def reset(self, scene) -> None:
        """Clear progress and capture the restored material pose for lift measurements."""
        super().reset(scene)
        self.observation.reset(scene)

    def update(self, scene) -> None:
        """Share grasp measurements throughout one evaluation update."""
        self.observation.begin_update()
        try:
            super().update(scene)
        finally:
            self.observation.end_update()

    def prepare_update(self, scene) -> None:
        """Cache observations once; result reads do not advance progress."""
        self._diagnostics = self.observation.observe(scene)

    def milestone_grasped(self, scene) -> bool:
        """Require the configured arm to grasp cloth without an initial-shape gate."""
        del scene
        return bool(self._diagnostics["execution_arm_contact"])

    def milestone_lifted(self, scene) -> bool:
        """Require robot grasp evidence while material rises out of the folded stack."""
        del scene
        return bool(
            self._diagnostics["execution_arm_contact"]
            and self._diagnostics["moving_lift_m"] >= self.lift_height
        )

    def milestone_spread(self, scene) -> bool:
        """Record restored material coverage after the flap was lifted."""
        del scene
        return self._diagnostics["geometry_ok"]

    def final_condition(self, scene) -> bool:
        """Require current unfolded geometry, release, low speed and stationary-arm state."""
        del scene
        values = self._diagnostics
        return bool(
            values["geometry_ok"]
            and values["released"]
            and values["nodal_motion_settled"]

        )
