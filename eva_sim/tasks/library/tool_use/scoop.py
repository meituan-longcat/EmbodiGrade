"""Tool-assisted scooping and stirring task terms."""

from __future__ import annotations

from typing import Any

import torch

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


@register_term("tool_use_scoop_contents_transfer")
class ToolUseScoopContentsTransferTerm(TaskTerm):
    """Evaluate scooping a rigid-object group between fixed containers."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.tool = str(params["tool"])
        self.source = str(params["source"])
        self.target = str(params["target"])
        self.particle_group = str(params["particle_group"])
        self.require_entities(self.tool, self.source, self.target)
        self.require_object_groups(self.particle_group)
        if len({self.tool, self.source, self.target}) != 3:
            raise ValueError("Scoop tool, source, and target must be distinct")
        objects = {obj.instance_id: obj for obj in scene.objects}
        if objects[self.tool].fixed:
            raise ValueError("Scoop tool must be dynamic")
        if not objects[self.source].fixed or not objects[self.target].fixed:
            raise ValueError("Scoop source and target containers must be fixed")
        if set(self.subject_arms) != {self.tool}:
            raise ValueError("Scoop requires an explicit execution arm for the tool")
        self.execution_arm = self.subject_arms[self.tool]
        if self.execution_arm in {"either", "both"}:
            raise ValueError("Scoop requires one explicit execution arm")

        tool_point = torch.tensor(params["tool_point"], dtype=torch.float32)
        if tool_point.shape != (3,) or not torch.isfinite(tool_point).all():
            raise ValueError("tool_point must contain three finite coordinates")
        self.tool_point = tool_point
        self.source_bounds = self.resolve_region_bounds(
            scene, self.source, params["source_region"]
        )
        self.source_region_margin = float(params.get("source_region_margin_m", 0.0))
        self.source_bounds = (
            self.source_bounds[0] - self.source_region_margin,
            self.source_bounds[1] + self.source_region_margin,
        )
        self._source_entry_bounds = self.source_bounds
        self.target_bounds = self.resolve_region_bounds(
            scene, self.target, params["target_region"]
        )
        self.lift_clearance = float(params.get("lift_clearance_m", 0.015))
        self.minimum_transfer_count = int(params.get("minimum_transfer_count", 4))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        group = next(
            group for group in scene.object_groups if group.instance_id == self.particle_group
        )
        if (
            self.lift_clearance < 0
            or self.source_region_margin < 0
            or not 1 <= self.minimum_transfer_count <= group.count
        ):
            raise ValueError("Scoop thresholds or transfer count are invalid")
        self._diagnostics: dict[str, Any] = {}
        self.register_milestone(
            "tool_grasp_lift",
            self.milestone_tool_grasp_lift,
            int(params.get("lift_stable_steps", 1)),
        )
        self.register_milestone(
            "source_entry",
            self.milestone_source_entry,
            int(params.get("source_entry_stable_steps", 1)),
            after=("tool_grasp_lift",),
        )
        self.register_milestone(
            "contents_transferred",
            self.milestone_contents_transferred,
            int(params.get("transfer_stable_steps", 1)),
            after=("source_entry",),
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_tool_com_z = float(self.entity_com_position(scene, self.tool)[2])
        source_particles = self.world_points_in_entity_frame(
            scene, self.source, self.object_group_root_positions(scene, self.particle_group)
        )
        self._source_entry_bounds = tuple(
            bound.to(source_particles).clone() for bound in self.source_bounds
        )
        # A filled container can have a scoopable pile above the authored rim region.
        self._source_entry_bounds[1][2] = torch.maximum(
            self._source_entry_bounds[1][2],
            source_particles[:, 2].max() + self.source_region_margin,
        )
        self._initial_target_count = self.object_group_count_in_region(
            scene, self.particle_group, self.target, self.target_bounds
        )

    def prepare_update(self, scene) -> None:
        """Cache spoon handling, source entry, and particle transfer."""
        target_count = self.object_group_count_in_region(
            scene, self.particle_group, self.target, self.target_bounds
        )
        tool_position = self.entity_com_position(scene, self.tool)
        tool_point = self.tool_point.to(
            device=tool_position.device,
            dtype=tool_position.dtype,
        )
        self._diagnostics = {
            "tool_grasp": self.is_arm_contact(
                scene, self.tool, self.execution_arm, grasp=True
            ),
            "tool_lift_delta_m": float(
                tool_position[2] - self._initial_tool_com_z
            ),
            "tool_point_in_source": self.is_entity_point_within_region(
                scene,
                self.tool,
                tool_point,
                self.source,
                self._source_entry_bounds,
            ),
            "source_entry_upper_z_m": float(self._source_entry_bounds[1][2]),
            "initial_target_count": self._initial_target_count,
            "target_count": target_count,
            "transferred_count": target_count - self._initial_target_count,
            "transfer_satisfied": self.is_transfer_count_satisfied(
                self._initial_target_count, target_count, self.minimum_transfer_count
            ),
        }

    def milestone_tool_grasp_lift(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["tool_grasp"]
            and self._diagnostics["tool_lift_delta_m"] >= self.lift_clearance
        )

    def milestone_source_entry(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["tool_grasp"] and self._diagnostics["tool_point_in_source"]
        )

    def milestone_contents_transferred(self, scene) -> bool:
        del scene
        return bool(self._diagnostics["transfer_satisfied"])

    def final_condition(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["transfer_satisfied"]

        )


__all__ = [
    "ToolUseScoopContentsTransferTerm",
]
