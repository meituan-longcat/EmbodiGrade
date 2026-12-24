"""Success evaluation for wiping a whiteboard with a held eraser."""

from __future__ import annotations

import torch

from eva_sim.content import Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


class WipeObservation:
    """Read whiteboard coverage and tool-operation evidence for one update."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        self.scene = scene
        self.robot = robot
        self.tool = str(params["tool"])
        self.target = str(params["target"])
        if self.tool not in scene.entity_ids or self.target not in scene.entity_ids:
            missing = {self.tool, self.target} - scene.entity_ids
            raise ValueError(f"Unknown wipe entities: {sorted(missing)}")
        self.execution_arm = TaskTerm.resolve_arm_name(robot, params["execution_arm"])
        self.required_coverage = float(params["required_coverage"])
        self.grasp_stable_steps = int(params["grasp_stable_steps"])
        self.lift_height = float(params["lift_height_m"])
        self.minimum_wipe_span = float(params["minimum_wipe_span_m"])
        if not 0 < self.required_coverage <= 1:
            raise ValueError("required_coverage must be in (0, 1]")
        if self.grasp_stable_steps < 1 or self.lift_height < 0 or self.minimum_wipe_span < 0:
            raise ValueError("Grasp steps must be positive; lift height and wipe span nonnegative")
        self.contact_threshold = float(params.get("contact_threshold_n", 0.05))
        self._held_steps = 0
        self._initial_tool_height = 0.0
        self._last_covered = torch.empty(0, dtype=torch.bool)
        self._qualified_covered = torch.empty(0, dtype=torch.bool)
        self._wipe_start: torch.Tensor | None = None
        self._wipe_span = 0.0

    def _is_arm_contact(self, scene) -> bool:
        """Check the configured arm's finger sensors against the tool."""
        arm = self.execution_arm
        contacts = [
            float(TaskTerm.contact_force(scene, f"contact_{self.tool}_{arm}_{index}"))
            > self.contact_threshold
            for index in range(len(self.robot.arms[arm].finger_prim_paths))
        ]
        return bool(contacts) and all(contacts)

    def reset(self, scene) -> None:
        """Reset coverage and wipe-history state from the current board."""
        state = scene[self.target].eva_state
        self._last_covered = state.covered.clone()
        self._qualified_covered = torch.zeros_like(state.covered)
        self._held_steps = 0
        self._initial_tool_height = float(TaskTerm.entity_root_position(scene, self.tool)[2])
        self._wipe_start = None
        self._wipe_span = 0.0

    def observe(self, scene) -> dict[str, object]:
        """Update and return physically qualified wipe evidence."""
        state = scene[self.target].eva_state
        covered = state.covered
        newly_covered = covered & ~self._last_covered
        held = self._is_arm_contact(scene)
        self._held_steps = TaskTerm.stable_counter(self._held_steps, held)
        grasp_stable = self._held_steps >= self.grasp_stable_steps
        tool_position = TaskTerm.entity_root_position(scene, self.tool)
        lift = float(tool_position[2]) - self._initial_tool_height
        tool_lifted = grasp_stable and lift >= self.lift_height
        qualified_now = newly_covered & grasp_stable
        if bool(qualified_now.any()):
            self._qualified_covered |= qualified_now
        self._last_covered.copy_(covered)
        qualified_contact = grasp_stable and state.wiping_contact
        if qualified_contact:
            center = state.pad_position[:2]
            if self._wipe_start is None:
                self._wipe_start = center.clone()
            self._wipe_span = max(self._wipe_span, float((center - self._wipe_start).norm()))
        return {
            "coverage": float(covered.float().mean()),
            "qualified_coverage": float(self._qualified_covered.float().mean()),
            "erased_samples": int(covered.sum()),
            "qualified_erased_samples": int(self._qualified_covered.sum()),
            "total_ink_samples": int(covered.numel()),
            "ink_offset_m": state.ink_offset.detach().cpu().tolist(),
            "placement_seed": state.placement_seed,
            "tool_held": held,
            "grasp_stable": grasp_stable,
            "grasp_stable_steps": self._held_steps,
            "tool_lifted": tool_lifted,
            "tool_lift_height_m": lift,
            "pad_normal_cosine": state.normal_cosine,
            "tool_surface_contact_force_n": state.contact_force,
            "wiping_contact": state.wiping_contact,
            "qualified_contact": qualified_contact,
            "required_coverage": self.required_coverage,
            "wipe_span_m": self._wipe_span,
            "required_wipe_span_m": self.minimum_wipe_span,
        }


@register_term("tool_use_wipe_surface")
class ToolUseWipeSurfaceTerm(TaskTerm):
    """Evaluate wipe coverage and operation history from the board behavior state."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.observation = WipeObservation(scene, robot, params)
        self.tool = self.observation.tool
        self.target = self.observation.target
        self.execution_arm = self.observation.execution_arm
        self.required_coverage = self.observation.required_coverage
        self.grasp_stable_steps = self.observation.grasp_stable_steps
        self.lift_height = self.observation.lift_height
        self.minimum_wipe_span = self.observation.minimum_wipe_span
        self.register_milestone("tool_lifted", self.milestone_tool_lifted)
        self.register_milestone(
            "tool_contacted_surface", self.milestone_tool_contacted_surface, after=("tool_lifted",)
        )

    def reset(self, scene) -> None:
        """Reset evaluator history while preserving the board behavior state."""
        super().reset(scene)
        self.observation.reset(scene)
        state = scene[self.target].eva_state
        self._diagnostics = {
            "coverage": float(state.covered.float().mean()),
            "qualified_coverage": 0.0,
            "erased_samples": int(state.covered.sum()),
            "qualified_erased_samples": 0,
            "total_ink_samples": int(state.covered.numel()),
            "wipe_span_m": 0.0,
            "required_coverage": self.required_coverage,
            "required_wipe_span_m": self.minimum_wipe_span,
        }

    def prepare_update(self, scene) -> None:
        """Account for newly covered samples and refresh operation diagnostics."""
        self._diagnostics = self.observation.observe(scene)

    def milestone_tool_lifted(self, scene) -> bool:
        """Return whether the configured hand has held and lifted the tool."""
        del scene
        return bool(self._diagnostics["tool_lifted"])

    def milestone_tool_contacted_surface(self, scene) -> bool:
        """Return whether the board behavior reports a wiping contact."""
        del scene
        return bool(self._diagnostics["qualified_contact"])

    def final_condition(self, scene) -> bool:
        """Require coverage, wipe span, and arm checks without returning or releasing the tool."""
        del scene
        return (
            self._diagnostics["coverage"] >= self.required_coverage
            and self._diagnostics["wipe_span_m"] >= self.minimum_wipe_span

        )


__all__ = [
    "ToolUseWipeSurfaceTerm",
    "WipeObservation",
]
