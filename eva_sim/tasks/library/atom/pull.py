"""Pull task term."""

from __future__ import annotations


import torch

from eva_sim.content import OBJECTS
from eva_sim.tasks.base import articulation_joint_names
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


__all__ = [
    "PullObjectDisplacementTerm",
    "PullJointTerm",
]


@register_term("pull_object_displacement")
class PullObjectDisplacementTerm(TaskTerm):
    """Check world-axis root displacement with observed execution-arm contact.

    Args:
        scene: Authored scene.
        robot: Robot configuration.
        params: subject, nonzero direction[3], distance_m (0.08),
            and optional arm/stability parameters; execution_arm defaults to either.
    """

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, {"execution_arm": "either", **params})
        self.subject = params["subject"]
        self.direction = torch.tensor(params["direction"], dtype=torch.float32)
        self.threshold = float(params.get("distance_m", 0.08))
        if (
            self.direction.shape != (3,)
            or not torch.isfinite(self.direction).all()
            or self.direction.norm() == 0
            or self.threshold <= 0
        ):
            raise ValueError(
                "Displacement requires nonzero finite direction[3] and positive distance_m"
            )
        self.tabletop_xy = params.get("tabletop_xy")
        if self.tabletop_xy is not None:
            self.table = self.tabletop_xy["table"]
            self.table_objects = (self.subject, *self.tabletop_xy["distractors"])
            self.require_entities(self.table, *self.table_objects)
            self.table_bounds = self.resolve_region_bounds(scene, self.table, None)
        self.register_milestone(
            "result", self.milestone_result, int(params.get("milestone_stable_steps", 1))
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_position = self.entity_root_position(scene, self.subject).clone()

    def prepare_update(self, scene) -> None:
        position = self.entity_root_position(scene, self.subject)
        distance = float(
            self.projected_displacement(
                position, self._initial_position, self.direction.to(position)
            )
        )
        self._diagnostics = {"projected_displacement_m": distance}

    def milestone_result(self, scene) -> bool:
        return (
            self._diagnostics["projected_displacement_m"] >= self.threshold
            and self.is_subject_arm_satisfied(self.subject)
        )

    def final_condition(self, scene) -> bool:
        if not self._diagnostics["projected_displacement_m"] >= self.threshold:
            return False
        if self.tabletop_xy is None:
            return True
        centers = torch.stack([
            self.entity_bounds_center_world(scene, self.scene, name) for name in self.table_objects
        ])
        xy = self.world_points_in_entity_frame(scene, self.table, centers)[:, :2]
        lower, upper = (bound[:2].to(xy) for bound in self.table_bounds)
        return bool(((lower <= xy) & (xy <= upper)).all())


@register_term("pull_joint")
class PullJointTerm(TaskTerm):
    """Check an absolute joint target or signed displacement from reset.

    Args:
        scene: Authored scene.
        robot: Robot configuration.
        params: subject, joint, and either target_position or displacement;
            direction (+1/-1, default +1), tolerance (0.02 joint units),
            plus optional TaskTerm arm/stability parameters.
    """

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject, self.joint = params["subject"], params["joint"]
        self.require_entities(self.subject)
        obj = next(obj for obj in scene.objects if obj.instance_id == self.subject)
        if OBJECTS.get(obj.asset_id).load_type != "articulation":
            raise ValueError("Joint checks require an articulated subject")
        if self.joint not in articulation_joint_names(obj.asset_id, obj.asset_path):
            raise ValueError(f"Unknown joint {self.joint!r} on {self.subject!r}")
        if ("target_position" in params) == ("displacement" in params):
            raise ValueError("Specify exactly one of target_position or displacement")
        self.target = float(params["target_position"]) if "target_position" in params else None
        self.displacement = float(params["displacement"]) if "displacement" in params else None
        self.direction = float(params.get("direction", 1.0))
        self.tolerance = float(params.get("tolerance", 0.02))
        if (
            self.direction not in {-1.0, 1.0}
            or self.tolerance < 0
            or (self.displacement is not None and self.displacement <= 0)
        ):
            raise ValueError(
                "Joint checks require direction +/-1, nonnegative tolerance "
                "and positive displacement"
            )
        self.register_milestone(
            "result", self.milestone_result, int(params.get("milestone_stable_steps", 1))
        )

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_joint, _ = self.joint_state(scene, self.subject, self.joint)

    def prepare_update(self, scene) -> None:
        position, velocity = self.joint_state(scene, self.subject, self.joint)
        self._diagnostics = {"joint_position": position, "joint_velocity": velocity}

    def milestone_result(self, scene) -> bool:
        return self.final_condition(scene) and self.is_subject_arm_satisfied(self.subject)

    def final_condition(self, scene) -> bool:
        return (
            self.is_joint_reached(
                self._diagnostics["joint_position"],
                self._initial_joint,
                self.target,
                self.displacement,
                self.direction,
                self.tolerance,
            )

        )
