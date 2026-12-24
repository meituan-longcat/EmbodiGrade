"""Joint and threaded-part rotation task terms."""

from __future__ import annotations

from pathlib import Path

import torch
from pxr import Usd, UsdPhysics

from eva_sim.content import OBJECTS, Robot
from eva_sim.tasks.base import Scene
from eva_sim.tasks.library.task_terms import TaskTerm, register_term


def _unit_vector(params: dict, name: str, default: tuple[float, float, float]) -> torch.Tensor:
    vector = torch.tensor(params.get(name, default), dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError(f"{name} must be a finite nonzero XYZ vector")
    return vector / vector.norm()


def _joint_body1_link(asset_path: Path, joint_name: str) -> str:
    """Return the rigid-body link driven by one authored articulation joint."""
    stage = Usd.Stage.Open(str(asset_path))
    joints = [
        UsdPhysics.Joint(prim)
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Joint) and prim.GetName() == joint_name
    ]
    if len(joints) != 1:
        raise ValueError(f"Joint {joint_name!r} must identify one authored USD joint")
    targets = joints[0].GetBody1Rel().GetTargets()
    if len(targets) != 1:
        raise ValueError(f"Joint {joint_name!r} must identify one body1 link")
    return str(targets[0]).rstrip("/").rsplit("/", 1)[-1]


@register_term("rotate_joint_increment")
class RotateJointIncrementTerm(TaskTerm):
    """Evaluate a fixed-base joint rotated by one directed increment."""

    def __init__(self, scene: Scene, robot: Robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.subject = str(params["subject"])
        self.joint = str(params["joint"])
        self.require_joint(self.subject, self.joint)
        obj = next(obj for obj in scene.objects if obj.instance_id == self.subject)
        if not obj.fixed:
            raise ValueError("Incremental rotation articulation roots must be fixed")
        self.execution_arm = self.resolve_arm_name(robot, params["execution_arm"])
        if self.subject_arms.get(self.subject) != self.execution_arm:
            raise ValueError("rotate_joint_increment requires its execution_arm for subject")
        obj_asset = OBJECTS.get(obj.asset_id)
        self._joint_link = _joint_body1_link(
            obj.asset_path or obj_asset.usd_path,
            self.joint,
        )
        self.direction = float(params["direction"])
        self.increment = float(params.get("increment", 0.10472))
        self.velocity_threshold = float(params.get("velocity_threshold", 0.5))
        self.required_stable_steps = int(params.get("required_stable_steps", 5))
        if (
            self.direction not in {-1.0, 1.0}
            or self.increment <= 0
            or self.velocity_threshold < 0
        ):
            raise ValueError("Rotate-joint thresholds or direction are invalid")
        self.register_milestone(
            "rotated",
            self.milestone_rotated,
            int(params.get("rotation_stable_steps", 1)),
        )
        self._contacted_displacement = 0.0
        self._previous_position = 0.0
        self._previous_joint_contact = False

    def _joint_link_contact(self, scene) -> bool:
        for index in range(len(self.robot.arms[self.execution_arm].finger_prim_paths)):
            sensor = scene[f"contact_{self.subject}_{self.execution_arm}_{index}"]
            filter_paths = sensor.contact_view.filter_paths
            if len(filter_paths) != 1:
                raise ValueError("Each rotation contact sensor must expose one filter list")
            matches = [
                link_index
                for link_index, path in enumerate(filter_paths[0])
                if str(path).rstrip("/").rsplit("/", 1)[-1] == self._joint_link
            ]
            if len(matches) != 1:
                raise ValueError(f"Rotation link {self._joint_link!r} must identify one body")
            force = sensor.data.force_matrix_w.torch[0, 0, matches[0]]
            if float(torch.linalg.vector_norm(force)) > self.contact_threshold:
                return True
        return False

    def reset(self, scene) -> None:
        super().reset(scene)
        self._initial_position, _ = self.joint_state(scene, self.subject, self.joint)
        self._target_position = self._initial_position + self.direction * self.increment
        self._contacted_displacement = 0.0
        self._previous_position = self._initial_position
        self._previous_joint_contact = False

    def prepare_update(self, scene) -> None:
        """Cache joint target error, directed displacement, and speed."""
        position, velocity = self.joint_state(scene, self.subject, self.joint)
        directed_displacement = self.direction * (position - self._initial_position)
        joint_link_contact = self._joint_link_contact(scene)
        if self._previous_joint_contact or joint_link_contact:
            contact_delta = self.direction * (position - self._previous_position)
            self._contacted_displacement += contact_delta
        self._previous_position = position
        self._previous_joint_contact = joint_link_contact
        self._diagnostics = {
            "joint": self.joint,
            "initial_position": self._initial_position,
            "joint_position": position,
            "target_position": self._target_position,
            "directed_displacement": directed_displacement,
            "contacted_displacement": self._contacted_displacement,
            "joint_link": self._joint_link,
            "joint_link_contact": joint_link_contact,
            "target_error": abs(position - self._target_position),
            "joint_velocity": velocity,
            "joint_settled": self.is_joint_settled(velocity, self.velocity_threshold),
        }

    def milestone_rotated(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["contacted_displacement"] >= self.increment
            and self._diagnostics["directed_displacement"] >= self.increment
            and self.is_subject_arm_satisfied(self.subject)
        )

    def final_condition(self, scene) -> bool:
        del scene
        return bool(
            self._diagnostics["contacted_displacement"] >= self.increment
            and self._diagnostics["directed_displacement"] >= self.increment
            and self._diagnostics["joint_settled"]

        )


__all__ = [
    "RotateJointIncrementTerm",
]
