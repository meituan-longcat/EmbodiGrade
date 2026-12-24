"""Generic task-term lifecycle, result protocol, and simulator data helpers."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any

import torch
from pxr import Usd

from eva_sim.content import OBJECTS
from eva_sim.content.object_behaviors import SensorRequirement
from eva_sim.tasks.base import (
    Scene,
    _asset_local_bounds,
    _asset_rigid_body_paths,
    articulation_joint_names,
)

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene

    from eva_sim.content import Robot


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskResult:
    """Stable external task-result envelope."""

    success: bool
    milestones: list[dict[str, Any]]
    diagnostics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON-shaped result without interpreting task semantics."""
        return {
            "success": bool(self.success),
            "milestones": [dict(item) for item in self.milestones],
            "diagnostics": dict(self.diagnostics),
        }


@dataclass
class _Milestone:
    condition: Callable[[InteractiveScene], bool]
    required_steps: int
    after: tuple[str, ...] = ()
    visual_target: str | None = None
    stable_steps: int = 0
    first_step: int | None = None


class TaskTerm:
    """Stateful evaluator with reset, update, and result lifecycle."""

    def __init__(self, scene, robot, params: dict) -> None:
        self.scene, self.robot, self.params = scene, robot, params
        self.instance_ids = scene.entity_ids
        self.object_group_ids = {group.instance_id for group in scene.object_groups}
        self.ordered = params.get("ordered", True)
        if type(self.ordered) is not bool:
            raise ValueError("ordered must be a boolean")
        self.required_stable_steps = int(params.get("required_stable_steps", 1))
        if self.required_stable_steps < 1:
            raise ValueError("required_stable_steps must be positive")
        self.contact_history_steps = int(params.get("contact_history_steps", 15))
        if self.contact_history_steps < 0:
            raise ValueError("contact_history_steps must be nonnegative")
        self.contact_threshold = float(params.get("contact_threshold_n", 0.05))
        self.subject_arms = dict(params.get("subject_arms", {}))
        if "execution_arm" in params:
            if "tool" in params:
                subjects = [params["tool"]]
            elif "subjects" in params:
                subjects = params["subjects"]
            elif "subject" in params:
                subjects = [params["subject"]]
            else:
                subjects = [item["subject"] for item in params["requirements"]]
            for subject in subjects:
                self.subject_arms.setdefault(subject, params["execution_arm"])
        self.require_entities(*self.subject_arms)
        self.subject_arms = {
            subject: (
                selector
                if selector in {"either", "both"}
                else self.resolve_arm_name(robot, selector)
            )
            for subject, selector in self.subject_arms.items()
        }
        self.contact_subjects = set(self.subject_arms)
        self._step = self._stable_steps = 0
        self._succeeded = False
        self._first_success_step: int | None = None
        self._diagnostics = {}
        self._milestones: dict[str, _Milestone] = {}

    def register_milestone(
        self,
        name: str,
        condition: Callable[[InteractiveScene], bool],
        stable_steps: int = 1,
        *,
        after: tuple[str, ...] = (),
        visual_target: str | None = None,
    ) -> None:
        """Register a required historical milestone with optional predecessors.

        Args:
            name: Unique milestone name within this term.
            condition: Callback reading the current scene and returning a boolean.
            stable_steps: Consecutive true evaluations required for completion.
            after: Previously registered milestones required before counting starts;
                ignored when the term's ordered parameter is false.
            visual_target: Object instance to cue while this milestone is pending.

        Returns:
            None. Registration persists across episode resets.
        """
        if name in self._milestones or stable_steps < 1:
            raise ValueError("Milestones require unique names and positive stable_steps")
        if not set(after) <= self._milestones.keys():
            raise ValueError("Milestone predecessors must already be registered")
        self._milestones[name] = _Milestone(
            condition,
            stable_steps,
            after if self.ordered else (),
            visual_target,
        )

    def visual_cue_target(self) -> str | None:
        """Return the current visual target without advancing task state."""
        for milestone in self._milestones.values():
            if milestone.visual_target is not None and milestone.first_step is None:
                return milestone.visual_target
        return None

    def final_condition(self, scene) -> bool:
        """Return whether the current final task state holds."""
        raise NotImplementedError

    def prepare_update(self, scene) -> None:
        """Refresh term-specific observations once before milestone evaluation."""
        del scene

    def require_entities(self, *names: str) -> None:
        if not set(names) <= self.instance_ids:
            raise ValueError(f"Unknown scene entities: {sorted(set(names) - self.instance_ids)}")

    def require_object_groups(self, *names: str) -> None:
        if not set(names) <= self.object_group_ids:
            raise ValueError(
                f"Unknown scene object groups: {sorted(set(names) - self.object_group_ids)}"
            )

    def require_joint(self, entity: str, joint: str) -> None:
        """Validate that an authored entity exposes an articulated joint."""
        self.require_entities(entity)
        obj = self.scene.entity(entity)
        if OBJECTS.get(obj.asset_id).load_type != "articulation":
            raise ValueError(f"Entity {entity!r} is not articulated")
        if joint not in articulation_joint_names(obj.asset_id, obj.asset_path):
            raise ValueError(f"Unknown joint {joint!r} on {entity!r}")

    def require_link(self, entity: str, link: str) -> None:
        """Validate a rigid-body link name against the entity's authored USD."""
        self.require_entities(entity)
        if not link or "/" in link:
            raise ValueError(f"Rigid-body link {link!r} must be a link name, not a path")
        obj = self.scene.entity(entity)
        paths = _asset_rigid_body_paths(obj.asset_id, obj.asset_path)
        if any(path == "." for path in paths):
            asset = OBJECTS.get(obj.asset_id)
            stage = Usd.Stage.Open(str(obj.asset_path or asset.usd_path))
            root_name = stage.GetDefaultPrim().GetName()
        else:
            root_name = ""
        names = {}
        for path in paths:
            name = root_name if path == "." else path.rsplit("/", maxsplit=1)[-1]
            names.setdefault(name, []).append(path)
        if len(names.get(link, ())) != 1:
            raise ValueError(f"Unknown rigid-body link {link!r} on {entity!r}")

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return tuple(
            SensorRequirement(
                f"contact_{subject}_{arm}_{index}", f"{arm}/finger/{index}", (subject,)
            )
            for subject in sorted(self.contact_subjects)
            for arm, config in self.robot.arms.items()
            for index in range(len(config.finger_prim_paths))
        )

    def is_arm_contact(self, scene, subject: str, arm: str, grasp: bool = False) -> bool:
        """Check one arm's finger forces against a subject.

        Args:
            scene: Initialized scene.
            subject: Contact-enabled scene instance ID.
            arm: Robot arm name.
            grasp: Require all fingers for a basic grasp, otherwise any finger.

        Returns:
            Whether measured forces exceed the configured threshold.
        """
        contacts = [
            float(self.contact_force(scene, f"contact_{subject}_{arm}_{index}"))
            > self.contact_threshold
            for index in range(len(self.robot.arms[arm].finger_prim_paths))
        ]
        return bool(contacts) and (all(contacts) if grasp else any(contacts))

    def is_released(self, scene, subject: str) -> bool:
        return not any(self.is_arm_contact(scene, subject, arm) for arm in self.robot.arms)

    def reset(self, scene) -> None:
        self._step = self._stable_steps = 0
        self._succeeded = False
        self._first_success_step = None
        self._diagnostics = {}
        for milestone in self._milestones.values():
            milestone.stable_steps = 0
            milestone.first_step = None
        self._last_contact = {subject: {} for subject in self.contact_subjects}

    def update_contact_history(self, scene) -> None:
        """Record each observed subject-arm contact once per evaluation step."""
        for subject in self.contact_subjects:
            for arm in self.robot.arms:
                if self.is_arm_contact(scene, subject, arm):
                    self._last_contact[subject][arm] = self._step

    def is_subject_arm_satisfied(self, subject: str) -> bool:
        """Check a subject's configured arm against recent contact evidence."""
        if subject not in self.subject_arms:
            return True
        selector = self.subject_arms[subject]
        touched = {
            arm
            for arm, step in self._last_contact[subject].items()
            if self._step - step <= self.contact_history_steps
        }
        if selector == "both":
            return set(self.robot.arms) <= touched
        if selector == "either":
            return bool(touched)
        return selector in touched

    def update(self, scene) -> None:
        previous_stable_steps = self._stable_steps
        previous_milestone_steps = {
            name: milestone.stable_steps for name, milestone in self._milestones.items()
        }
        previous_success = self._succeeded
        self._step += 1
        self._diagnostics = {}
        self.update_contact_history(scene)
        self.prepare_update(scene)
        completed = {name for name, m in self._milestones.items() if m.first_step is not None}
        milestone_conditions = {}
        milestone_eligible = {}
        for name, milestone in self._milestones.items():
            condition = bool(milestone.condition(scene))
            eligible = set(milestone.after) <= completed
            milestone_conditions[name] = condition
            milestone_eligible[name] = eligible
            milestone.stable_steps = self.stable_counter(
                milestone.stable_steps, condition and eligible
            )
            if milestone.stable_steps >= milestone.required_steps and milestone.first_step is None:
                milestone.first_step = self._step
        final_condition = bool(self.final_condition(scene))
        self._diagnostics["final_condition"] = final_condition
        self._stable_steps = self.advance_stability()
        milestones_done = all(m.first_step is not None for m in self._milestones.values())
        self._succeeded = milestones_done and self._stable_steps >= self.required_stable_steps
        if self._succeeded and self._first_success_step is None:
            self._first_success_step = self._step
        self._diagnostics.update(
            evaluation_step=self._step,
            first_success_step=self._first_success_step,
            stable_steps=self._stable_steps,
            required_stable_steps=self.required_stable_steps,
            final_condition=final_condition,
            milestone_conditions=milestone_conditions,
            milestone_eligible=milestone_eligible,
            milestone_required_steps={
                name: milestone.required_steps for name, milestone in self._milestones.items()
            },
            subject_arms=dict(self.subject_arms),
            contact_threshold_n=self.contact_threshold,
            contact_history_steps=self.contact_history_steps,
            contact_age_steps={
                subject: {
                    arm: None if arm not in contacts else self._step - contacts[arm]
                    for arm in self.robot.arms
                }
                for subject, contacts in self._last_contact.items()
            },
            subject_arms_satisfied={
                subject: self.is_subject_arm_satisfied(subject) for subject in self.subject_arms
            },
            scoring_policy="no_stationary_arm_v1",
            milestone_stable_steps={
                name: milestone.stable_steps for name, milestone in self._milestones.items()
            },
        )
        self._record_stability_events(
            previous_stable_steps, previous_milestone_steps, previous_success
        )

    def _record_stability_events(
        self, previous_stable_steps: int, previous_milestone_steps: dict[str, int],
        previous_success: bool,
    ) -> None:
        """Record counter transitions using cached results, without evaluating again."""
        counters = [
            ("final", "final_condition", previous_stable_steps,
             self._stable_steps, self.required_stable_steps),
            *(
                ("milestone", name, previous_milestone_steps[name],
                 milestone.stable_steps, milestone.required_steps)
                for name, milestone in self._milestones.items()
            ),
        ]
        events = []
        for scope, name, previous, current, required in counters:
            transitions = []
            if previous == 0 and current > 0:
                transitions.append("started")
            if current < previous:
                transitions.append("reset" if current == 0 else "regressed")
            if previous < required <= current:
                transitions.append("reached")
            for transition in transitions:
                events.append({
                    "scope": scope,
                    "name": name,
                    "event": transition,
                    "previous_stable_steps": previous,
                    "stable_steps": current,
                    "required_stable_steps": required,
                })
        self._diagnostics["stability_events"] = events
        if events or previous_success != self._succeeded:
            logger.info(
                "task_stability task=%s scene=%s term=%s evaluation_step=%d "
                "success=%s previous_success=%s diagnostics=%s",
                self.scene.task_id, self.scene.scene_id, type(self).__name__, self._step,
                self._succeeded, previous_success, self._diagnostics,
            )

    def result(self) -> TaskResult:
        return TaskResult(
            self._succeeded,
            [
                {
                    "name": name,
                    "success": milestone.first_step is not None,
                    "step": milestone.first_step,
                }
                for name, milestone in self._milestones.items()
            ],
            dict(self._diagnostics),
        )

    def advance_stability(self) -> int:
        """Count consecutive final-condition steps for the current update."""
        return self.stable_counter(self._stable_steps, self._diagnostics["final_condition"])

    def finger_force(self, scene, subject: str) -> torch.Tensor:
        """Return maximum finger contact force for one subject.

        Args:
            scene: Initialized scene with this term's finger sensors.
            subject: Contact-enabled instance ID.

        Returns:
            Scalar force magnitude in newtons.
        """
        return torch.stack(
            [
                self.contact_force(scene, f"contact_{subject}_{arm}_{index}")
                for arm, config in self.robot.arms.items()
                for index in range(len(config.finger_prim_paths))
            ]
        ).max()

    def eef_com_distance(self, scene, subject: str) -> torch.Tensor:
        """Read end-effector distance to a subject's world-space center of mass.

        Args:
            scene: Initialized scene containing robot articulations.
            subject: Entity instance ID.

        Returns:
            Scalar distance in meters, using the selected arm, minimum for either,
            or maximum when both arms are required.
        """
        distances = []
        selector = self.subject_arms.get(subject, "either")
        for name, arm in self.robot.arms.items():
            if selector not in {"either", "both", name}:
                continue
            ids, _ = scene[name].find_bodies([arm.eef_link], preserve_order=True)
            distances.append(
                self.distance(
                    scene[name].data.body_pos_w.torch[0, ids[0]],
                    self.entity_com_position(scene, subject),
                )
            )
        values = torch.stack(distances)
        return values.max() if selector == "both" else values.min()

    def arm_joint_positions(self, scene, arm: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Read ordered arm and finger joint positions.

        Args:
            scene: Initialized scene containing robot articulations.
            arm: Left/right alias or registered arm name.

        Returns:
            Arm-joint positions in radians and finger-joint positions in meters.
        """
        arm = self.resolve_arm_name(self.robot, arm)
        config = self.robot.arms[arm]
        articulation = scene[arm]
        arm_indices = [articulation.joint_names.index(name) for name in config.arm_joints]
        finger_indices = [articulation.joint_names.index(name) for name in config.finger_joints]
        positions = articulation.data.joint_pos.torch[0]
        return positions[arm_indices], positions[finger_indices]

    @staticmethod
    def is_touching(scene, sensor: str, threshold: float = 0.05) -> bool:
        return bool(TaskTerm.contact_force(scene, sensor) > threshold)

    @staticmethod
    def is_xy_aligned(first: torch.Tensor, second: torch.Tensor, tolerance: float) -> bool:
        """Check horizontal alignment of two XYZ positions.

        Args:
            first: World position [3].
            second: World position [3].
            tolerance: Strict horizontal distance limit in meters.

        Returns:
            Whether XY distance is below tolerance.
        """
        return bool(TaskTerm.distance(first[:2], second[:2]) < tolerance)

    @staticmethod
    def is_motion_settled(scene, subject: str, linear: float = 0.05, angular: float = 0.5) -> bool:
        return bool(
            TaskTerm.entity_com_linear_velocity(scene, subject).norm() < linear
            and TaskTerm.entity_com_angular_velocity(scene, subject).norm() < angular
        )

    @staticmethod
    def is_arm_qpos_within_tolerance(
        arm_qpos: torch.Tensor,
        initial_arm_qpos: torch.Tensor,
        gripper_qpos: torch.Tensor,
        initial_gripper_qpos: torch.Tensor,
        joint_tolerance: float,
        gripper_tolerance: float,
    ) -> bool:
        """Check arm and finger joint deviations using their physical units."""
        return bool(
            (arm_qpos - initial_arm_qpos).abs().max() <= joint_tolerance
            and (gripper_qpos - initial_gripper_qpos).abs().max() <= gripper_tolerance
        )

    @staticmethod
    def is_joint_settled(velocity: float, threshold: float) -> bool:
        """Check whether an articulated joint's speed is below a threshold."""
        return abs(velocity) < threshold

    @staticmethod
    def is_pose_within_tolerance(
        translation_error: float,
        angular_error: float,
        translation_tolerance: float,
        angular_tolerance: float,
    ) -> bool:
        """Check scalar root-pose errors against translation and angle limits."""
        return translation_error <= translation_tolerance and angular_error <= angular_tolerance

    @staticmethod
    def is_axis_aligned(first: torch.Tensor, second: torch.Tensor, min_cosine: float) -> bool:
        """Check whether two vectors meet a minimum cosine alignment."""
        cosine = torch.dot(first, second) / (
            torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
        )
        return bool(cosine >= min_cosine)

    @staticmethod
    def is_axis_parallel(first: torch.Tensor, second: torch.Tensor, min_abs_cosine: float) -> bool:
        """Check axis parallelism without distinguishing opposite directions."""
        cosine = torch.dot(first, second) / (
            torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
        )
        return bool(cosine.abs() >= min_abs_cosine)

    @staticmethod
    def is_axis_tilted(
        initial_axis: torch.Tensor,
        current_axis: torch.Tensor,
        minimum_angle: float,
    ) -> bool:
        """Check whether an axis has tilted by at least the required angle."""
        return bool(TaskTerm.axis_angular_distance(initial_axis, current_axis) >= minimum_angle)

    @staticmethod
    def is_transfer_count_satisfied(
        initial_target_count: int,
        current_target_count: int,
        required_transfer_count: int,
    ) -> bool:
        """Check whether a target region gained the required number of entities."""
        return current_target_count - initial_target_count >= required_transfer_count

    @staticmethod
    def is_object_group_motion_settled(
        linear_velocities: torch.Tensor,
        angular_velocities: torch.Tensor,
        linear_threshold: float,
        angular_threshold: float,
    ) -> bool:
        """Check that every rigid-object group member has low COM velocity."""
        return bool(
            (torch.linalg.vector_norm(linear_velocities, dim=-1) < linear_threshold).all()
            and (torch.linalg.vector_norm(angular_velocities, dim=-1) < angular_threshold).all()
        )

    @staticmethod
    def is_object_group_translation_settled(
        linear_velocities: torch.Tensor,
        threshold: float,
    ) -> bool:
        """Check that every rigid-object group member has low COM linear speed."""
        return bool((torch.linalg.vector_norm(linear_velocities, dim=-1) < threshold).all())

    @staticmethod
    def is_joint_reached(
        position: float,
        initial: float,
        target: float | None,
        displacement: float | None,
        direction: float,
        tolerance: float,
    ) -> bool:
        """Check an absolute joint target or signed displacement.

        Args:
            position: Current joint position in radians or meters.
            initial: Position at reset, in the same units.
            target: Absolute target, or None to use displacement.
            displacement: Required positive change when target is None.
            direction: Signed displacement direction, +1 or -1.
            tolerance: Absolute target tolerance in joint units.

        Returns:
            Whether the configured joint condition holds.
        """
        return (
            abs(position - target) <= tolerance
            if target is not None
            else direction * (position - initial) >= displacement
        )

    @staticmethod
    def rotate_vector(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """Rotate vectors using XYZW quaternions.

        Args:
            quaternion: Unit XYZW quaternion, shape [..., 4].
            vector: Vectors with broadcast-compatible shape [..., 3].

        Returns:
            Rotated vectors, shape [..., 3].
        """
        xyz, vector = torch.broadcast_tensors(quaternion[..., :3], vector)
        cross = 2.0 * torch.linalg.cross(xyz, vector)
        return vector + quaternion[..., 3:] * cross + torch.linalg.cross(xyz, cross)

    @staticmethod
    def world_points_in_entity_frame(scene, reference: str, points: torch.Tensor) -> torch.Tensor:
        """Transform world points into an entity's local coordinates.

        Args:
            scene: Initialized scene.
            reference: Reference entity instance ID.
            points: World points, shape [..., 3].

        Returns:
            Local points, shape [..., 3].
        """
        return TaskTerm.world_points_in_entity_link_frame(
            scene, reference, points
        )

    @staticmethod
    def entity_frame_points_in_world(scene, reference: str, points: torch.Tensor) -> torch.Tensor:
        """Transform entity-local points into world coordinates.

        Args:
            scene: Initialized scene.
            reference: Reference entity instance ID.
            points: Entity-local points, shape [..., 3].

        Returns:
            World points, shape [..., 3].
        """
        return TaskTerm.entity_link_frame_points_in_world(scene, reference, points)

    @staticmethod
    def entity_link_pose(
        scene: InteractiveScene, entity: str, link: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read one entity root or rigid-body-link world pose.

        Args:
            scene: Initialized scene.
            entity: Scene entity instance ID.
            link: Exact rigid-body link name, or None for the root pose.

        Returns:
            World position [3] and XYZW orientation [4].
        """
        if link is None:
            return (
                TaskTerm.entity_root_position(scene, entity),
                TaskTerm.entity_root_orientation(scene, entity),
            )
        if not link or "/" in link:
            raise ValueError(f"Runtime rigid-body link {link!r} must be a link name")
        asset = scene[entity]
        body_ids, body_names = asset.find_bodies([link], preserve_order=True)
        if len(body_ids) != 1 or body_names != [link]:
            raise ValueError(f"Runtime entity {entity!r} has no unique link {link!r}")
        index = body_ids[0]
        return (
            asset.data.body_link_pos_w.torch[0, index],
            asset.data.body_link_quat_w.torch[0, index],
        )

    @staticmethod
    def world_points_in_entity_link_frame(
        scene: InteractiveScene,
        reference: str,
        points: torch.Tensor,
        link: str | None = None,
    ) -> torch.Tensor:
        """Transform world points into an entity root or link frame.

        Args:
            scene: Initialized scene.
            reference: Reference entity instance ID.
            points: World points, shape [3] or [N, 3].
            link: Exact reference rigid-body link name, or None for the root.

        Returns:
            Local points with the same shape as ``points``.
        """
        position, orientation = TaskTerm.entity_link_pose(scene, reference, link)
        inverse = orientation.clone()
        inverse[:3] *= -1
        return TaskTerm.rotate_vector(inverse, points - position)

    @staticmethod
    def entity_link_frame_points_in_world(
        scene: InteractiveScene,
        reference: str,
        points: torch.Tensor,
        link: str | None = None,
    ) -> torch.Tensor:
        """Transform root or link-frame points into world coordinates.

        Args:
            scene: Initialized scene.
            reference: Reference entity instance ID.
            points: Local points, shape [3] or [N, 3].
            link: Exact reference rigid-body link name, or None for the root.

        Returns:
            World points with the same shape as ``points``.
        """
        position, orientation = TaskTerm.entity_link_pose(scene, reference, link)
        return TaskTerm.rotate_vector(orientation, points) + position

    @staticmethod
    def entity_bounds_corners_world(scene, task_scene, entity_name: str) -> torch.Tensor:
        """Return an entity's local asset-bounds corners in world coordinates.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing the entity asset ID.
            entity_name: Scene object instance ID.

        Returns:
            Eight world-space XYZ corners, shape [8, 3].
        """
        obj = task_scene.entity(entity_name)
        minimum, maximum = _asset_local_bounds(obj.asset_id, obj.asset_path, obj.scale)
        position = TaskTerm.entity_root_position(scene, entity_name)
        corners = position.new_tensor(list(product(*zip(minimum, maximum, strict=True))))
        return TaskTerm.entity_frame_points_in_world(scene, entity_name, corners)

    @staticmethod
    def entity_bounds_center_world(scene, task_scene, entity_name: str) -> torch.Tensor:
        """Return the center of an entity's local asset bounds in world coordinates.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing the entity asset ID.
            entity_name: Scene object instance ID.

        Returns:
            World-space XYZ bounds center, shape [3].
        """
        return TaskTerm.entity_bounds_corners_world(scene, task_scene, entity_name).mean(dim=0)

    @staticmethod
    def relative_entity_root_pose(
        scene, subject: str, reference: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Express one entity root pose in another entity's root frame.

        Args:
            scene: Initialized scene.
            subject: Entity whose root pose is transformed.
            reference: Entity defining the destination frame.

        Returns:
            Relative root position [3] and XYZW orientation [4].
        """
        position = TaskTerm.world_points_in_entity_frame(
            scene,
            reference,
            TaskTerm.entity_root_position(scene, subject),
        )
        reference_inverse = TaskTerm.entity_root_orientation(scene, reference).clone()
        reference_inverse[:3] *= -1
        subject_orientation = TaskTerm.entity_root_orientation(scene, subject)
        first_xyz, first_w = reference_inverse[:3], reference_inverse[3]
        second_xyz, second_w = subject_orientation[:3], subject_orientation[3]
        orientation = torch.cat(
            (
                first_w * second_xyz
                + second_w * first_xyz
                + torch.linalg.cross(first_xyz, second_xyz),
                (first_w * second_w - torch.dot(first_xyz, second_xyz)).unsqueeze(0),
            )
        )
        return position, orientation

    @staticmethod
    def quaternion_angular_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """Return the shortest angular distance between XYZW quaternions."""
        cosine = torch.sum(first * second, dim=-1).abs() / (
            torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
        )
        return 2.0 * torch.acos(cosine.clamp(max=1.0))

    @staticmethod
    def axis_angular_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """Return the unsigned angle between direction vectors in radians."""
        cosine = torch.sum(first * second, dim=-1) / (
            torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
        )
        return torch.acos(cosine.clamp(min=-1.0, max=1.0))

    @staticmethod
    def signed_angle_about_axis(
        first: torch.Tensor,
        second: torch.Tensor,
        axis: torch.Tensor,
    ) -> torch.Tensor:
        """Return the signed angle from one direction to another around an axis.

        Args:
            first: Initial direction [3].
            second: Final direction [3].
            axis: Positive rotation axis [3].

        Returns:
            Wrapped signed angle in radians in ``[-pi, pi]``.
        """
        if (
            first.shape != (3,)
            or second.shape != (3,)
            or axis.shape != (3,)
            or not torch.isfinite(first).all()
            or not torch.isfinite(second).all()
            or not torch.isfinite(axis).all()
            or axis.norm() == 0
        ):
            raise ValueError("Signed angles require finite XYZ directions and a nonzero axis")
        axis = axis.to(first)
        axis = axis / axis.norm()
        first = first - torch.dot(first, axis) * axis
        second = second.to(first) - torch.dot(second.to(first), axis) * axis
        if first.norm() == 0 or second.norm() == 0:
            raise ValueError("Signed-angle directions cannot be parallel to the rotation axis")
        first = first / first.norm()
        second = second / second.norm()
        sine = torch.dot(axis, torch.linalg.cross(first, second))
        cosine = torch.dot(first, second)
        return torch.atan2(sine, cosine)

    @staticmethod
    def is_signed_rotation_satisfied(
        cumulative_angle: float,
        direction: float,
        minimum_angle: float,
    ) -> bool:
        """Check directed cumulative rotation against a positive minimum angle."""
        return direction * cumulative_angle >= minimum_angle

    @staticmethod
    def joint_state(scene, entity: str, joint: str) -> tuple[float, float]:
        """Read one named joint's absolute position and velocity.

        Args:
            scene: Initialized scene.
            entity: Articulation instance ID.
            joint: Exact joint name.

        Returns:
            Position and velocity in radians or meters and corresponding units/second.
        """
        articulation = scene[entity]
        for name, (lower, upper) in getattr(articulation.cfg.spawn, "joint_limits", ()):
            if name == joint and lower == upper:
                return float(lower), 0.0
        index = articulation.joint_names.index(joint)
        return float(articulation.data.joint_pos.torch[0, index]), float(
            articulation.data.joint_vel.torch[0, index]
        )

    @staticmethod
    def entity_behavior_state(scene, entity: str, field: str) -> bool:
        """Read one boolean field from an entity's authored runtime state.

        Args:
            scene: Initialized scene.
            entity: Scene instance ID with ``eva_state``.
            field: Boolean state field name.

        Returns:
            Field value for the current environment.
        """
        value = getattr(scene[entity].eva_state, field)
        return bool(value[0])

    @staticmethod
    def resolve_region_bounds(
        task_scene, target: str | None, region: dict | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve an explicit box or the target asset's simplified local bounds.

        Args:
            task_scene: Authored scene.
            target: Target instance ID, or None for a world-space box.
            region: Optional numeric box with center[3] and positive size[3].

        Returns:
            Minimum and maximum local (or world) coordinates, each shape [3].
        """
        if region is not None:
            center = torch.tensor(region["center"], dtype=torch.float32)
            size = torch.tensor(region["size"], dtype=torch.float32)
            if (
                center.shape != (3,)
                or size.shape != (3,)
                or not torch.isfinite(center).all()
                or not torch.isfinite(size).all()
                or not (size > 0).all()
            ):
                raise ValueError("target_region requires finite center[3] and positive size[3]")
            return center - size / 2, center + size / 2
        obj = task_scene.entity(target)
        minimum, maximum = _asset_local_bounds(obj.asset_id, obj.asset_path, obj.scale)
        return torch.tensor(minimum), torch.tensor(maximum)

    @staticmethod
    def region_membership(scene, points: torch.Tensor, target: str | None, bounds) -> torch.Tensor:
        """Return point membership in a closed target-local or world-space box.

        Args:
            scene: Initialized scene.
            points: World XYZ coordinates, shape [N, 3].
            target: Reference instance ID, or None for world coordinates.
            bounds: Minimum and maximum box vectors, each [3].

        Returns:
            Membership mask, shape [N].
        """
        local = (
            TaskTerm.world_points_in_entity_frame(scene, target, points)
            if target is not None
            else points
        )
        minimum, maximum = (value.to(local) for value in bounds)
        return ((local >= minimum) & (local <= maximum)).all(dim=-1)

    @staticmethod
    def is_inside_container(
        scene,
        task_scene,
        subject: str,
        target: str,
        bounds,
        margin: float = 0.01,
        measurements: dict | None = None,
    ) -> bool:
        """Check that an entity's projected center and lowest bound enter a container.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing subject asset IDs.
            subject: Subject instance ID.
            target: Container instance ID defining the comparison frame.
            bounds: Container-region minimum and maximum, each shape [3].
            margin: XY wall margin and minimum insertion depth in meters.

            measurements: Optional output mapping for the raw geometry used in this check.

        Returns:
            Whether the simplified inside relation holds.
        """
        corners = TaskTerm.world_points_in_entity_frame(
            scene,
            target,
            TaskTerm.entity_bounds_corners_world(scene, task_scene, subject),
        )
        center = corners.mean(dim=0)
        lower, upper = (value.to(corners) for value in bounds)
        if measurements is not None:
            measurements.update(
                center_m=center.tolist(), lower_m=lower.tolist(), upper_m=upper.tolist(),
                bottom_z_m=float(corners[:, 2].min()),
            )
        return bool(
            ((center[:2] >= lower[:2] + margin) & (center[:2] <= upper[:2] - margin)).all()
            and corners[:, 2].min() <= upper[2] - margin
        )

    @staticmethod
    def is_entity_within_region(
        scene,
        task_scene,
        subject: str,
        target: str | None,
        bounds,
        measurements: dict | None = None,
    ) -> bool:
        """Check whether an entity's asset-bounds center lies in a box region.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing the subject asset ID.
            subject: Subject instance ID.
            target: Reference entity, or None for a world-space region.
            bounds: Region minimum and maximum, each shape [3].

            measurements: Optional output mapping for the raw geometry used in this check.

        Returns:
            Whether the world bounds center lies inside the region.
        """
        center = TaskTerm.entity_bounds_center_world(scene, task_scene, subject)
        local = (
            TaskTerm.world_points_in_entity_frame(scene, target, center.unsqueeze(0))
            if target is not None else center.unsqueeze(0)
        )
        lower, upper = (value.to(local) for value in bounds)
        if measurements is not None:
            measurements.update(
                center_m=local[0].tolist(), lower_m=lower.tolist(), upper_m=upper.tolist(),
            )
        return bool(((local >= lower) & (local <= upper)).all(dim=-1)[0])

    @staticmethod
    def is_entity_fully_within_region(
        scene,
        task_scene,
        subject: str,
        target: str | None,
        bounds,
        margin: float = 0.0,
        target_link: str | None = None,
        measurements: dict | None = None,
    ) -> bool:
        """Check that all subject bounds corners lie inside a target region.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing the subject asset ID.
            subject: Subject entity instance ID.
            target: Reference entity, or None for a world-space region.
            bounds: Region minimum and maximum in the target frame, each [3].
            margin: Inward margin applied to every region face in meters.
            target_link: Target rigid-body link name, or None for its root.
            measurements: Optional output mapping for the transformed corners.

        Returns:
            Whether all eight simplified subject-bounds corners are contained.
        """
        if target is None and target_link is not None:
            raise ValueError("target_link requires a target entity")
        corners_world = TaskTerm.entity_bounds_corners_world(scene, task_scene, subject)
        corners = (
            TaskTerm.world_points_in_entity_link_frame(
                scene, target, corners_world, target_link
            )
            if target is not None
            else corners_world
        )
        lower, upper = (value.to(corners) for value in bounds)
        lower = lower + margin
        upper = upper - margin
        inside = ((corners >= lower) & (corners <= upper)).all(dim=-1)
        if measurements is not None:
            measurements.update(
                corners_m=corners.tolist(),
                lower_m=lower.tolist(),
                upper_m=upper.tolist(),
                margin_m=margin,
                outside_corner_count=int((~inside).sum()),
            )
        return bool(inside.all())

    @staticmethod
    def is_entity_point_within_region(
        scene,
        subject: str,
        subject_point: torch.Tensor,
        target: str | None,
        bounds,
    ) -> bool:
        """Check whether one subject-local point lies in a target-local region.

        Args:
            scene: Initialized scene.
            subject: Entity defining the point's source frame.
            subject_point: Point in the subject frame, shape [3].
            target: Entity defining the destination frame, or None for world coordinates.
            bounds: Region minimum and maximum, each shape [3].

        Returns:
            Whether the transformed point lies inside the closed region.
        """
        point = TaskTerm.entity_frame_points_in_world(scene, subject, subject_point)
        return bool(TaskTerm.region_membership(scene, point.unsqueeze(0), target, bounds)[0])

    @staticmethod
    def is_entity_point_within_link_region(
        scene,
        subject: str,
        subject_point: torch.Tensor,
        target: str | None,
        bounds,
        target_link: str | None = None,
    ) -> bool:
        """Check one subject-frame point against a root or link-frame region."""
        point_world = TaskTerm.entity_frame_points_in_world(scene, subject, subject_point)
        if target is None:
            point = point_world
        else:
            point = TaskTerm.world_points_in_entity_link_frame(
                scene, target, point_world, target_link
            )
        lower, upper = (value.to(point) for value in bounds)
        return bool(((point >= lower) & (point <= upper)).all())

    @staticmethod
    def is_on_surface(
        scene,
        task_scene,
        subject: str,
        target: str,
        bounds,
        height_tolerance: float,
    ) -> bool:
        """Check bounds-center overlap and bottom height against a target surface.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing the subject asset ID.
            subject: Subject instance ID.
            target: Entity defining the support frame.
            bounds: Target minimum and maximum, each shape [3].
            height_tolerance: Maximum bottom-to-surface distance in meters.

        Returns:
            Whether the subject lies on the target's upper surface geometrically.
        """
        corners = TaskTerm.world_points_in_entity_frame(
            scene,
            target,
            TaskTerm.entity_bounds_corners_world(scene, task_scene, subject),
        )
        center = corners.mean(dim=0)
        lower, upper = (value.to(corners) for value in bounds)
        return bool(
            ((center[:2] >= lower[:2]) & (center[:2] <= upper[:2])).all()
            and abs(float(corners[:, 2].min() - upper[2])) <= height_tolerance
        )

    @staticmethod
    def is_supported_on(
        scene,
        task_scene,
        subject: str,
        target: str,
        bounds,
        contact_force: float,
        contact_threshold: float,
        measurements: dict | None = None,
    ) -> bool:
        """Check projected support-center containment and direct target contact.

        Args:
            scene: Initialized scene.
            task_scene: Authored scene containing the subject asset ID.
            subject: Subject instance ID.
            target: Supporting entity instance ID.
            bounds: Support-region minimum and maximum, each shape [3].
            contact_force: Current subject-target contact force in newtons.
            contact_threshold: Strict contact threshold in newtons.

            measurements: Optional output mapping for the raw geometry used in this check.

        Returns:
            Whether the bounds-center projection is supported by direct contact.
        """
        center = TaskTerm.world_points_in_entity_frame(
            scene,
            target,
            TaskTerm.entity_bounds_center_world(scene, task_scene, subject),
        )
        lower, upper = (value.to(center) for value in bounds)
        if measurements is not None:
            measurements.update(
                center_m=center.tolist(), lower_m=lower.tolist(), upper_m=upper.tolist(),
            )
        return bool(
            ((center[:2] >= lower[:2]) & (center[:2] <= upper[:2])).all()
            and contact_force > contact_threshold
        )

    @staticmethod
    def resolve_arm_name(robot, name: str) -> str:
        """Resolve a left/right alias or an exact registered arm name."""
        resolved = f"{name}_arm" if name in {"left", "right"} else name
        if resolved not in robot.arms:
            raise ValueError(f"Unknown arm {name!r}")
        return resolved

    @staticmethod
    def entity_root_position(scene: InteractiveScene, entity_name: str) -> torch.Tensor:
        """Read an entity root actor-frame position in world coordinates."""
        entity = scene[entity_name]
        data = getattr(entity, "data", None)
        if data is not None and hasattr(data, "root_pos_w"):
            return data.root_pos_w.torch[0]
        position, _ = entity.get_world_poses()
        return position.torch[0]

    @staticmethod
    def entity_root_orientation(scene: InteractiveScene, entity_name: str) -> torch.Tensor:
        """Read an entity root actor-frame orientation in world XYZW coordinates."""
        entity = scene[entity_name]
        data = getattr(entity, "data", None)
        if data is not None and hasattr(data, "root_quat_w"):
            return data.root_quat_w.torch[0]
        _, orientation = entity.get_world_poses()
        return orientation.torch[0]

    @staticmethod
    def entity_com_position(scene: InteractiveScene, entity_name: str) -> torch.Tensor:
        """Read an entity center-of-mass position in world coordinates."""
        return scene[entity_name].data.root_com_pos_w.torch[0]

    @staticmethod
    def entity_com_linear_velocity(scene: InteractiveScene, entity_name: str) -> torch.Tensor:
        """Read an entity center-of-mass linear velocity in world coordinates."""
        entity = scene[entity_name]
        if not hasattr(entity, "data"):
            return torch.zeros_like(TaskTerm.entity_root_position(scene, entity_name))
        return entity.data.root_lin_vel_w.torch[0]

    @staticmethod
    def entity_com_angular_velocity(scene: InteractiveScene, entity_name: str) -> torch.Tensor:
        """Read an entity center-of-mass angular velocity in world coordinates."""
        entity = scene[entity_name]
        if not hasattr(entity, "data"):
            return torch.zeros_like(TaskTerm.entity_root_position(scene, entity_name))
        return entity.data.root_ang_vel_w.torch[0]

    @staticmethod
    def object_group_root_positions(scene, group: str) -> torch.Tensor:
        """Read group-member actor-frame positions in world coordinates."""
        return scene[group].data.body_link_pos_w.torch[0]

    @staticmethod
    def object_group_count_in_region(scene, group: str, target: str | None, bounds) -> int:
        """Count object-group member roots inside a target-local or world-space box."""
        positions = TaskTerm.object_group_root_positions(scene, group)
        return int(TaskTerm.region_membership(scene, positions, target, bounds).sum())

    @staticmethod
    def entity_count_in_region(
        scene,
        task_scene,
        subjects: tuple[str, ...],
        target: str | None,
        bounds,
    ) -> int:
        """Count named entities whose asset-bounds centers lie in a region.

        Args:
            scene: Initialized scene containing the runtime entities.
            task_scene: Authored scene containing the entity asset IDs.
            subjects: Entity instance IDs to count.
            target: Reference entity, or None for a world-space region.
            bounds: Region minimum and maximum, each shape [3].

        Returns:
            Number of entity bounds centers inside the region.
        """
        centers = torch.stack(
            [
                TaskTerm.entity_bounds_center_world(scene, task_scene, subject)
                for subject in subjects
            ]
        )
        return int(TaskTerm.region_membership(scene, centers, target, bounds).sum())

    @staticmethod
    def object_group_com_linear_velocities(scene, group: str) -> torch.Tensor:
        """Read group-member center-of-mass linear velocities in world coordinates."""
        return scene[group].data.body_com_lin_vel_w.torch[0]

    @staticmethod
    def object_group_com_angular_velocities(scene, group: str) -> torch.Tensor:
        """Read group-member center-of-mass angular velocities in world coordinates."""
        return scene[group].data.body_com_ang_vel_w.torch[0]

    @staticmethod
    def contact_force(scene: InteractiveScene, sensor_name: str) -> torch.Tensor:
        """Return the largest contact-force magnitude reported by a sensor."""
        data = scene[sensor_name].data
        forces = (
            data.force_matrix_w.torch[0]
            if data.force_matrix_w is not None
            else data.net_forces_w.torch[0]
        )
        return torch.linalg.vector_norm(forces, dim=-1).max()

    @staticmethod
    def distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """Return Euclidean distance between two vectors."""
        return torch.linalg.vector_norm(first - second)

    @staticmethod
    def projected_displacement(
        current: torch.Tensor, initial: torch.Tensor, direction: torch.Tensor
    ) -> torch.Tensor:
        """Return displacement projected onto a normalized direction."""
        direction = direction.to(current)
        unit = direction / torch.linalg.vector_norm(direction)
        return torch.dot(current - initial, unit)

    @staticmethod
    def stable_counter(previous: int, condition: bool) -> int:
        """Increment a consecutive-condition counter or reset it."""
        return previous + 1 if condition else 0


def vector3(value) -> torch.Tensor:
    """Validate a finite, nonzero direction and return its unit vector."""
    vector = torch.tensor(value, dtype=torch.float32)
    if vector.shape != (3,) or not torch.isfinite(vector).all() or vector.norm() < 1e-6:
        raise ValueError("Direction must be a finite nonzero XYZ vector")
    return vector / vector.norm()


def positive(value: float) -> float:
    """Reject nonfinite or nonpositive tolerances and distances."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Threshold must be finite and positive")
    return value


def full_footprint(corners, bounds, margin: float = 0.005) -> bool:
    """Check every projected corner against a support-local rectangle."""
    lower, upper = (value.to(corners) for value in bounds)
    return bool(
        (corners[:, :2] >= lower[:2] - margin).all()
        and (corners[:, :2] <= upper[:2] + margin).all()
    )


class RigidTransferObservation:
    """Share rigid-body observations without advancing any milestone counters."""

    def __init__(self, term: TaskTerm, params: dict) -> None:
        self.term = term
        self.subject = params["subject"]
        self.support = params["support_surface"]
        term.require_entities(self.subject, self.support)
        if term.scene.entity(self.subject).fixed:
            raise ValueError("Action-transfer subject must be dynamic")
        term.contact_subjects.add(self.subject)
        self.bounds = term.resolve_region_bounds(
            term.scene, self.support, params.get("support_region")
        )
        self.sensor = "transfer_subject_support"
        self.height_tolerance = positive(params.get("height_tolerance_m", 0.015))
        self.lift_height = positive(params.get("lift_height_m", 0.025))
        self.final_lift_height = positive(params.get("final_lift_height_m", self.lift_height))
        self.final_linear_velocity_threshold = positive(
            params.get("final_linear_velocity_threshold_mps", 0.04)
        )
        self.final_angular_velocity_threshold = positive(
            params.get("final_angular_velocity_threshold_radps", 0.5)
        )
        self.local_axis = vector3(params.get("local_axis", [0, 0, 1]))
        self.support_axis = int(params.get("support_axis", 2))
        self.support_sign = int(params.get("support_sign", 1))
        if self.support_axis not in {0, 1, 2} or self.support_sign not in {-1, 1}:
            raise ValueError("Support axis must be 0/1/2 and sign must be -1/+1")
        self.particle_group = params.get("particle_group")
        self.particle_bounds = None
        if self.particle_group is not None:
            term.require_object_groups(self.particle_group)
            self.particle_bounds = term.resolve_region_bounds(
                term.scene, self.subject, params["contents_region"]
            )
        self.minimum_retained_fraction = float(params.get("minimum_retained_fraction", 0.9))
        if not 0 < self.minimum_retained_fraction <= 1:
            raise ValueError("minimum_retained_fraction must be in (0, 1]")

    def sensors(self) -> tuple[SensorRequirement, ...]:
        return (SensorRequirement(self.sensor, self.subject, (self.support,)),)

    def reset(self, scene) -> None:
        """Capture reference poses after the scene has settled."""
        term = self.term
        self.initial_position = term.entity_root_position(scene, self.subject).clone()
        self.initial_orientation = term.entity_root_orientation(scene, self.subject).clone()
        self.initial_axis = term.rotate_vector(
            self.initial_orientation, self.local_axis.to(self.initial_orientation)
        )
        self.initial_support_position = term.entity_root_position(scene, self.support).clone()
        self.initial_support_orientation = term.entity_root_orientation(scene, self.support).clone()
        self.contents_lost = False
        if self.particle_group is not None:
            self.initial_count = len(term.object_group_root_positions(scene, self.particle_group))
            self.contents_lost = self.initial_count == 0

    def observe(self, scene) -> dict:
        """Read pose, actual support, release and optional contents retention."""
        term = self.term
        position = term.entity_root_position(scene, self.subject)
        orientation = term.entity_root_orientation(scene, self.subject)
        corners = term.world_points_in_entity_frame(
            scene, self.support, term.entity_bounds_corners_world(scene, term.scene, self.subject)
        )
        axis = term.rotate_vector(orientation, self.local_axis.to(orientation))
        force = float(term.contact_force(scene, self.sensor))
        order = [index for index in range(3) if index != self.support_axis] + [self.support_axis]
        support_corners = corners[:, order].clone()
        support_corners[:, 2] *= self.support_sign
        support_bounds = torch.stack(self.bounds)[:, order].clone().to(corners)
        support_bounds[:, 2] *= self.support_sign
        support_bounds = support_bounds.sort(dim=0).values
        on_plane = (
            abs(float(support_corners[:, 2].min() - support_bounds[1][2]))
            <= self.height_tolerance
        )
        footprint = full_footprint(support_corners, support_bounds)
        support_unchanged = bool(
            (term.entity_root_position(scene, self.support) - self.initial_support_position).norm()
            <= 0.025
            and term.quaternion_angular_distance(
                term.entity_root_orientation(scene, self.support), self.initial_support_orientation
            ) <= 0.25
        )
        retained_fraction = 1.0
        if self.particle_group is not None:
            count = term.object_group_count_in_region(
                scene, self.particle_group, self.subject, self.particle_bounds
            )
            retained_fraction = count / max(1, self.initial_count)
            self.contents_lost |= retained_fraction < self.minimum_retained_fraction
        position_delta = position - self.initial_position
        lift_height = float(position_delta[2])
        return {
            "position_delta": position_delta,
            "axis": axis,
            "axis_up_cosine": float(axis[2]),
            "axis_initial_cosine": float(axis @ self.initial_axis.to(axis)),
            "local_corners": corners,
            "lifted": lift_height >= self.lift_height,
            "final_lifted": lift_height >= self.final_lift_height,
            "support_force_n": force,
            "footprint_inside": footprint,
            "on_plane": on_plane,
            "supported": on_plane and footprint and force > 0.01,
            "support_unchanged": support_unchanged,
            "released": term.is_released(scene, self.subject),
            "settled": term.is_motion_settled(
                scene,
                self.subject,
                self.final_linear_velocity_threshold,
                self.final_angular_velocity_threshold,
            ),
            "retained_fraction": retained_fraction,
            "contents_ok": not self.contents_lost,
        }

    def held(self, scene, arm: str | None = None) -> bool:
        """Require current opposing-finger contact from the selected arm."""
        selector = arm or self.term.subject_arms[self.subject]
        if selector == "either":
            return any(
                self.term.is_arm_contact(scene, self.subject, name, grasp=True)
                for name in self.term.robot.arms
            )
        return self.term.is_arm_contact(scene, self.subject, selector, grasp=True)


_TERM_REGISTRY: dict[str, type[TaskTerm]] = {}


def register_term(name: str):
    """Register a YAML success-term name."""

    def decorator(cls: type[TaskTerm]) -> type[TaskTerm]:
        _TERM_REGISTRY[name] = cls
        return cls

    return decorator


def build_term(scene: Scene, robot: Robot) -> TaskTerm:
    """Build the evaluator selected by one task item's success configuration."""
    spec = scene.success
    function_name = spec["func"]
    term_cls = _TERM_REGISTRY.get(function_name)
    if term_cls is None:
        raise ValueError(
            f"Unknown success function {function_name!r}; choose from {sorted(_TERM_REGISTRY)}"
        )
    return term_cls(scene, robot, dict(spec.get("params", {})))


__all__ = [
    "RigidTransferObservation",
    "full_footprint",
    "positive",
    "vector3",
    "SensorRequirement",
    "TaskResult",
    "TaskTerm",
    "build_term",
    "register_term",
]
