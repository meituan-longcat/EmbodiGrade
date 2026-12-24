"""Direct Isaac Lab runtime without Gym, managers, rewards, or RL dependencies."""

from __future__ import annotations

import logging
import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import omni.usd
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import combine_frame_transforms
from omni.physx import get_physx_interface
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt

from eva_sim import SIM_METADATA_SCHEMA_VERSION
from eva_sim.content import ASSET_DIR, OBJECTS, Arm
from eva_sim.content.object_behaviors import create_wipe_surface_state
from eva_sim.core import render
from eva_sim.core.render import draw_step_cue
from eva_sim.core.seed import (
    DEFAULT_SIMULATION_SEED,
    configure_simulation_seed,
    initialize_replicator_seed,
    normalize_simulation_seed,
)
from eva_sim.core.sensors import attach_compound_contacts
from eva_sim.tasks.base import (
    SceneBuilder,
    apply_arm_contact,
    arm_prim_path,
    filter_arm_table_collision,
    snap_joint_positions,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from eva_sim.tasks.base import BaseTask, Pose, Scene


class LiquidState:
    """Bind USD particle sets and capture, publish, or restore their state."""

    def __init__(self, stage: Usd.Stage, scene: InteractiveScene, config: Scene) -> None:
        self.stage = stage
        self.scene = scene
        self.prims: dict[str, UsdGeom.PointInstancer] = {}
        self._surface_paths: dict[str, str] = {}
        self.initial_states: dict[str, dict[str, object]] = {}
        environment_prim_path = scene.env_prim_paths[0]
        for liquid in config.liquids:
            prim_path = f"{environment_prim_path}/{liquid.instance_id}"
            prim = UsdGeom.PointInstancer.Get(stage, prim_path)
            self.prims[liquid.instance_id] = prim
            self._surface_paths[liquid.instance_id] = f"{prim_path}_system/Isosurface"
            self.initial_states[liquid.instance_id] = self._read_particles(prim)
        self.publish_positions()

    @staticmethod
    def _read_positions(prim: UsdGeom.PointInstancer) -> np.ndarray:
        """Read physical particles instead of render-side smoothed positions."""
        simulation_points = PhysxSchema.PhysxParticleSetAPI(
            prim.GetPrim()
        ).GetSimulationPointsAttr()
        positions = (
            simulation_points.Get()
            if simulation_points.HasAuthoredValue()
            else prim.GetPositionsAttr().Get()
        )
        return np.asarray(positions, dtype=np.float32).copy()

    @staticmethod
    def _read_particles(prim: UsdGeom.PointInstancer) -> dict[str, np.ndarray]:
        """Read one point-instancer's positions and velocities as CPU arrays."""
        positions = LiquidState._read_positions(prim)
        velocities = np.asarray(prim.GetVelocitiesAttr().Get(), dtype=np.float32).copy()
        return {"positions": positions, "velocities": velocities}

    @staticmethod
    def _read_surface(prim: UsdGeom.Mesh) -> dict[str, np.ndarray] | None:
        """Read generated isosurface geometry when PhysX has authored it."""
        if not prim.GetPrim().IsValid():
            return None
        points = prim.GetPointsAttr().Get()
        face_vertex_counts = prim.GetFaceVertexCountsAttr().Get()
        face_vertex_indices = prim.GetFaceVertexIndicesAttr().Get()
        if points is None or face_vertex_counts is None or face_vertex_indices is None:
            return None
        surface = {
            "points": np.asarray(points, dtype=np.float32).copy(),
            "face_vertex_counts": np.asarray(face_vertex_counts, dtype=np.int32).copy(),
            "face_vertex_indices": np.asarray(face_vertex_indices, dtype=np.int32).copy(),
        }
        normals = prim.GetNormalsAttr().Get()
        if normals is not None:
            surface["normals"] = np.asarray(normals, dtype=np.float32).copy()
        return surface

    def read_arrays(self) -> dict[str, dict[str, object]]:
        """Read particle and generated isosurface state into CPU arrays."""
        return {
            instance_id: {
                **self._read_particles(prim),
                "surface": self._read_surface(
                    UsdGeom.Mesh.Get(self.stage, self._surface_paths[instance_id])
                ),
            }
            for instance_id, prim in self.prims.items()
        }

    def publish_positions(self) -> dict[str, np.ndarray]:
        """Expose the latest world-space particles to task success terms."""
        positions = {
            instance_id: self._read_positions(prim)
            for instance_id, prim in self.prims.items()
        }
        self.scene.eva_liquid_positions = positions
        self.scene.eva_liquid_surfaces = {
            instance_id: self._read_surface(
                UsdGeom.Mesh.Get(self.stage, self._surface_paths[instance_id])
            )
            for instance_id in self.prims
        }
        return positions

    def _write_arrays(self, instance_id: str, state: dict[str, object]) -> None:
        prim = self.prims[instance_id]
        positions = np.ascontiguousarray(state["positions"], dtype=np.float32)
        velocities = np.ascontiguousarray(state["velocities"], dtype=np.float32)
        prim.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
        prim.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocities))
        surface = state.get("surface")
        if surface is None:
            return
        mesh = UsdGeom.Mesh.Get(self.stage, self._surface_paths[instance_id])
        points_attr = mesh.GetPointsAttr()
        # PhysX authors its surface in a session layer that overrides root-layer edits.
        edit_layer = points_attr.GetPropertyStack()[0].layer
        with Usd.EditContext(self.stage, edit_layer):
            points_attr.Set(
                Vt.Vec3fArray.FromNumpy(
                    np.ascontiguousarray(surface["points"], dtype=np.float32).reshape(-1, 3)
                )
            )
            mesh.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(
                    np.ascontiguousarray(surface["face_vertex_counts"], dtype=np.int32)
                )
            )
            mesh.GetFaceVertexIndicesAttr().Set(
                Vt.IntArray.FromNumpy(
                    np.ascontiguousarray(surface["face_vertex_indices"], dtype=np.int32)
                )
            )
            if "normals" in surface:
                mesh.GetNormalsAttr().Set(
                    Vt.Vec3fArray.FromNumpy(
                        np.ascontiguousarray(surface["normals"], dtype=np.float32).reshape(-1, 3)
                    )
                )

    def write(self, states: dict[str, dict[str, object]]) -> None:
        """Restore cached initial particle and optional isosurface geometry state."""
        for instance_id, state in states.items():
            self._write_arrays(instance_id, state)
        self.publish_positions()


JOINT_DISTANCE_TOLERANCE_M = 0.02


class SimulationStateError(RuntimeError):
    """Raised when a robot state cannot be safely passed to the next simulation step."""


@dataclass(frozen=True)
class _JointRelation:
    joint_path: str
    joint_name: str
    body0_name: str
    body1_name: str
    body0_index: int
    body1_index: int
    maximum_origin_distance_m: float


class RobotStateGuard:
    """Validate one IsaacLab articulation after each physical simulation step.

    The body-origin bound follows directly from the two USD joint-frame offsets:
    ``|body1 - body0| <= |localPos0| + |localPos1| + prismatic travel``.
    Revolute and fixed joints contribute no travel term.  The guard only reads
    state and raises; it never alters PhysX state or collision settings.
    """

    def __init__(self, stage: Usd.Stage, articulation_prim_path: str, robot) -> None:
        self.stage = stage
        self.articulation_prim_path = articulation_prim_path
        self.robot = robot
        self.arm_name = articulation_prim_path.rstrip("/").rsplit("/", 1)[-1]
        self._body_names = tuple(robot.body_names)
        self._body_indices = {name: index for index, name in enumerate(self._body_names)}
        if len(self._body_indices) != len(self._body_names):
            raise ValueError(f"Articulation {articulation_prim_path!r} has duplicate body names")
        self._joint_names = tuple(robot.joint_names)
        self._joint_relations = self._read_joint_relations()
        self._relation_body0_indices = torch.tensor(
            [relation.body0_index for relation in self._joint_relations],
            dtype=torch.long,
            device=robot.device,
        )
        self._relation_body1_indices = torch.tensor(
            [relation.body1_index for relation in self._joint_relations],
            dtype=torch.long,
            device=robot.device,
        )
        self._relation_bounds_m = torch.tensor(
            [relation.maximum_origin_distance_m for relation in self._joint_relations],
            dtype=torch.float32,
            device=robot.device,
        )

    def check(self) -> None:
        """Raise ``SimulationStateError`` when any current robot state is invalid."""
        data = self.robot.data
        joint_pos = data.joint_pos.torch
        joint_vel = data.joint_vel.torch
        body_pos = data.body_link_pos_w.torch
        body_quat = data.body_link_quat_w.torch
        body_lin_vel = data.body_link_lin_vel_w.torch
        body_ang_vel = data.body_link_ang_vel_w.torch

        fields = (
            ("joint_pos", joint_pos, self._joint_names, "joint"),
            ("joint_vel", joint_vel, self._joint_names, "joint"),
            ("body_link_pos_w", body_pos, self._body_names, "body"),
            ("body_link_quat_w", body_quat, self._body_names, "body"),
            ("body_link_lin_vel_w", body_lin_vel, self._body_names, "body"),
            ("body_link_ang_vel_w", body_ang_vel, self._body_names, "body"),
        )
        self._check_state_finite(fields)

        distance = torch.linalg.vector_norm(
            body_pos[:, self._relation_body1_indices] - body_pos[:, self._relation_body0_indices],
            dim=-1,
        )
        exceeded = distance > self._relation_bounds_m
        if bool(torch.any(exceeded)):
            env_index, relation_index = torch.nonzero(exceeded, as_tuple=False)[0].tolist()
            relation = self._joint_relations[relation_index]
            measured = float(distance[env_index, relation_index].detach().cpu().item())
            limit = relation.maximum_origin_distance_m
            limit_text = "unbounded" if math.isinf(limit) else f"{limit:.6g}m"
            raise SimulationStateError(
                f"arm={self.arm_name} env={env_index} joint={relation.joint_name} "
                f"body0={relation.body0_name} body1={relation.body1_name} "
                f"measurement=origin_distance:{measured:.6g}m limit={limit_text} "
                f"joint_path={relation.joint_path}"
            )

    def _read_joint_relations(self) -> tuple[_JointRelation, ...]:
        root = self.stage.GetPrimAtPath(self.articulation_prim_path)
        if not root.IsValid():
            raise ValueError(f"Invalid articulation prim path: {self.articulation_prim_path!r}")

        joint_prims = tuple(prim for prim in Usd.PrimRange(root) if prim.IsA(UsdPhysics.Joint))
        if not joint_prims:
            raise ValueError(
                f"No USD physics joints found for articulation {self.articulation_prim_path!r}"
            )

        relations = []
        for prim in joint_prims:
            joint = UsdPhysics.Joint(prim)
            body0_targets = joint.GetBody0Rel().GetTargets()
            body1_targets = joint.GetBody1Rel().GetTargets()
            if len(body0_targets) != 1 or len(body1_targets) != 1:
                continue
            body0_name = self._resolve_body_name(body0_targets[0])
            body1_name = self._resolve_body_name(body1_targets[0])
            if body0_name is None or body1_name is None:
                continue

            position0 = joint.GetLocalPos0Attr().Get()
            position1 = joint.GetLocalPos1Attr().Get()
            if position0 is None or position1 is None:
                raise ValueError(f"Joint {prim.GetPath()} has no localPos0/localPos1")
            offset = sum(
                math.sqrt(sum(float(component) ** 2 for component in position))
                for position in (position0, position1)
            )
            if not math.isfinite(offset):
                raise ValueError(f"USD joint offset is non-finite: {prim.GetPath()}")
            travel = self._prismatic_travel(prim)
            relations.append(
                _JointRelation(
                    joint_path=str(prim.GetPath()),
                    joint_name=prim.GetName(),
                    body0_name=body0_name,
                    body1_name=body1_name,
                    body0_index=self._body_indices[body0_name],
                    body1_index=self._body_indices[body1_name],
                    maximum_origin_distance_m=(
                        offset + travel + JOINT_DISTANCE_TOLERANCE_M
                        if math.isfinite(travel)
                        else math.inf
                    ),
                )
            )
        if not relations:
            raise ValueError(
                f"USD joints for {self.articulation_prim_path!r} do not map to robot body_names"
            )
        return tuple(relations)

    def _resolve_body_name(self, target_path) -> str | None:
        leaf = str(target_path).rsplit("/", 1)[-1]
        return leaf if leaf in self._body_indices else None

    @staticmethod
    def _prismatic_travel(prim: Usd.Prim) -> float:
        if not prim.IsA(UsdPhysics.PrismaticJoint):
            return 0.0
        joint = UsdPhysics.PrismaticJoint(prim)
        lower = joint.GetLowerLimitAttr().Get()
        upper = joint.GetUpperLimitAttr().Get()
        if lower is None or upper is None:
            return math.inf
        lower = float(lower)
        upper = float(upper)
        if not math.isfinite(lower) or not math.isfinite(upper):
            return math.inf
        if lower > upper:
            raise ValueError(f"Prismatic joint {prim.GetPath()} has reversed limits")
        return max(abs(lower), abs(upper))

    def _check_state_finite(self, fields) -> None:
        finite = torch.stack(
            tuple(torch.isfinite(tensor).all() for _, tensor, _, _ in fields)
        ).all()
        if bool(finite):
            return
        for field, tensor, names, kind in fields:
            invalid = ~torch.isfinite(tensor)
            if not bool(torch.any(invalid)):
                continue
            index = torch.nonzero(invalid, as_tuple=False)[0].tolist()
            env_index = int(index[0])
            item_index = int(index[1]) if len(index) > 1 else None
            item_name = names[item_index] if item_index is not None else "?"
            value = tensor[tuple(index)].detach().cpu().item()
            raise SimulationStateError(
                f"arm={self.arm_name} env={env_index} {kind}={item_name} "
                f"measurement={field}[{','.join(str(part) for part in index)}]={value!r} "
                f"is non-finite"
            )


@dataclass(frozen=True)
class Observation:
    """One policy-facing control frame.

    Args:
        images: Three RGB uint8 arrays keyed by EmbodiGrade camera name.
        qpos: Ordered joint state, shape [action_dim].
        task_result: Uniform task result envelope, or None when evaluation is disabled.
        frame_id: Episode-local control frame index.
        sim_time: Episode-local simulation time in seconds.
    """

    images: dict[str, np.ndarray]
    qpos: np.ndarray
    task_result: dict | None
    frame_id: int
    sim_time: float

    @property
    def success(self) -> bool | None:
        """Return the envelope's terminal success bit for control-loop compatibility."""
        return None if self.task_result is None else bool(self.task_result["success"])


@dataclass(frozen=True)
class _ArmBinding:
    name: str
    arm: Arm
    joint_ids: tuple[int, ...]
    finger_ids: tuple[int, int]
    body_id: int


class EVASimRuntime:
    """Run one physical task and expose QPos, EEF, image, and state-replay APIs.

    Args:
        sim: Initialized Isaac Lab simulation context.
        task: Concrete pick-and-place task.
        decimation: Number of physics steps executed for one policy action.
        render_steps: Whether each physics substep pumps the renderer.
        config_name: Task config name used in runtime metadata, or None for direct
            runtime construction.
        render_profile: Runtime renderer and accumulation settings.
        render_on_reset: Whether initialization and resets return rendered images.
    """

    def __init__(
        self,
        sim: SimulationContext,
        task: BaseTask,
        decimation: int = 5,
        render_steps: bool = True,
        config_name: str | None = None,
        render_profile: dict | None = None,
        enhanced_determinism: bool | None = None,
        simulation_seed: int | None = DEFAULT_SIMULATION_SEED,
        render_on_reset: bool = True,
    ) -> None:
        self.sim = sim
        self.task = task
        self.simulation_seed = normalize_simulation_seed(simulation_seed)
        configure_simulation_seed(self.simulation_seed)
        self.config_name = "configured" if config_name is None else config_name
        onboard_camera_names = tuple(camera.name for camera in task.robot.cameras)
        self.camera_names = onboard_camera_names if task.camera_observations else ()
        if task.camera_observations and task.third_person_camera:
            self.camera_names = (*self.camera_names, "cam_third_person")
        self.decimation = decimation
        self.render_steps = render_steps
        self.render_on_reset = render_on_reset
        self._robot_guards = ()
        self.render_profile = render_profile
        self.enhanced_determinism = enhanced_determinism
        self.camera_sensor_models = {
            camera.name: (camera.blur, camera.noise_std) for camera in task.robot.cameras
        }
        self.physics_dt = float(sim.get_physics_dt())
        self.control_dt = self.physics_dt * decimation
        if task.scene.liquids:
            self._configure_liquid_simulation()
        self.scene = InteractiveScene(task.build_scene_cfg())
        attach_compound_contacts(self.scene, task.compound_contact_sensors)
        environment_prim_path = self.scene.env_prim_paths[0]
        self._liquid_initial_states_ready = False
        if task.scene.liquids:
            SceneBuilder.spawn_liquids(self.sim.stage, task.scene, sim.cfg.physics_prim_path)
        self._liquid_state = LiquidState(self.sim.stage, self.scene, task.scene)
        self.scene.eva_liquid_state = self._liquid_state
        self.scene.eva_liquid_spacing = {
            item.instance_id: item.particle_spacing for item in task.scene.liquids
        }
        for name, arm in task.robot.arms.items():
            prim_path = arm_prim_path(environment_prim_path, name)
            apply_arm_contact(prim_path, arm)
            filter_arm_table_collision(
                prim_path, arm, environment_prim_path, task.scene.environment_objects
            )
        object_updates = []
        for obj in task.scene.entities:
            asset = OBJECTS.get(obj.asset_id)
            update_fn = asset.update_fn
            if update_fn is not None:
                object_updates.append((obj.instance_id, update_fn, asset.state_factory))
        self._object_updates = tuple(object_updates)
        self._state_objects = tuple(
            (obj, OBJECTS.get(obj.asset_id).load_type, self.scene[obj.instance_id])
            for obj in task.scene.entities
        )
        self.sim.set_camera_view(eye=(-1.2, -1.4, 1.1), target=(0.45, 0.0, 0.15))
        self.sim.reset()
        if self.sim.has_gui or self.sim.has_offscreen_render:
            initialize_replicator_seed(self.simulation_seed)
        self.scene.update(0.0)
        self._reset_object_states()
        self._update_scene(0.0)
        self._bindings = tuple(
            self._resolve_arm(name, arm) for name, arm in task.robot.arms.items()
        )
        self._robot_guards = tuple(
            RobotStateGuard(
                self.sim.stage, arm_prim_path(environment_prim_path, name), self.scene[name]
            )
            for name in task.robot.arms
        )
        if self.camera_names:
            if task.third_person_camera:
                self._set_third_person_camera_pose()
        self._frame_id = 0
        self._sim_time = 0.0
        self._render_warmed = False
        self._command_qpos = np.zeros(task.robot.action_dim, dtype=np.float32)
        self.object_spawn_poses: dict[str, Pose] = {}
        self.reset()

    def _configure_liquid_simulation(self) -> None:
        """Enable PhysX GPU particles while keeping Isaac Lab tensors on CPU."""
        physics_scene = PhysxSchema.PhysxSceneAPI.Get(
            self.sim.stage, self.sim.cfg.physics_prim_path
        )
        physics_scene.CreateEnableGPUDynamicsAttr(True)
        physics_scene.CreateBroadphaseTypeAttr("GPU")
        self.sim.set_setting("/physics/cudaDevice", 0)
        self.sim.set_setting("/physics/suppressReadback", False)

    def _sync_liquid_state(self) -> None:
        if self._liquid_state.prims:
            get_physx_interface().update_transformations(False, True, True)
            self._liquid_state.publish_positions()

    def read_liquid_positions(self) -> dict[str, np.ndarray]:
        """Read current particle positions without serializing replay geometry."""
        return self._liquid_state.publish_positions()

    def _pump_liquid_surface_updates(self) -> None:
        """Run Kit updates without allowing the player to advance physics."""
        import omni.kit.app

        player_active = self.sim.get_setting("/app/player/playSimulations")
        self.sim.set_setting("/app/player/playSimulations", False)
        app = omni.kit.app.get_app()
        try:
            app.update()
            app.update()
        finally:
            self.sim.set_setting("/app/player/playSimulations", player_active)

    def _configured_liquid_settle_steps(self) -> int:
        """Return the configured physical settling budget for liquid scenes."""
        if not self._liquid_state.prims:
            return 0
        settle_steps = max(
            (liquid.initial_settle_steps for liquid in self.task.scene.liquids),
            default=0,
        )
        if any(liquid.isosurface for liquid in self.task.scene.liquids):
            settle_steps = max(settle_steps, 1)
        return settle_steps

    def _settle_initial_liquid_state(self) -> None:
        """Settle configured initial liquid once and cache its particle state."""
        if self._liquid_initial_states_ready:
            return
        surface_pending = any(liquid.isosurface for liquid in self.task.scene.liquids)
        steps = self._configured_liquid_settle_steps()
        for _ in range(steps):
            self._step_physics()
            self.scene.update(self.physics_dt)
            self._check_robot_state()
        states = self._liquid_state.read_arrays()
        if surface_pending and any(state["surface"] is None for state in states.values()):
            self._pump_liquid_surface_updates()
        self._liquid_state.initial_states = self._liquid_state.read_arrays()
        self._liquid_initial_states_ready = True
        self._liquid_state.publish_positions()

    @property
    def device(self) -> str:
        """Simulation device string."""
        return str(self.scene.device)

    @property
    def frame_id(self) -> int:
        """Current episode-local control frame."""
        return self._frame_id

    @property
    def sim_time(self) -> float:
        """Current episode-local simulation time."""
        return self._sim_time

    def _reset_object_states(self) -> None:
        layout_index = self.task.scene.selected_layout_index
        if layout_index is None:
            layout_index = 0
        for name, _, factory in self._object_updates:
            if factory is not None:
                self.scene[name].eva_state = factory(
                    self.scene, name, self.task.scene.entity(name).behavior_params, layout_index
                )

    def _update_scene(self, dt: float) -> None:
        # Synchronize kinematics on the physics path, independently of camera capture.
        self.sim.forward()
        self.scene.update(dt)
        self._check_robot_state()
        for name, update_fn, factory in self._object_updates:
            if factory is not None:
                update_fn(self.scene, name, dt)
        for name, update_fn, factory in self._object_updates:
            if factory is None:
                update_fn(self.scene, name, dt)

    def _check_robot_state(self) -> None:
        for guard in self._robot_guards:
            guard.check()

    def _step_physics(self) -> None:
        """Advance PhysX and publish GPU particle transforms to USD when needed."""
        self.sim.step(render=self.render_steps)
        self._sync_liquid_state()

    def _resolve_arm(self, name: str, arm: Arm) -> _ArmBinding:
        robot = self.scene[name]
        joint_ids, _ = robot.find_joints(list(arm.arm_joints), preserve_order=True)
        finger_ids, _ = robot.find_joints(list(arm.finger_joints), preserve_order=True)
        body_ids, _ = robot.find_bodies([arm.eef_link], preserve_order=True)
        body_id = int(body_ids[0])
        return _ArmBinding(
            name=name,
            arm=arm,
            joint_ids=tuple(int(index) for index in joint_ids),
            finger_ids=(int(finger_ids[0]), int(finger_ids[1])),
            body_id=body_id,
        )

    def _set_third_person_camera_pose(self) -> None:
        camera = self.scene["cam_third_person"]
        config = self.task.third_person_config
        eye = config.position if config is not None else (-1.2, 1.4, 1.1)
        target = config.target if config is not None else (0.45, 0.0, 0.15)
        camera.set_world_poses_from_view(
            torch.tensor([eye], dtype=torch.float32, device=self.scene.device),
            torch.tensor([target], dtype=torch.float32, device=self.scene.device),
        )

    def _reset_robot_to_default(self) -> None:
        robot_base = self.task.scene.robot_base
        base_pos = robot_base.position if robot_base is not None else (0.0, 0.0, 0.0)
        base_rot = robot_base.quaternion_xyzw if robot_base is not None else (0.0, 0.0, 0.0, 1.0)
        for binding in self._bindings:
            robot = self.scene[binding.name]
            mount_pos, mount_rot = self.task.robot.arm_mounts[binding.name]
            root_pos, root_rot = combine_frame_transforms(
                torch.tensor([base_pos], dtype=torch.float32, device=self.scene.device),
                torch.tensor([base_rot], dtype=torch.float32, device=self.scene.device),
                torch.tensor([mount_pos], dtype=torch.float32, device=self.scene.device),
                torch.tensor([mount_rot], dtype=torch.float32, device=self.scene.device),
            )
            root_pose = torch.cat((root_pos + self.scene.env_origins, root_rot), dim=-1)
            root_velocity = robot.data.default_root_vel.torch.clone()
            joint_position = robot.data.default_joint_pos.torch.clone()
            joint_velocity = robot.data.default_joint_vel.torch.clone()
            robot.write_root_pose_to_sim_index(root_pose=root_pose)
            robot.write_root_velocity_to_sim_index(root_velocity=root_velocity)
            robot.write_joint_position_to_sim_index(position=joint_position)
            robot.write_joint_velocity_to_sim_index(velocity=joint_velocity)
            robot.set_joint_position_target_index(target=joint_position)
            robot.set_joint_velocity_target_index(target=joint_velocity)
            robot.set_joint_effort_target_index(target=torch.zeros_like(joint_position))

    def reset(self, settle_steps: int = 5) -> Observation:
        """Restore the constructed layout variant.

        Args:
            settle_steps: Physics frames used to settle contacts before frame zero.

        Returns:
            Initial observation at frame zero, with empty images if render_on_reset is false.
        """
        configure_simulation_seed(self.simulation_seed)
        self.scene.reset()
        self._reset_robot_to_default()
        self.object_spawn_poses = self.task.reset_object(self.scene)
        self.scene.write_data_to_sim()
        if self.task.scene.recorded_initial_state:
            settle_steps = 0
        physics_settle_steps = max(settle_steps, 4) if self._liquid_state.prims else settle_steps
        if self._liquid_initial_states_ready:
            physics_settle_steps = max(
                physics_settle_steps, self._configured_liquid_settle_steps()
            )
        for _ in range(physics_settle_steps):
            self._step_physics()
            self.scene.update(self.physics_dt)
            self._check_robot_state()
        self._liquid_state.write(self._liquid_state.initial_states)
        self._settle_initial_liquid_state()
        if self.task.scene.recorded_initial_state and self._liquid_state.prims:
            # Liquid initialization must not drift recorded frame-zero object poses.
            self.object_spawn_poses = self.task.reset_object(self.scene)
            self.scene.write_data_to_sim()
        self.scene.update(0.0)
        self._reset_object_states()
        self._update_scene(0.0)
        self._initial_scene_state = self._read_scene_state()
        self.task.reset_progress(self.scene)
        self._frame_id = 0
        self._sim_time = 0.0
        images = {}
        if self.camera_names:
            if self.task.third_person_camera:
                self._set_third_person_camera_pose()
            if self.render_on_reset:
                images = self.refresh_render()
        self._command_qpos = self.read_qpos()
        self.apply_qpos(self._command_qpos)
        return self.observe(images)

    def reset_task(self, task: BaseTask) -> Observation:
        """Bind resettable task inputs after the environment checks physical compatibility."""
        self.task = task
        self._state_objects = tuple(
            (obj, OBJECTS.get(obj.asset_id).load_type, self.scene[obj.instance_id])
            for obj in task.scene.entities
        )
        return self.reset()

    @property
    def initial_scene_state(self) -> dict[str, object]:
        """Return concrete scene inputs captured during the latest reset.

        Returns:
            Object assets and initial poses plus resolved robot and camera poses.
        """
        return self._initial_scene_state

    def _read_scene_state(self) -> dict[str, object]:
        objects = []
        for obj in self.task.scene.objects:
            asset = OBJECTS.get(obj.asset_id)
            entity = self.scene[obj.instance_id]
            state = entity.data
            if asset.load_type == "deformable":
                # A deformed body has no root pose; report where the nodes were spawned.
                spawn_pose = self.object_spawn_poses[obj.instance_id]
                position = list(spawn_pose.position)
                quaternion_xyzw = list(spawn_pose.quaternion_xyzw)
            else:
                position = state.root_pos_w.torch[0].detach().cpu().tolist()
                quaternion_xyzw = state.root_quat_w.torch[0].detach().cpu().tolist()
            resolved_asset_path = Path(obj.asset_path or asset.usd_path)
            try:
                stored_asset_path = str(resolved_asset_path.relative_to(ASSET_DIR))
                asset_path_root = "eva_content"
            except ValueError:
                stored_asset_path = str(resolved_asset_path)
                asset_path_root = "filesystem"
            entry = {
                "instance_id": obj.instance_id,
                "asset_id": obj.asset_id,
                "asset_path": stored_asset_path,
                "asset_path_root": asset_path_root,
                "position": [float(value) for value in position],
                "quaternion_xyzw": [float(value) for value in quaternion_xyzw],
                "fixed": obj.fixed,
                "scale": list(obj.scale) if obj.scale is not None else None,
                "collision": obj.collision,
                "visible": obj.visible,
            }
            material = {}
            if obj.material_color is not None:
                material["color"] = list(obj.material_color)
            for key, value in (
                ("roughness", obj.material_roughness),
                ("static_friction", obj.static_friction),
                ("dynamic_friction", obj.dynamic_friction),
            ):
                if value is not None:
                    material[key] = value
            entry["material"] = material
            if obj.behavior_params:
                entry["behavior_params"] = deepcopy(obj.behavior_params)
            if asset.load_type == "deformable":
                entry["load_type"] = "deformable"
                entry["quaternion_frame"] = "resolved_spawn"
                entry["centroid_position_w"] = state.root_pos_w.torch[0].detach().cpu().tolist()
                entry["nodal_positions_w"] = state.nodal_pos_w.torch[0].detach().cpu().tolist()
            if asset.load_type == "articulation":
                positions = dict(zip(
                    entity.joint_names,
                    entity.data.joint_pos.torch[0].detach().cpu().tolist(),
                    strict=True,
                ))
                bounds = dict(zip(
                    entity.joint_names,
                    entity.data.joint_pos_limits.torch[0].detach().cpu().tolist(),
                    strict=True,
                ))
                entry["joint_positions"] = (
                    positions if self.task.scene.recorded_initial_state
                    else snap_joint_positions(positions, bounds)
                )
                entry["joint_positions"].update(obj.locked_joint_positions)
                if obj.joint_limits:
                    entry["joint_limits"] = {
                        name: list(bounds) for name, bounds in obj.joint_limits
                    }
            objects.append(entry)

        for group in self.task.scene.object_groups:
            asset = OBJECTS.get(group.asset_id)
            state = self.scene[group.instance_id].data
            positions = state.body_link_pos_w.torch[0].detach().cpu().tolist()
            quaternions = state.body_link_quat_w.torch[0].detach().cpu().tolist()
            resolved_asset_path = Path(group.asset_path or asset.usd_path)
            try:
                stored_asset_path = str(resolved_asset_path.relative_to(ASSET_DIR))
                asset_path_root = "eva_content"
            except ValueError:
                stored_asset_path = str(resolved_asset_path)
                asset_path_root = "filesystem"
            for member_id, position, quaternion_xyzw in zip(
                group.member_ids, positions, quaternions, strict=True
            ):
                objects.append(
                    {
                        "instance_id": member_id,
                        "asset_id": group.asset_id,
                        "asset_path": stored_asset_path,
                        "asset_path_root": asset_path_root,
                        "position": [float(value) for value in position],
                        "quaternion_xyzw": [float(value) for value in quaternion_xyzw],
                        "fixed": False,
                    }
                )

        return {
            "scene_id": self.task.scene.scene_id,
            "objects": objects,
            "object_groups": [
                {
                    "instance_id": group.instance_id,
                    "asset_id": group.asset_id,
                    "reference": group.reference,
                    "center": list(group.center),
                    "size": list(group.size),
                    "member_ids": list(group.member_ids),
                }
                for group in self.task.scene.object_groups
            ],
            "liquids": [asdict(liquid) for liquid in self.task.scene.liquids],
        }

    def apply_qpos(self, qpos: np.ndarray) -> None:
        """Set absolute arm targets and normalized parallel-gripper targets.

        Args:
            qpos: Shape [action_dim], ordered per arm as arm joints + gripper.
        """
        command = np.asarray(qpos, dtype=np.float32).reshape(-1).copy()
        if command.shape != (self.task.robot.action_dim,):
            raise ValueError(
                f"Expected QPos shape {(self.task.robot.action_dim,)}, got {command.shape}"
            )
        offset = 0
        for binding in self._bindings:
            robot = self.scene[binding.name]
            arm_width = len(binding.joint_ids)
            arm_target = torch.as_tensor(
                command[offset : offset + arm_width], device=self.scene.device
            ).unsqueeze(0)
            gripper = float(np.clip(command[offset + arm_width], 0.0, 1.0))
            finger = binding.arm.gripper_closed + gripper * (
                binding.arm.gripper_open - binding.arm.gripper_closed
            )
            finger_target = torch.full((1, 2), finger, device=self.scene.device)
            robot.set_joint_position_target_index(
                target=arm_target,
                joint_ids=list(binding.joint_ids),
            )
            robot.set_joint_position_target_index(
                target=finger_target,
                joint_ids=list(binding.finger_ids),
            )
            offset += arm_width + 1
        self._command_qpos = command.copy()

    def step(
        self,
        qpos: np.ndarray,
        render_observation: bool = True,
        evaluate_task: bool = True,
    ) -> Observation:
        """Execute one policy action for ``decimation`` physics frames.

        Args:
            qpos: Absolute policy QPos, shape [action_dim].
            render_observation: Whether to refresh and return camera images.
            evaluate_task: Whether to report task progress and success. Step cues also
                consume progress when rendering outside a scored episode.

        Returns:
            Observation after the action has been applied.
        """
        self.apply_qpos(qpos)
        for _ in range(self.decimation):
            self.scene.write_data_to_sim()
            self._step_physics()
            self._update_scene(self.physics_dt)
        self._frame_id += 1
        self._sim_time += self.control_dt
        if evaluate_task or self.task.scene.has_step_visual_cue:
            self.task.update_progress(self.scene)
        images = self.refresh_render() if render_observation else {}
        return self.observe(images, evaluate_task=evaluate_task)

    def read_qpos(self) -> np.ndarray:
        """Read the policy-facing absolute QPos vector."""
        parts: list[np.ndarray] = []
        for binding in self._bindings:
            robot = self.scene[binding.name]
            joint_pos = robot.data.joint_pos.torch[0].detach().cpu().numpy()
            arm = joint_pos[list(binding.joint_ids)]
            finger = float(joint_pos[binding.finger_ids[0]])
            span = binding.arm.gripper_open - binding.arm.gripper_closed
            gripper = (finger - binding.arm.gripper_closed) / span
            parts.append(np.concatenate([arm, np.asarray([np.clip(gripper, 0.0, 1.0)])]))
        return np.concatenate(parts).astype(np.float32)

    def read_sim_state(self) -> dict:
        """Capture the lightweight object state sent with each live observation."""
        objects = {}
        for obj, load_type, entity in self._state_objects:
            state = entity.data
            entry = {"position": state.root_pos_w.torch[0].detach().cpu().tolist()}
            if load_type == "deformable":
                entry["position_kind"] = "centroid"
            else:
                entry["quaternion_xyzw"] = state.root_quat_w.torch[0].detach().cpu().tolist()
            if load_type == "articulation":
                entry["joint_positions"] = dict(
                    zip(
                        entity.joint_names,
                        state.joint_pos.torch[0].detach().cpu().tolist(),
                        strict=True,
                    )
                )
                entry["joint_positions"].update(obj.locked_joint_positions)
            if (
                OBJECTS.get(obj.asset_id).state_factory is create_wipe_surface_state
                and entity.eva_state is not None
            ):
                entry["wipe"] = {"covered": entity.eva_state.covered.cpu().tolist()}
            objects[obj.instance_id] = entry
        for group in self.task.scene.object_groups:
            state = self.scene[group.instance_id].data
            positions = state.body_link_pos_w.torch[0].detach().cpu().tolist()
            quaternions = state.body_link_quat_w.torch[0].detach().cpu().tolist()
            for name, position, quaternion in zip(
                group.member_ids, positions, quaternions, strict=True
            ):
                objects[name] = {"position": position, "quaternion_xyzw": quaternion}
        return {
            "schema_version": 1,
            "frame_id": self.frame_id,
            "sim_time": self.sim_time,
            "objects": objects,
            "applied_action": self.task.robot.runtime_to_external_qpos(
                self._command_qpos
            ).tolist(),
        }

    def read_evaluation_state(self) -> dict[str, object]:
        """Capture complete lightweight state needed for evaluation trajectories.

        Returns:
            JSON-safe world-frame arm poses, external QPos/action, object state,
            and the configured EEF link names. Poses use XYZ plus XYZW.
        """
        sim_state = self.read_sim_state()
        arms = {}
        for binding in self._bindings:
            entity = self.scene[binding.name]
            data = entity.data
            root_position = data.root_pos_w.torch[0].detach().cpu().tolist()
            root_quaternion = data.root_quat_w.torch[0].detach().cpu().tolist()
            eef_position = data.body_link_pos_w.torch[0, binding.body_id].detach().cpu().tolist()
            eef_quaternion = data.body_link_quat_w.torch[0, binding.body_id].detach().cpu().tolist()
            eef_linear_velocity = (
                data.body_link_lin_vel_w.torch[0, binding.body_id].detach().cpu().tolist()
            )
            eef_angular_velocity = (
                data.body_link_ang_vel_w.torch[0, binding.body_id].detach().cpu().tolist()
            )
            arms[binding.name] = {
                "eef_link": binding.arm.eef_link,
                "root_pose_w": [*root_position, *root_quaternion],
                "eef_pose_w": [*eef_position, *eef_quaternion],
                "eef_linear_velocity_w": eef_linear_velocity,
                "eef_angular_velocity_w": eef_angular_velocity,
            }
        return {
            "schema_version": 1,
            "frame_id": sim_state["frame_id"],
            "sim_time": sim_state["sim_time"],
            "qpos": self.task.robot.runtime_to_external_qpos(self.read_qpos()).tolist(),
            "applied_action": sim_state["applied_action"],
            "eef_reference_frame": "world",
            "eef_pose_convention": "xyz_quaternion_xyzw",
            "arms": arms,
            "objects": sim_state["objects"],
        }

    def render(self) -> dict[str, np.ndarray]:
        """Return configured RGB camera frames as contiguous uint8 HWC arrays."""
        images: dict[str, np.ndarray] = {}
        for name in self.camera_names:
            value = self.scene[name].data.output["rgb"]
            tensor = value.torch if hasattr(value, "torch") else value
            image = tensor[0, ..., :3].detach().contiguous().cpu().numpy()
            images[name] = np.ascontiguousarray(image, dtype=np.uint8)
        if images and self.task.scene.has_step_visual_cue:
            draw_step_cue(self.task, self.scene, images)
        return images

    def refresh_render(self) -> dict[str, np.ndarray]:
        """Render policy images without advancing physics.

        Returns:
            Camera-name to contiguous uint8 HWC image mapping, or empty without cameras.
        """
        if not self.camera_names:
            return {}
        if self.render_profile and self.render_profile.get("repeatable_capture", False):
            self.sim.render_context.update_transforms(self.sim.get_physics_step_count())
            for name in self.camera_names:
                self.scene[name]._update_poses()
            if not self._render_warmed:
                # Prime the camera pipeline once; Kit waitIdle makes the next pass current.
                self._refresh_render_once()
                self._render_warmed = True
            omni.usd.get_context().reset_renderer_accumulation()

        return render.render_policy_images(
            self._refresh_render_once,
            self.render_profile,
            self._frame_id,
            self.camera_sensor_models,
            simulation_seed=self.simulation_seed,
        )

    def _refresh_render_once(self) -> dict[str, np.ndarray]:
        if not self.camera_names:
            return {}
        started = time.perf_counter()
        physics_step = self.sim.get_physics_step_count()
        self.sim.render()
        rendered = time.perf_counter()
        for name in self.camera_names:
            self.scene[name].update(0.0, force_recompute=True)
        if self.sim.get_physics_step_count() != physics_step:
            raise RuntimeError("Camera rendering advanced the physics simulation")
        updated = time.perf_counter()
        if updated - started >= 5.0:
            logger.warning(
                "slow camera refresh total=%.3fs sim_render=%.3fs camera_update=%.3fs cameras=%d",
                updated - started,
                rendered - started,
                updated - rendered,
                len(self.camera_names),
            )
        return self.render()

    def observe(
        self,
        images: dict[str, np.ndarray] | None = None,
        evaluate_task: bool = True,
    ) -> Observation:
        """Build the current policy-facing observation with optional pre-rendered images.

        Args:
            images: Camera-name to uint8 HWC image mapping, or None to read camera sensors.
            evaluate_task: Whether to report task progress and success.

        Returns:
            Current images, QPos, success state, frame index, and simulation time.
        """
        return Observation(
            images=self.render() if images is None else images,
            qpos=self.read_qpos(),
            task_result=self.task.task_result() if evaluate_task else None,
            frame_id=self._frame_id,
            sim_time=self._sim_time,
        )

    def metadata(
        self,
        *,
        split: str,
        task_item_index: int,
        layout_index: int,
    ) -> dict[str, object]:
        """Return canonical metadata for the world established by the latest reset.

        Args:
            split: Config split containing the selected task item.
            task_item_index: Ordered task item index within the config.
            layout_index: Ordered layout variant index within the task item.

        Returns:
            JSON-safe task item, physical scene, environment, and layout metadata envelope.
        """
        robot = self.task.robot
        position, quaternion_xyzw = self.scene["robot_rig"].get_world_poses()
        robot_base = [
            *[float(value) for value in position.torch[0].detach().cpu().tolist()],
            *[float(value) for value in quaternion_xyzw.torch[0].detach().cpu().tolist()],
        ]
        arms = {}
        for name, arm in robot.arms.items():
            resolved_asset_path = Path(
                self.task.scene.environment.get("robot_usd_path", arm.usd_path)
            ).expanduser().resolve()
            try:
                asset_path = str(resolved_asset_path.relative_to(ASSET_DIR))
                asset_path_root = "eva_content"
            except ValueError:
                asset_path = str(resolved_asset_path)
                asset_path_root = "filesystem"
            mount_pos, mount_rot = robot.arm_mounts[name]
            arms[name] = {
                "asset_path": asset_path,
                "asset_path_root": asset_path_root,
                "mount_pose": [*mount_pos, *mount_rot],
                "arm_joints": list(arm.arm_joints),
                "finger_joints": list(arm.finger_joints),
                "eef_link": arm.eef_link,
                "default_qpos": list(arm.default_qpos),
            }
        camera_resolution = (
            None
            if self.task.camera_width is None
            else (self.task.camera_width, self.task.camera_height)
        )
        cameras = robot.resolved_camera_configs(camera_resolution)
        third_person = None
        if "cam_third_person" in self.camera_names:
            config = self.task.third_person_config
            resolution = (
                robot.cameras[0].resolution
                if self.task.camera_width is None
                else (self.task.camera_width, self.task.camera_height)
            )
            third_person = {
                "position": list(config.position if config is not None else (-1.2, 1.4, 1.1)),
                "target": list(config.target if config is not None else (0.45, 0.0, 0.15)),
                "focal_length": config.focal_length if config is not None else 24.0,
                "horizontal_aperture": (config.horizontal_aperture if config is not None else 32.0),
                "clipping_range": [0.01, 20.0],
                "resolution": list(resolution),
            }
        physics_scene = PhysxSchema.PhysxSceneAPI.Get(
            self.sim.stage, self.sim.cfg.physics_prim_path
        )
        physics_device = (
            f"cuda:{self.sim.get_setting('/physics/cudaDevice')}"
            if physics_scene.GetEnableGPUDynamicsAttr().Get()
            else "cpu"
        )
        return {
            "schema_version": SIM_METADATA_SCHEMA_VERSION,
            "config_name": self.config_name,
            "split": split,
            "coordinate_frame": "x_forward_y_left_z_up",
            "quaternion_order": "xyzw",
            "task_item": {
                "task_item_id": self.task.scene.task_id,
                "task_item_index": task_item_index,
                "prompt": self.task.prompt or "",
                "success": deepcopy(self.task.scene.success),
            },
            "scene": deepcopy(self.initial_scene_state),
            "environment": deepcopy(self.task.scene.environment),
            "robot": {
                "id": robot.name,
                **(
                    {
                        "components": {
                            "arm": robot.name,
                            "base": self.task.scene.robot_config.base,
                        }
                    }
                    if self.task.scene.robot_config is not None
                    else {}
                ),
                "action_dim": robot.action_dim,
                "base_pose": robot_base,
                "arms": arms,
                "cameras": cameras,
            },
            "layout": {
                "layout_index": layout_index,
                "uid": (
                    self.task.scene.layouts[layout_index].uid
                    if self.task.scene.layouts
                    else None
                ),
            },
            "simulation": {
                "physics_device": physics_device,
                "physics_dt": self.physics_dt,
                "control_dt": self.control_dt,
                "physics_hz": 1.0 / self.physics_dt,
                "control_hz": 1.0 / self.control_dt,
                "decimation": self.decimation,
                "enhanced_determinism": self.enhanced_determinism,
                "external_forces_every_iteration": (
                    self.sim.cfg.physics.enable_external_forces_every_iteration
                ),
                "seed": self.simulation_seed,
            },
            "rendering": {
                "enabled": bool(self.camera_names),
                "render_steps": self.render_steps,
                "profile": deepcopy(self.render_profile),
                "camera_names": list(self.camera_names),
                "third_person_camera": third_person,
            },
        }


__all__ = [
    "EVASimRuntime",
    "JOINT_DISTANCE_TOLERANCE_M",
    "LiquidState",
    "Observation",
    "RobotStateGuard",
    "SimulationStateError",
]
