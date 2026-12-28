"""Shared cuRobo inverse kinematics and motion planning from the Newton model.

Each controlled chain exports one URDF and collision sphere model; the planner owns the IK solver for
single goals, batches and trajectories sampled at the task control rate. Privileged sessions keep a
CuRobo world built from Newton collision geometry; results are shared with the Python and evaluation APIs.
"""

import tempfile
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import chain, groupby, islice, product
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from weakref import WeakKeyDictionary

import newton
import numpy as np
import torch
import trimesh
import warp as wp
from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Cuboid, Mesh, Scene
from curobo.sphere_fit import SphereFitType, fit_spheres_to_mesh
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose, ToolPoseCriteria
from newton._src.solvers.implicit_mpm.implicit_mpm_model import _get_shape_mesh as shape_mesh
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from sim.physics.contacts import RigidContacts
from sim.robots.manifest import read_robot_manifest
from sim.utils import ASSETS, get
from sim.utils.artifact_cache import array_digest, cached_artifact
from sim.utils.geometry import (
    IDENTITY,
    RobotEnvelope,
    column_matrices,
    inverse_transform_points,
    quat_angle,
    transform,
    transform_points,
    unit,
)

URDF_TYPES = ("prismatic", "revolute", None, "fixed")  # indexed by newton.JointType
POSITION_TOLERANCE, ORIENTATION_TOLERANCE = 0.001, 0.01  # m, cuRobo quaternion distance
IK_BATCH_SIZE = 16
REACH_BAND_M = 0.25
OPERATING_SAMPLE_POWER = 13
FIXED = int(newton.JointType.FIXED)
OBSTACLE_CACHE = {"obb": 64}
ATTACHMENT_SPHERES = 64
_SCENES = WeakKeyDictionary()

FailureKind = Literal[
    "unreachable", "self_collision", "gripper_collision", "plan_failed", "invalid_goal", "path_constraint"
]


@dataclass(frozen=True)
class PoseIK:
    arm: str
    tool_pose: np.ndarray
    position_error_m: float
    orientation_error: float
    self_collision_free: bool
    scene_penetration_m: float | None
    joints: np.ndarray | None
    jaw_opening: float | None = None


@dataclass(frozen=True)
class _JointTree:
    """Host arrays and selected joints shared by URDF export and collision filtering."""

    parent: np.ndarray
    child: np.ndarray
    kinds: np.ndarray
    q_start: np.ndarray
    tree: np.ndarray
    movable: np.ndarray
    controlled: np.ndarray
    joint_of: np.ndarray
    mounts: tuple[int, ...]


@dataclass(frozen=True)
class _ContactGaps:
    bodies: np.ndarray
    shapes: np.ndarray
    gap_m: np.ndarray

    def blocked(self, moving, allowed, tolerance_m):
        """Return the first excessive penetration, allowing free contacts recorded with None."""
        relevant = np.isin(self.bodies, tuple(moving)).any(axis=1)
        for i in np.flatnonzero(relevant):
            pair, gap = self.bodies[i], self.gap_m[i]
            limit = allowed.get(frozenset(pair), tolerance_m)
            if limit is not None and gap < -limit:
                return tuple(map(int, self.shapes[i])), float(-gap)
        return None


class JointPoseQuery:
    """Evaluate Newton FK for hypothetical joint coordinates without mutating the simulation."""

    def __init__(self, env):
        self.env = env
        self.model = env.physics.model
        self.state = self.model.state()
        self.q = wp.empty_like(self.state.joint_q)
        self.qd = wp.zeros_like(self.state.joint_qd)
        self.starts = self.model.joint_q_start.numpy()[:-1]
        self.ancestors = self.model.joint_ancestor.numpy()

    def poses(self, changes=()):
        q = self.env.joint_q.copy()
        mask = np.zeros(self.model.joint_count, dtype=bool)
        for indices, values in changes:
            q[indices] = values
            mask |= np.isin(self.starts, indices)
        for child, parent in enumerate(self.ancestors):
            if parent >= 0:
                mask[child] |= mask[parent]
        self.state.body_q.assign(self.env.body_q)
        self.q.assign(q)
        newton.eval_fk(
            self.model, self.q, self.qd, self.state, joint_mask=wp.array(mask, device=self.model.device)
        )
        return self.state.body_q.numpy()


class RigidCollisionQuery(JointPoseQuery):
    """Measure hypothetical contacts, optionally omitting pairs of fixed bodies."""

    def __init__(self, env, *, fixed_bodies=None):
        super().__init__(env)
        self.body = self.model.shape_body.numpy()
        self.frames = env.physics.shape_frames
        model = copy(self.model)
        model.particle_count = 0
        if fixed_bodies:
            flags = model.body_flags.numpy().copy()
            flags[list(fixed_bodies)] = int(newton.BodyFlags.KINEMATIC)
            model.body_flags = wp.array(flags, device=model.device)
        self.pipeline = newton.CollisionPipeline(
            model,
            include_static_kinematic_pairs=fixed_bodies is None,
            soft_contact_max=0,
            publish_capacity=False,
        )
        self.buffer = self.pipeline.contacts()

    def contacts(self, poses):
        self.state.body_q.assign(poses)
        self.pipeline.collide(self.state, self.buffer)
        contacts = RigidContacts(self.buffer)
        if contacts.count > self.buffer.rigid_contact_max:
            raise RuntimeError("Scratch collision query exceeded its contact capacity")
        selected = contacts.distinct
        pair = contacts.pair[selected]
        gap = contacts.distances(poses, self.body[pair], selected, margins=True)
        return _ContactGaps(self.frames[pair], pair, gap)


def scale_trajectory(positions, speed_scale):
    """Resample a joint trajectory in time by speed_scale in (0, 1]."""
    if speed_scale >= 1.0 or len(positions) <= 1:
        return positions
    count = max(len(positions), int(np.ceil((len(positions) - 1) / speed_scale)) + 1)
    grid = np.arange(len(positions), dtype=float)
    sample = np.linspace(0.0, len(positions) - 1, count)
    return np.column_stack([np.interp(sample, grid, col) for col in positions.T])


def finite_vector(value, size):
    try:
        value = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        return None
    limit = np.finfo(np.float32).max
    if value.shape == (size,) and value.dtype.kind in "iuf" and (np.abs(value.astype(float)) <= limit).all():
        return value
    return None


def world_goal(pose, arm):
    pose = finite_vector(pose, 7)
    if pose is None:
        return MotionFailure("invalid_goal", arm, "Expected a finite world XYZ + XYZW pose.")
    if abs(np.linalg.norm(pose[3:].astype(float)) - 1.0) > 1.1e-4:
        return MotionFailure("invalid_goal", arm, "Expected a unit XYZW quaternion.")
    return pose


def origin(pose):
    """URDF ``<origin>`` of a warp transform (rpy = extrinsic xyz)."""
    rpy = Rotation.from_quat(np.asarray(pose.q, dtype=float)).as_euler("xyz")
    return f'<origin xyz="{" ".join(map(str, pose.p))}" rpy="{" ".join(map(str, rpy))}"/>'


def gripper_basis(env, arm):
    """Measure the jaw midpoint, forward axis and closing axis in the tool frame."""
    tool = env.eef_pose(arm)
    fingers = [env.link_body(arm, name) for name in env.fingers(arm)]
    centers = []
    for body, vertices, _ in body_meshes(env, include_bodies=fingers):
        xyz = inverse_transform_points(tool, transform_points(env.rigid_pose(body), vertices))
        centers.append((xyz.min(axis=0) + xyz.max(axis=0)) / 2)
    left, right = centers
    center = (left + right) / 2
    close = unit(right - left)
    forward = unit(center - (center @ close) * close)
    return center, np.column_stack((forward, close, np.cross(forward, close)))


def pose_ik(env, arm, pose, *, seed=None, collision=None, collision_frame=None):
    """Solve a single endpoint and test every converged seed against the sim scene."""
    chain = env.ik_chain(arm)
    current = chain.sync()
    start = current.position if seed is None else chain.state(seed).position
    seeds = torch.cat((start, chain.sampled_seeds))[None]
    solver = chain.planner.ik_solver.seed_ik_solver
    result = solver.solve_seed_configs(chain.local((pose,)), solver.config.num_seeds, seed_config=seeds)
    joints = result.solution[0]
    distance = result.position_error[0].cpu().numpy()
    angle = result.rotation_error[0].cpu().numpy()
    bounded = ((joints.cpu().numpy() >= chain.lower) & (joints.cpu().numpy() <= chain.upper)).all(axis=-1)
    self_free = chain.collision_checker.validate(joints[:, None]).reshape(-1).cpu().numpy()
    candidate = (distance <= POSITION_TOLERANCE) & (angle <= ORIENTATION_TOLERANCE) & bounded & self_free
    options = SceneCollisionOptions() if collision is None else collision
    penetration = np.full(len(candidate), np.nan)
    if candidate.any():
        planner, _ = chain._prepare_plan(None, options, collision_frame=collision_frame)
        selected = joints[candidate]
        state = planner.compute_kinematics(chain.state(selected.cpu().numpy()))
        spheres = state.robot_spheres
        if collision_frame is not None:
            from_chain = wp.transform_multiply(wp.transform_inverse(collision_frame), chain.root_pose())
            rotation = spheres.new_tensor(Rotation.from_quat(tuple(from_chain.q)).as_matrix())
            centers = spheres[..., :3] @ rotation.T + spheres.new_tensor(tuple(from_chain.p))
            spheres = torch.cat((centers, spheres[..., 3:]), dim=-1)
            state = replace(state, robot_spheres=spheres)
        buffer = CollisionBuffer.from_shape(spheres.shape, chain.device)
        hits = planner.scene_collision_checker.get_sphere_collision(
            state, buffer, spheres.new_ones(1), spheres.new_zeros(1)
        )
        penetration[candidate] = _endpoint_penetration(chain, planner, selected, hits, options)
    valid = candidate & (penetration <= 0)
    error = distance / POSITION_TOLERANCE + angle / ORIENTATION_TOLERANCE
    if not valid.any():
        recheck = np.flatnonzero(candidate & (penetration > 0))
        for index in recheck[np.argsort(error[recheck])]:
            penetration[index] = chain.exact_scene_penetration(joints[index].cpu().numpy(), options)
            if penetration[index] <= 0:
                valid[index] = True
                break
    eligible = valid if valid.any() else candidate if candidate.any() else np.ones_like(candidate)
    best = int(np.argmin(np.where(eligible, error, np.inf)))
    return PoseIK(
        arm,
        pose,
        float(distance[best]),
        float(angle[best]),
        bool(self_free[best]),
        float(penetration[best]) if candidate[best] else None,
        joints[best].cpu().numpy() if valid[best] else None,
    )


@contextmanager
def positioned_base(env, base):
    """Expose a station to kinematics without moving physics or the scene."""
    current = env.robot_base_pose()
    bodies = list(env.physics.robot_bodies)
    original = env.body_q[bodies].copy()
    relative = Rotation.from_quat(base[3:]) * Rotation.from_quat(current[3:]).inv()
    env.body_q[bodies, :3] = base[:3] + relative.apply(original[:, :3] - current[:3])
    env.body_q[bodies, 3:] = (relative * Rotation.from_quat(original[:, 3:])).as_quat()
    try:
        yield
    finally:
        env.body_q[bodies] = original


def docking_bodies(env):
    """Return the chassis and non-arm robot bodies used for docking."""
    robot = env.task.robot
    model = env.physics.model
    arm_bodies, arm_coords = set(), []
    for arm in robot.arms:
        binding = env.binding(arm.name)
        arm_coords.extend(binding.coordinates)
        if robot.assembly_usd or arm.source:
            # Mounted arms have their own body scope, including their fixed mount link.
            arm_bodies.update(binding.bodies)
    starts = model.joint_q_start.numpy()
    # Fixed joints can share a coordinate start with the next movable joint.
    arm_joints = (np.diff(starts) > 0) & np.isin(starts[:-1], arm_coords)
    for parent, child, arm_joint in zip(
        model.joint_parent.numpy(), model.joint_child.numpy(), arm_joints, strict=True
    ):
        if arm_joint or parent in arm_bodies:
            arm_bodies.add(child)
    return tuple(body for body in env.physics.robot_bodies if body not in arm_bodies)


def chassis_bounds(env):
    """Measure chassis collision bounds in the robot base frame, in metres."""
    physics = env.physics
    model = physics.model
    parents = model.joint_parent.numpy()
    children = model.joint_child.numpy()
    fixed = model.joint_type.numpy() == newton.JointType.FIXED
    robot_bodies = set(physics.robot_bodies)
    root = physics.chassis_body if physics.chassis_body is not None else physics.base_body
    if root is None:
        bodies = {
            int(child)
            for parent, child in zip(parents, children, strict=True)
            if child in robot_bodies and parent not in robot_bodies
        }
    else:
        bodies = {root}

    links = dict(zip(children, parents, strict=True))
    wheels = {int(children[joint]) for joint in chain.from_iterable(physics.wheel_joints)}
    for body in wheels:
        while body in robot_bodies and body not in bodies:
            bodies.add(body)
            body = links[body]

    if physics.chassis_body is not None:
        bodies.update(physics.bindings["chassis"].bodies)
    else:
        for parent, child in zip(parents[fixed], children[fixed], strict=True):
            if parent in bodies:
                bodies.add(int(child))

    flags = model.shape_flags.numpy()
    owners = model.shape_body.numpy()
    shapes = np.flatnonzero(
        np.isin(owners, list(bodies)) & (flags & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0)
    )
    lower = model.shape_collision_aabb_lower.numpy()[shapes]
    upper = model.shape_collision_aabb_upper.numpy()[shapes]
    corners = np.where(
        np.asarray(list(product((False, True), repeat=3)))[None], upper[:, None], lower[:, None]
    )
    world = column_matrices(env.body_q)[owners[shapes]] @ column_matrices(
        model.shape_transform.numpy()[shapes]
    )
    points = corners @ world[:, :3, :3].transpose(0, 2, 1) + world[:, None, :3, 3]
    local = inverse_transform_points(env.robot_base_pose(), points.reshape(-1, 3))
    return np.stack((local.min(0), local.max(0)))


def robot_envelope(env, floor_z, chassis):
    """Use the preset's chassis clearances and measure reach from the chassis centre."""
    robot = env.task.robot
    measured = read_robot_manifest(robot.package or ASSETS / "robots" / robot.id)["measured"]
    center = transform_points(env.robot_base_pose(), [*chassis[:, :2].mean(axis=0), 0.0])[:2]
    bands = {}
    for _, points in arm_position_samples(env):
        height = points[:, 2] - floor_z
        radius = np.linalg.norm(points[:, :2] - center, axis=1)
        ids = np.floor(height / REACH_BAND_M).astype(int)
        for number in np.unique(ids[ids >= 0]):
            bands[number] = max(bands.get(number, 0.0), float(radius[ids == number].max()))

    xy = chassis[:, :2]
    return RobotEnvelope(
        tuple(xy.ravel()),
        measured["base"]["footprint_radius_m"],
        measured["base"]["height_m"],
        tuple(
            (number * REACH_BAND_M, (number + 1) * REACH_BAND_M, radius)
            for number, radius in sorted(bands.items())
        ),
    )


@dataclass(frozen=True)
class ArmPositionSamples:
    name: str
    points: np.ndarray
    joints: np.ndarray
    configurations: np.ndarray


def arm_position_samples(env, *, include_fingers=False):
    """Yield world XYZ samples with the base fixed and the arm's joint chain sampled."""
    for sample in arm_position_configurations(env, include_fingers=include_fingers):
        yield sample.name, sample.points


def arm_position_configurations(env, *, include_fingers=False):
    """Keep the Newton joint indices and sampled coordinates alongside the FK positions."""
    model = env.physics.model
    kinds, parents, children = (
        model.joint_type.numpy(),
        model.joint_parent.numpy(),
        model.joint_child.numpy(),
    )
    joints = {int(children[j]): j for j in np.flatnonzero(model.joint_articulation.numpy() >= 0)}
    parent_frames = column_matrices(model.joint_X_p.numpy())
    child_frames = np.linalg.inv(column_matrices(model.joint_X_c.numpy()))
    q_starts, dofs = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    axes = model.joint_axis.numpy()
    reset = column_matrices(env.body_q)
    shape_body = model.shape_body.numpy()
    shape_flags = model.shape_flags.numpy()
    shape_tf = column_matrices(model.shape_transform.numpy())
    bounds = np.stack((model.shape_collision_aabb_lower.numpy(), model.shape_collision_aabb_upper.numpy()))
    corners = np.array(list(product((0, 1), repeat=3)), dtype=bool)
    base_body = env.physics.chassis_body
    if base_body is None:
        base_body = env.physics.base_body

    for arm in (p for p in env.task.robot.parts if p.kind == "arm"):
        tool = env.link_body(arm.name, arm.eef)
        points = {tool: [np.zeros((1, 3))]}
        finger_names = env.fingers(arm.name) if include_fingers else ()
        finger_bodies = (
            b for b in env.physics.robot_bodies if env.labels[b].rsplit("/", 1)[-1] in finger_names
        )
        descendants = {tool}
        for child, parent in zip(children, parents, strict=True):
            if parent in descendants:
                descendants.add(child)
        for body in set(finger_bodies) & descendants:
            for shape in np.flatnonzero(
                (shape_body == body) & (shape_flags & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0)
            ):
                local = np.where(corners, *bounds[::-1, shape])
                tf = shape_tf[shape]
                points.setdefault(body, []).append(local @ tf[:3, :3].T + tf[:3, 3])

        ancestors = set()
        for body in points:
            while body != base_body and body in joints and joints[body] not in ancestors:
                joint = joints[body]
                if kinds[joint] in (newton.JointType.FREE, newton.JointType.D6) and parents[joint] < 0:
                    break
                ancestors.add(joint)
                body = parents[joint]
        chain = sorted(ancestors)
        movable = [j for j in chain if kinds[j] in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)]
        pose = {-1: np.eye(4)}
        configurations = []
        if movable:
            unit = qmc.Sobol(len(movable), scramble=True, seed=0).random_base2(OPERATING_SAMPLE_POWER)
            for u, j in zip(unit.T, movable, strict=True):
                d = dofs[j]
                lo, hi = lower[d], upper[d]
                if kinds[j] == newton.JointType.REVOLUTE and hi - lo >= 2 * np.pi:
                    lo, hi = env.joint_q[q_starts[j]] + np.array([-np.pi, np.pi])
                values = np.r_[env.joint_q[q_starts[j]], lo + u * (hi - lo)]
                configurations.append(values)
                delta = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()
                if kinds[j] == newton.JointType.REVOLUTE:
                    delta[:, :3, :3] = Rotation.from_rotvec(values[:, None] * axes[d]).as_matrix()
                else:
                    delta[:, :3, 3] = values[:, None] * axes[d]
                pose[j] = delta
        world = {-1: np.eye(4)}
        for j in chain:
            parent = parents[j]
            if j in pose:
                world[children[j]] = (
                    world.get(parent, reset[parent]) @ parent_frames[j] @ pose[j] @ child_frames[j]
                )
            else:
                local = np.linalg.solve(world[-1] if parent < 0 else reset[parent], reset[children[j]])
                world[children[j]] = world.get(parent, reset[parent]) @ local
        cloud = []
        for body, local in points.items():
            transforms = np.atleast_3d(world.get(body, reset[body])).reshape(-1, 4, 4)
            local = np.concatenate(local)
            cloud.append(
                (local @ transforms[:, :3, :3].transpose(0, 2, 1) + transforms[:, None, :3, 3]).reshape(-1, 3)
            )
        samples = np.column_stack(configurations) if movable else np.empty((1, 0))
        yield ArmPositionSamples(arm.name, np.concatenate(cloud), np.asarray(movable, dtype=int), samples)


def body_meshes(env, *, include_bodies=None, visual=False):
    """Return merged collision or visible shapes in each body frame (-1: world)."""
    model = env.physics.model
    kinds, poses, scales = model.shape_type.numpy(), model.shape_transform.numpy(), model.shape_scale.numpy()
    bodies, flags = env.physics.shape_frames, model.shape_flags.numpy()
    required = newton.ShapeFlags.VISIBLE if visual else newton.ShapeFlags.COLLIDE_SHAPES
    selected = flags & int(required) != 0
    if visual:
        geometry = newton.GeoType
        selected &= np.isin(
            kinds,
            (
                geometry.MESH,
                geometry.CONVEX_MESH,
                geometry.BOX,
                geometry.SPHERE,
                geometry.CYLINDER,
                geometry.CAPSULE,
            ),
        )
    if include_bodies is not None:
        selected &= np.isin(bodies, include_bodies)
    meshes = []
    for body in np.unique(bodies[selected]):
        parts = []
        for i in np.flatnonzero(selected & (bodies == body)):
            vertices, faces = shape_triangles(model, i, kinds[i], scales[i])
            vertices = transform_points(poses[i], vertices)
            if body >= model.body_count:
                vertices = inverse_transform_points(env.rigid_pose(body), vertices)
            parts.append(trimesh.Trimesh(vertices, faces))
        mesh = trimesh.util.concatenate(parts)
        meshes.append((int(body), mesh.vertices, mesh.faces))
    return meshes


def collision_spheres(vertices, faces, density, device):
    def fit():
        result = fit_spheres_to_mesh(
            trimesh.Trimesh(vertices, faces),
            sphere_density=density,
            fit_type=SphereFitType.VOXEL,
            device_cfg=device,
        )
        return torch.column_stack((result.centers, result.radii)).cpu().numpy()

    return cached_artifact(
        "ik-spheres",
        (array_digest(vertices), array_digest(faces), density, device.device.type),
        fit,
        files=(__file__,),
        packages=("nvidia-curobo", "trimesh", "numpy", "scipy", "torch", "warp-lang"),
    )


@dataclass(frozen=True)
class LinkCollision:
    links: tuple[str, str]
    penetration_m: float


@dataclass(frozen=True)
class MotionFailure:
    kind: FailureKind
    arm: str | None
    message: str
    position_error_m: float | None = None
    orientation_error_rad: float | None = None
    collisions: tuple[LinkCollision, ...] = ()
    reached_pose: tuple[float, ...] | None = None  # world XYZ/XYZW of the closest IK attempt


@dataclass(frozen=True)
class MotionResult:
    """Joint coordinates for one IK solution or each step of a plan, or a failure."""

    joint_positions: np.ndarray | None = None
    reason: MotionFailure | None = None


@dataclass(frozen=True)
class SceneCollisionOptions:
    """Opt a privileged session into collision checking against the measured scene.

    Names refer to task object instances. Held objects are checked at their
    measured transforms relative to the requested arm's tool throughout the plan.
    """

    exclude_objects: tuple[str, ...] = ()
    held_object: str | None = None
    additional_held_objects: tuple[str, ...] = ()
    target_held_objects: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def held_objects(self):
        first = () if self.held_object is None else (self.held_object,)
        per_target = tuple(name for _, names in self.target_held_objects for name in names)
        return first + self.additional_held_objects + per_target


@dataclass(frozen=True)
class PlanningStart:
    """Predicted Newton joint coordinates and world body poses at a segment boundary."""

    joint_q: np.ndarray
    body_q: np.ndarray


@dataclass(frozen=True)
class ToolPathConstraint:
    """Penalize deviation from the segment line and/or its starting tool orientation."""

    linear: bool = False
    hold_orientation: bool = False
    position_tolerance_m: float | None = None
    orientation_tolerance_rad: float | None = None

    def __post_init__(self):
        if type(self.linear) is not bool or type(self.hold_orientation) is not bool:
            raise ValueError("linear and hold_orientation must be booleans.")
        if not (self.linear or self.hold_orientation):
            raise ValueError("Enable linear, hold_orientation, or both.")
        for name, tolerance, enabled, option in (
            ("position_tolerance_m", self.position_tolerance_m, self.linear, "linear"),
            (
                "orientation_tolerance_rad",
                self.orientation_tolerance_rad,
                self.hold_orientation,
                "hold_orientation",
            ),
        ):
            if tolerance is None:
                continue
            if not enabled:
                raise ValueError(f"{name} requires {option}=true.")
            if finite_vector([tolerance], 1) is None or tolerance <= 0:
                raise ValueError(f"{name} must be a positive finite number.")


@dataclass(frozen=True)
class Collider:
    frame: int
    owner: str | None
    obstacle: Cuboid | Mesh
    pose: tuple
    bounds: np.ndarray


@dataclass
class PlanningWorld:
    """Keep one CuRobo scene resident while updating poses and exclusions in place."""

    colliders: tuple[Collider, ...]
    extra_boxes: int
    poses: tuple = ()
    excluded: frozenset[str] = frozenset()
    extras: tuple = ()

    @property
    def capacity(self):
        boxes = sum(isinstance(collider.obstacle, Cuboid) for collider in self.colliders)
        return {"cuboid": boxes + self.extra_boxes, "mesh": len(self.colliders) - boxes}

    def load(self, planner, env, inverse):
        self.poses = frame_poses(env, self.colliders, inverse)
        scene = Scene()
        for collider, pose in zip(self.colliders, self.poses, strict=True):
            scene.add_obstacle(replace(collider.obstacle, pose=list(pose)))
        planner.update_world(scene)

    def sync(self, planner, env, inverse, device, options, extras, body_q=None):
        checker = planner.scene_collision_checker
        excluded = frozenset((*options.exclude_objects, *options.held_objects))
        poses = frame_poses(env, self.colliders, inverse, body_q)
        for collider, pose, previous in zip(self.colliders, poses, self.poses, strict=True):
            name = collider.obstacle.name
            if pose != previous:
                checker.update_obstacle_pose(name, Pose.from_list(pose, device_cfg=device))
            enabled = collider.owner not in excluded
            if enabled != (collider.owner not in self.excluded):
                checker.enable_obstacle(name, enabled)
        self.poses, self.excluded = poses, excluded

        boxes = tuple(
            (tuple(dims), curobo_pose(wp.transform_multiply(inverse, transform(pose))))
            for _, dims, pose in extras
        )
        if boxes != self.extras:
            storage = checker.data.cuboids
            for i, (dims, pose) in enumerate(boxes):
                name = f"explicit:{i}"
                if name in storage.get_names(0):
                    storage.update_dims(name, device.to_device(dims))
                    checker.update_obstacle_pose(name, Pose.from_list(pose, device_cfg=device))
                    checker.enable_obstacle(name)
                else:
                    storage.add(Cuboid(name=name, dims=list(dims), pose=list(pose)))
            for i in range(len(boxes), len(self.extras)):
                checker.enable_obstacle(f"explicit:{i}", False)
            self.extras = boxes
        # Roadmap validity also depends on the current posture of the other arm and payload.
        if planner.graph_planner is not None:
            planner.graph_planner.reset_buffer()

    def attachment_spheres(self, env, owners, tool_pose, *, max_spheres=ATTACHMENT_SPHERES):
        """Cover the payload's measured rigid geometry with a tool-local sphere grid."""
        colliders = tuple(collider for collider in self.colliders if collider.owner in owners)
        frame = colliders[0].frame
        anchor = transform(env.rigid_pose(frame))
        inverse = wp.transform_inverse(anchor)
        corners = []
        for collider in colliders:
            relative = wp.transform_multiply(inverse, world_pose(env, collider))
            corners.append(transform_points(relative, trimesh.bounds.corners(collider.bounds)))
        points = np.concatenate(corners)
        lower, upper = points.min(axis=0), points.max(axis=0)
        count = np.ones(3, dtype=int)
        while np.prod(count) < max_spheres:
            count[np.argmax((upper - lower) / count)] *= 2
        spacing = (upper - lower) / count
        grid = np.stack(np.meshgrid(*(np.arange(n) + 0.5 for n in count), indexing="ij"), axis=-1)
        relative = wp.transform_multiply(wp.transform_inverse(transform(tool_pose)), anchor)
        centers = transform_points(relative, lower + grid.reshape(-1, 3) * spacing)
        return np.column_stack((centers, np.full(len(centers), np.linalg.norm(spacing) / 2)))


@dataclass(frozen=True)
class LockedJoint:
    coordinate: int
    link_index: int
    initial_position: float
    transform: np.ndarray
    axis: np.ndarray
    prismatic: bool

    def at(self, position):
        delta = position - self.initial_position
        matrix = self.transform.copy()
        if self.prismatic:
            matrix[:3, 3] += matrix[:3, :3] @ (self.axis * delta)
        else:
            matrix[:3, :3] = matrix[:3, :3] @ Rotation.from_rotvec(self.axis * delta).as_matrix()
        return matrix


class Kinematics:
    """Solve world tool poses and plan from the same collision-aware robot model."""

    def __init__(self, env, name, *, upstream=None, orientation_only=False):
        chain = self._init_chain_metadata(env, name, upstream, orientation_only)
        meshes = body_meshes(env, include_bodies=env.physics.robot_bodies)
        branches = self._init_chain_geometry(chain, meshes)
        locks = self._init_urdf(chain, branches, meshes)
        self._init_collision_model(chain, meshes, locks)

    def _init_chain_metadata(self, env, name, upstream, orientation_only) -> _JointTree:
        model = env.physics.model
        self.env = env
        targets = (name,) if isinstance(name, str) else tuple(name)
        if not targets or len(set(targets)) != len(targets):
            raise ValueError("IK chain requires one or more unique target parts")
        self.targets = targets
        ancestors = (upstream,) if isinstance(upstream, str) else upstream or ()
        self.parts = tuple(dict.fromkeys((*ancestors, *targets)))
        self.mobile = env.part(self.parts[0]).kind == "base"
        self.part = env.part(targets[0])
        self.orientation_only = orientation_only
        if isinstance(orientation_only, bool):
            self._orientation_only_targets = frozenset(targets) if orientation_only else frozenset()
        else:
            self._orientation_only_targets = frozenset(orientation_only)
            if unknown := self._orientation_only_targets - set(targets):
                raise ValueError(f"Unknown orientation_only targets: {sorted(unknown)}")
        self.tool_frames = ("tool",) if len(targets) == 1 else tuple(f"tool_{t}" for t in targets)
        self.device = DeviceCfg(device=torch.device(str(model.device) if model.device.is_cuda else "cuda:0"))

        parent, child, kinds = model.joint_parent.numpy(), model.joint_child.numpy(), model.joint_type.numpy()
        q_start = model.joint_q_start.numpy()
        tree = np.flatnonzero(model.joint_articulation.numpy() >= 0)
        movable = tree[np.isin(kinds[tree], (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC))]
        self.coordinates = [i for part in self.parts for i in env.binding(part).coordinates]
        indices = np.searchsorted(q_start[movable], self.coordinates)
        if not self.coordinates or np.any(indices >= len(movable)):
            raise ValueError(f"{name}: IK requires revolute or prismatic joints")
        controlled = movable[indices]
        if not np.array_equal(q_start[controlled], self.coordinates):
            raise ValueError(f"{name}: IK requires revolute or prismatic joints")
        joint_of = np.full(model.body_count, -1, dtype=int)
        joint_of[child[tree]] = tree
        tool_bodies = []
        for target in targets:
            part = env.part(target)
            if part.eef:
                tool_bodies.append(env.link_body(target, part.eef))
            else:
                part_coords = env.binding(target).coordinates
                part_joint = movable[np.searchsorted(q_start[movable], part_coords[-1])]
                tool_bodies.append(int(child[part_joint]))
        self.tool_bodies = tuple(tool_bodies)
        self.tool = self.tool_bodies[0]
        controlled_set = set(controlled)
        remaining = set(controlled)
        mounts = []
        for tool_body in self.tool_bodies:
            body = tool_body
            top_parent = None
            while body >= 0:
                joint = joint_of[body]
                if joint < 0 or (not self.mobile and kinds[joint] != FIXED and joint not in controlled_set):
                    break
                if joint in controlled_set:
                    remaining.discard(joint)
                    top_parent = int(parent[joint])
                body = int(parent[joint])
            if top_parent is None:
                raise ValueError(f"{name}: controlled joints must reach every configured tool")
            mounts.append(top_parent)
        if remaining:
            raise ValueError(f"{name}: controlled joints must share one root and reach every configured tool")
        unique_mounts = tuple(dict.fromkeys(mounts))
        if len(unique_mounts) == 1:
            body = unique_mounts[0]
        else:

            def fixed_chain(node):
                nodes = [node]
                while node >= 0:
                    joint = joint_of[node]
                    if joint < 0 or kinds[joint] != FIXED:
                        break
                    node = int(parent[joint])
                    nodes.append(node)
                return nodes

            fixed_chains = [fixed_chain(m) for m in unique_mounts]
            common = [set(c) for c in fixed_chains[1:]]
            body = next((n for n in fixed_chains[0] if all(n in s for s in common)), None)
            if body is None:
                raise ValueError(f"{name}: controlled joints must share one fixed mounting root")
        self.root = body
        # The chain is mounted on its root's ancestors; scene planning keeps them out of its world.
        self.mount = set()
        while body >= 0:
            self.mount.add(body)
            joint = joint_of[body]
            body = int(parent[joint]) if joint >= 0 else -1
        # Each moving body takes its scene cover radius from the part owning its nearest movable joint.
        part_of_coordinate = {
            i: part for part in env.task.robot.parts for i in env.binding(part.name).coordinates
        }
        owner_of_joint = {
            int(j): part_of_coordinate[int(q_start[j])]
            for j in movable
            if int(q_start[j]) in part_of_coordinate
        }
        self.owner_part = {}
        for body in range(len(joint_of)):
            node = body
            while node >= 0 and joint_of[node] >= 0 and joint_of[node] not in owner_of_joint:
                node = int(parent[joint_of[node]])
            if node >= 0 and joint_of[node] >= 0:
                self.owner_part[body] = owner_of_joint[joint_of[node]]

        return _JointTree(parent, child, kinds, q_start, tree, movable, controlled, joint_of, unique_mounts)

    def _init_chain_geometry(self, chain, meshes):
        env = self.env
        parent, child, tree = chain.parent, chain.child, chain.tree
        joint_of = chain.joint_of
        x_c = env.physics.model.joint_X_c.numpy()
        # Export the entire moving subtree plus any intervening fixed links below self.root.
        # For a torso solve this includes both arms and the head, even when held at measured coordinates.
        seed_bodies = []
        for mount in chain.mounts:
            node = mount
            while node != self.root:
                seed_bodies.append(node)
                node = int(parent[joint_of[node]])
        for j in chain.controlled:
            if int(parent[j]) == self.root:
                seed_bodies.append(int(child[j]))
        branches, seen_branches = [], set()
        for b in seed_bodies:
            if b in seen_branches:
                continue
            queue = [b]
            seen_branches.add(b)
            for body in queue:
                branches.append(body)
                for child_j in tree[parent[tree] == body]:
                    next_body = int(child[child_j])
                    if next_body not in seen_branches:
                        seen_branches.add(next_body)
                        queue.append(next_body)
        # cuRobo only imports ancestors of tools and collision links. Display-only
        # branches (for example the steering and drive joints) have no locks there.
        required = set(self.tool_bodies) | {body for body, _, _ in meshes}
        for body in reversed(branches):
            if body in required:
                required.add(parent[joint_of[body]])
        branches = [body for body in branches if body in required]
        offsets = [None] * len(env.rigid_labels)
        for body in branches:
            joint = joint_of[body]
            offsets[body] = wp.transform_inverse(wp.transform(*np.split(x_c[joint], [3])))
        self.link_offsets = offsets
        return branches

    def _init_urdf(self, chain, branches, meshes):
        env = self.env
        model = env.physics.model
        controlled = chain.controlled
        qd_start = model.joint_qd_start.numpy()
        x_p = model.joint_X_p.numpy()
        offsets = self.link_offsets
        self.names = [f"j{j}" for j in controlled]
        spans = []
        start = 0
        for part in env.task.robot.parts:
            end = start + part.action_dim
            spans.append((part.name, range(start, end)))
            start = end
        self.command_coordinates = [i for part in self.parts for i in get(spans, part)]
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        self.lower, self.upper = lower[qd_start[controlled]], upper[qd_start[controlled]]
        self._default_qpos = np.array(
            [q for part in self.parts for q in env.part(part).initial_qpos], dtype=float
        )
        posture_terms, part_seeds = [], []
        continuity_weight = 0.0
        part_offset = 0
        for part_name in self.parts:
            part = env.part(part_name)
            end = part_offset + len(env.binding(part_name).coordinates)
            posture = part.ik_posture
            if posture is not None:
                span = slice(part_offset, end)
                qpos = np.asarray(posture.qpos, dtype=float) if posture.qpos else None
                weight = np.asarray(posture.weight, dtype=float) if posture.weight else None
                bounds = tuple(
                    (np.asarray(b.coeffs, dtype=float), b.weight, b.lower, b.upper) for b in posture.bounds
                )
                posture_terms.append((span, qpos, weight, bounds))
                continuity_weight = max(continuity_weight, posture.continuity_weight)
                if posture.seeds:
                    clamped = np.clip(
                        np.asarray(posture.seeds, dtype=float), self.lower[span], self.upper[span]
                    )
                    part_seeds.append((span, clamped))
            part_offset = end
        self._posture_terms = tuple(posture_terms)
        self._part_seeds = tuple(part_seeds)
        self._continuity_weight = continuity_weight
        self.has_posture = bool(self._posture_terms or self._part_seeds)
        effort, velocity, axes = (
            model.joint_effort_limit.numpy(),
            model.joint_velocity_limit.numpy(),
            model.joint_axis.numpy(),
        )
        if self.mobile:
            self.travel_per_step = (
                np.r_[env.task.robot.max_vel, velocity[qd_start[controlled[3:]]]] * env.physics.control_dt
            )

        urdf = [
            '<robot name="robot">',
            '<link name="root"/>',
            *(f'<link name="{f}"/>' for f in self.tool_frames),
        ]
        locks = {}
        self.lock_coordinates = []
        joint_q = env.joint_q
        for body in branches:
            j = chain.joint_of[body]
            up = int(chain.parent[j])
            kind = URDF_TYPES[chain.kinds[j]]
            above = wp.transform_identity() if up == self.root else offsets[up]
            transform = wp.transform_multiply(above, wp.transform(*np.split(x_p[j], [3])))
            urdf += [f'<link name="b{body}"/>', f'<joint name="j{j}" type="{kind}">', origin(transform)]
            parent_link = "root" if up == self.root else f"b{up}"
            urdf += [f'<parent link="{parent_link}"/>', f'<child link="b{body}"/>']
            if kind != "fixed":
                d = qd_start[j]
                limit = f'lower="{lower[d]}" upper="{upper[d]}" effort="{effort[d]}" velocity="{velocity[d]}"'
                urdf += [f'<axis xyz="{" ".join(map(str, axes[d]))}"/>', f"<limit {limit}/>"]
                if j not in controlled:
                    joint_name = f"j{j}"
                    coordinate = int(chain.q_start[j])
                    locks[joint_name] = float(joint_q[coordinate])
                    self.lock_coordinates.append(
                        (joint_name, coordinate, f"b{body}", axes[d], kind == "prismatic")
                    )
            urdf.append("</joint>")
        for frame, tool_body in zip(self.tool_frames, self.tool_bodies, strict=True):
            urdf += [f'<joint name="{frame}" type="fixed">', origin(offsets[tool_body])]
            urdf += [f'<parent link="b{tool_body}"/>', f'<child link="{frame}"/>', "</joint>"]

        self.stationary_bodies = [b for b, _, _ in meshes if offsets[b] is None]
        self.body_spheres = []
        inverse = wp.transform_inverse(self.root_pose())
        for body in self.stationary_bodies:
            transform = wp.transform_multiply(inverse, wp.transform(*np.split(env.rigid_pose(body), [3])))
            urdf += [
                f'<link name="b{body}"/>',
                f'<joint name="fixed{body}" type="fixed">',
                origin(transform),
                '<parent link="root"/>',
                f'<child link="b{body}"/>',
                "</joint>",
            ]
        self.files = tempfile.TemporaryDirectory()
        self.urdf = Path(self.files.name) / "robot.urdf"
        self.urdf.write_text("\n".join([*urdf, "</robot>"]))
        self.link_names = tuple(
            (f"b{body}", env.rigid_labels[body]) for body in (*branches, *self.stationary_bodies)
        )

        return locks

    def _init_collision_model(self, chain, meshes, locks):
        env = self.env
        model = env.physics.model
        parent, child, kinds = chain.parent, chain.child, chain.kinds
        q_start, movable, joint_of = chain.q_start, chain.movable, chain.joint_of
        offsets = self.link_offsets
        robot_bodies = env.physics.robot_bodies
        # Collapse rigid components for pair filtering, including the root's fixed links.
        rigid_parent = np.full(len(env.rigid_labels), -1, dtype=int)
        fixed = (kinds == FIXED) & np.isin(parent, robot_bodies) & np.isin(child, robot_bodies)
        rigid_parent[child[fixed]] = parent[fixed]

        def component(body):
            while body >= 0 and rigid_parent[body] >= 0:
                body = rigid_parent[body]
            return int(body)

        components = [component(body) for body in range(len(env.rigid_labels))]
        colliding_components = {components[body] for body, _, _ in meshes}
        # A compound joint can have collisionless intermediate axis links. The
        # adjacent collision-bearing components are still mechanical neighbors.
        neighbors = set()
        for body, _, _ in meshes:
            if offsets[body] is None:
                continue
            group = components[body]
            ancestor = int(parent[joint_of[group]])
            while ancestor >= 0 and components[ancestor] not in colliding_components:
                joint = joint_of[ancestor]
                ancestor = int(parent[joint]) if joint >= 0 else -1
            if ancestor >= 0:
                neighbors.add(frozenset((group, components[ancestor])))

        arms = [part for part in env.task.robot.parts if part.kind == "arm"]
        body_of_coordinate = np.full(model.joint_coord_count, -1, dtype=int)
        body_of_coordinate[q_start[movable]] = child[movable]
        for arm in arms:
            required = {body_of_coordinate[i] for i in env.binding(arm.name).coordinates}
            required.update(env.link_body(arm.name, link) for link in (arm.eef, *env.fingers(arm.name)))
            for body in sorted(required):
                if components[body] not in colliding_components:
                    raise ValueError(f"{env.task.robot.id}: no collision shapes for {env.labels[body]}")
        chassis_binding = env.physics.bindings.get("chassis")
        if chassis_binding is not None and not (
            colliding_components & {components[b] for b in chassis_binding.bodies}
        ):
            raise ValueError(f"{env.task.robot.id}: no collision shapes for the chassis")
        arm_fingers = {
            arm.name: tuple(env.link_body(arm.name, finger) for finger in env.fingers(arm.name))
            for arm in arms
        }
        self.finger_bodies = tuple(b for target in self.targets for b in arm_fingers.get(target, ()))
        finger_groups = [{components[finger] for finger in arm_fingers[arm.name]} for arm in arms]
        arm_finger_groups = {arm.name: group for arm, group in zip(arms, finger_groups, strict=True)}
        target_frame_of = dict(zip(self.targets, self.tool_frames, strict=True))
        target_grasp_links = []
        for arm in arms:
            tool_body = env.link_body(arm.name, arm.eef)
            if offsets[tool_body] is None:
                continue
            frame = target_frame_of.get(arm.name, f"attach_{arm.name}")
            groups = {components[tool_body], *arm_finger_groups[arm.name]}
            target_grasp_links.append(
                (
                    arm.name,
                    frame,
                    tool_body,
                    tuple(f"b{body}" for body, _, _ in meshes if components[body] in groups),
                )
            )
        self._target_attachments = tuple(target_grasp_links)
        if self._target_attachments:
            share = max(1, ATTACHMENT_SPHERES // len(self._target_attachments))
            self._attachment_sphere_budget = 1 << (share.bit_length() - 1)
        else:
            self._attachment_sphere_budget = 0
        self.grasp_links = list(
            dict.fromkeys(link for _, _, _, links in self._target_attachments for link in links)
        )

        settings = self.part if self.part.kind == "arm" else arms[0]
        self._init_collision_spheres(meshes, components, neighbors, finger_groups, settings, locks)

    def _init_collision_spheres(self, meshes, components, neighbors, finger_groups, settings, locks):
        env = self.env
        offsets = self.link_offsets
        spheres = {}
        for body, vertices, faces in meshes:
            if offsets[body] is not None:
                vertices = transform_points(offsets[body], vertices)
            fit = collision_spheres(vertices, faces, settings.sphere_density, self.device)
            if not len(fit):
                raise ValueError(f"{env.task.robot.id}: no collision spheres for {env.rigid_labels[body]}")
            spheres[f"b{body}"] = [{"center": row[:3], "radius": row[3]} for row in fit.tolist()]
            centers = fit[:, :3]
            if offsets[body] is not None:
                centers = transform_points(np.asarray(wp.transform_inverse(offsets[body])), centers)
            self.body_spheres.append((body, centers, fit[:, 3] + settings.sphere_buffer))
        ignore = {}
        stationary = set(self.stationary_bodies)
        link_body = {env.rigid_labels[body].rsplit("/", 1)[-1]: body for body, _, _ in meshes}
        ignored_pairs = {
            frozenset((link_body[a], link_body[b])) for a, b in env.task.robot.self_collision_ignore
        }
        for body, _, _ in meshes:
            group = components[body]
            ignore[f"b{body}"] = [
                f"b{other}"
                for other, _, _ in meshes
                if body != other
                and (
                    (body in stationary and other in stationary)
                    or group == components[other]
                    or frozenset((group, components[other])) in neighbors
                    or any(group in fingers and components[other] in fingers for fingers in finger_groups)
                    or frozenset((body, other)) in ignored_pairs
                )
            ]

        count = len(self.names)
        self._planner_handles = {}
        self.robot_config = {
            "robot_cfg": {
                "kinematics": {
                    "urdf_path": str(self.urdf),
                    "base_link": "root",
                    "tool_frames": list(self.tool_frames),
                    "collision_link_names": list(spheres),
                    "collision_spheres": spheres,
                    "collision_sphere_buffer": settings.sphere_buffer,
                    "self_collision_buffer": {},
                    "self_collision_ignore": ignore,
                    "lock_joints": locks,
                    "cspace": {
                        "joint_names": self.names,
                        "default_joint_position": [
                            q for part in self.parts for q in env.part(part).initial_qpos
                        ],
                        "null_space_weight": [1.0] * count,
                        "cspace_distance_weight": [1.0] * count,
                        "max_acceleration": settings.acceleration,
                        "max_jerk": settings.jerk,
                    },
                }
            }
        }

    def _build_planner(self, *, collision_cache=None, robot_config=None):
        config = MotionPlannerCfg.create(
            robot=self.robot_config if robot_config is None else robot_config,
            collision_cache=collision_cache,
            self_collision_check=True,
            device_cfg=self.device,
            position_tolerance=POSITION_TOLERANCE,
            orientation_tolerance=ORIENTATION_TOLERANCE,
            interpolation_dt=1.0 / self.env.task.control_hz,
        )
        # MotionPlanner plans one trajectory at a time. Give only its IK batched capacity.
        config.ik_solver_config = replace(config.ik_solver_config, max_batch_size=IK_BATCH_SIZE)
        planner = MotionPlanner(config)
        if self._orientation_only_targets:
            planner.update_tool_pose_criteria(
                {
                    frame: self._orientation_only_criteria()
                    for target, frame in zip(self.targets, self.tool_frames, strict=True)
                    if target in self._orientation_only_targets
                }
            )
        return planner

    def _orientation_only_criteria(self):
        position = torch.zeros((3, 3), **self.device.as_torch_dict())
        return ToolPoseCriteria(terminal_position_projector=position, device_cfg=self.device)

    def _default_tool_pose_criteria(self):
        position = torch.zeros((3, 3), **self.device.as_torch_dict()) if self.orientation_only else None
        return ToolPoseCriteria(terminal_position_projector=position, device_cfg=self.device)

    @cached_property
    def planner(self):
        return self._build_planner()

    @cached_property
    def obstacle_planner(self):
        return self._build_planner(collision_cache=OBSTACLE_CACHE)

    @cached_property
    def _scene_world(self):
        other_arms = {
            part.name
            for part in self.env.task.robot.parts
            if part.kind == "arm" and part.name not in self.parts
        }
        # An arm owns the links below its joints and its own mount, never the trunk this chain
        # stands on or unrelated fixed links; bindings may span the whole articulation.
        model = self.env.physics.model
        up = dict(zip(model.joint_child.numpy().tolist(), model.joint_parent.numpy().tolist(), strict=True))

        def lineage(body):
            while body >= 0:
                yield body
                body = up.get(body, -1)

        coordinates = {
            i
            for part in self.env.task.robot.parts
            if part.name in other_arms or part.parent in other_arms
            for i in self.env.binding(part.name).coordinates
        }
        kinds, q_start = model.joint_type.numpy(), model.joint_q_start.numpy()
        arm_links = {
            int(model.joint_child.numpy()[j])
            for j in np.flatnonzero(np.isin(kinds, (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)))
            if int(q_start[j]) in coordinates
        }
        mounts = {body for link in arm_links for body in lineage(link)} - self.mount
        stationary_arms = [
            body
            for body in self.stationary_bodies
            if body in mounts or not arm_links.isdisjoint(lineage(body))
        ]
        robot = tuple(
            mesh_collider(f"robot:{body}", body, None, vertices, faces)
            for body, vertices, faces in body_meshes(self.env, include_bodies=stationary_arms)
        )
        return PlanningWorld(collision_geometry(self.env) + robot, OBSTACLE_CACHE["obb"])

    @cached_property
    def scene_cover(self):
        """Surface cover spheres of the moving links: (body, centers in body coordinates, radii)."""
        moving = [
            (body, centers, radii)
            for body, centers, radii in self.body_spheres
            if self.link_offsets[body] is not None
        ]
        meshes = body_meshes(self.env, include_bodies=[body for body, _, _ in moving])
        cover = []
        default_part = (
            self.part
            if self.part.kind == "arm"
            else next(p for p in self.env.task.robot.parts if p.kind == "arm")
        )
        for (_, vertices, faces), (body, centers, radii) in zip(meshes, moving, strict=True):
            radius = self.owner_part.get(body, default_part).cover_radius
            spheres = cover_link_surface(vertices, faces, centers, radii, radius)
            if len(spheres):
                cover.append((body, spheres[:, :3], spheres[:, 3]))
        return tuple(cover)

    @cached_property
    def _scene_planner(self):
        config = deepcopy(self.robot_config)
        kinematics = config["robot_cfg"]["kinematics"]
        aliases, urdf = [], []
        for body, centers, radii in self.scene_cover:
            points = transform_points(self.link_offsets[body], centers)
            link = f"scene_b{body}"
            aliases.append(link)
            urdf.extend(
                (
                    f'<link name="{link}"/>',
                    f'<joint name="fixed_{link}" type="fixed">'
                    f'<parent link="b{body}"/><child link="{link}"/></joint>',
                )
            )
            kinematics["collision_spheres"][link] = [
                {"center": point.tolist(), "radius": radius}
                for point, radius in zip(points, radii, strict=True)
            ]
        for _, frame, tool_body, _ in self._target_attachments:
            if frame in self.tool_frames:
                continue
            urdf.extend(
                (
                    f'<link name="{frame}"/>',
                    f'<joint name="fixed_{frame}" type="fixed">',
                    origin(self.link_offsets[tool_body]),
                    f'<parent link="b{tool_body}"/><child link="{frame}"/></joint>',
                )
            )
        scene_urdf = self.urdf.with_name("scene_robot.urdf")
        scene_urdf.write_text(self.urdf.read_text().replace("</robot>", "\n".join([*urdf, "</robot>"])))
        kinematics["urdf_path"] = str(scene_urdf)
        # Surface cover spheres belong to the world check. The existing self
        # collision model retains its mechanical adjacency and gripper rules.
        links = kinematics["collision_link_names"]
        attachment_frames = tuple(frame for _, frame, _, _ in self._target_attachments)
        links.extend((*aliases, *attachment_frames))
        if attachment_frames:
            kinematics["extra_collision_spheres"] = {
                frame: self._attachment_sphere_budget for frame in attachment_frames
            }
        ignore = kinematics["self_collision_ignore"]
        for names in ignore.values():
            names.extend(aliases)
        for alias in aliases:
            ignore[alias] = [link for link in links if link != alias]
        for _, frame, _, grasp_links in self._target_attachments:
            ignore[frame] = [*grasp_links, *aliases]
            for link in grasp_links:
                ignore[link].append(frame)
        planner = self._build_planner(collision_cache=self._scene_world.capacity, robot_config=config)
        params = planner.kinematics.kinematics_config
        for body in self.stationary_bodies:
            # These links still participate in robot self-collision. Their
            # existing environmental contacts cannot change during this plan.
            params.set_link_collision_mask(f"b{body}", 0)
        self._scene_world.load(planner, self.env, wp.transform_inverse(self.root_pose()))
        return planner

    def _scene_options_failure(self, options):
        try:
            _ = self.env.privileged
        except PermissionError:
            return MotionFailure(
                "invalid_goal", self.part.name, "Scene planning requires a privileged session."
            )
        task = self.env.task
        names = {obj.name for obj in (*task.all_objects, *task.room_behaviors)}
        if unknown := set(options.exclude_objects) - names:
            return MotionFailure("invalid_goal", self.part.name, f"Unknown scene objects: {sorted(unknown)}.")
        collidable = {collider.owner for collider in self._scene_world.colliders}
        has_single_held = options.held_object is not None or bool(options.additional_held_objects)
        if has_single_held and options.target_held_objects:
            return MotionFailure(
                "invalid_goal", self.part.name, "Specify held_object or target_held_objects, not both."
            )
        if has_single_held and (
            len(self.targets) != 1 or self.part.kind != "arm" or not set(options.held_objects) <= collidable
        ):
            return MotionFailure(
                "invalid_goal", self.part.name, "Expected a collidable object held by this arm."
            )
        if options.target_held_objects:
            arm_targets = {target for target, _, _, _ in self._target_attachments}
            for target, held_names in options.target_held_objects:
                if target not in arm_targets or not set(held_names) <= collidable:
                    return MotionFailure(
                        "invalid_goal", target, "Expected a collidable object held by this arm."
                    )
        return None

    def _prepare_plan(self, obstacles, privileged_scene, *, collision_frame=None, planning_start=None):
        if privileged_scene is not None:
            planner = self._scene_planner
            start = self.sync(planner, planning_start=planning_start)
            body_q = None if planning_start is None else planning_start.body_q
            self._scene_world.sync(
                planner,
                self.env,
                wp.transform_inverse(self.root_pose(body_q) if collision_frame is None else collision_frame),
                self.device,
                privileged_scene,
                obstacles or (),
                body_q,
            )
            manager = planner.attachment_manager
            for _, frame, _, _ in self._target_attachments:
                manager.detach(frame)
            if privileged_scene.target_held_objects:
                for target, held_names in privileged_scene.target_held_objects:
                    if not held_names:
                        continue
                    _, frame, tool_body, _ = next(
                        entry for entry in self._target_attachments if entry[0] == target
                    )
                    spheres = self._scene_world.attachment_spheres(
                        self.env,
                        held_names,
                        self.env.body_q[tool_body],
                        max_spheres=self._attachment_sphere_budget,
                    )
                    manager.update(self.device.to_device(spheres), start, link_name=frame)
            elif privileged_scene.held_objects:
                # The tool-to-payload transform comes from the measured grasp.
                # It stays fixed when the start posture advances to the next waypoint.
                _, frame, _, _ = next(
                    entry for entry in self._target_attachments if entry[0] == self.part.name
                )
                spheres = self._scene_world.attachment_spheres(
                    self.env,
                    privileged_scene.held_objects,
                    self.pose(),
                    max_spheres=self._attachment_sphere_budget,
                )
                manager.update(self.device.to_device(spheres), start, link_name=frame)
            return planner, start
        planner = self.obstacle_planner if obstacles is not None else self.planner
        start = self.sync(planner)
        if obstacles is not None:
            self.update_obstacles(planner, obstacles)
        return planner, start

    @cached_property
    def _narrow_collision(self):
        model = self.env.physics.model
        geometry = copy(model)
        geometry.particle_count = 0
        pipeline = newton.CollisionPipeline(geometry, soft_contact_max=0, publish_capacity=False)
        moving = np.asarray(
            [body for body, offset in enumerate(self.link_offsets) if offset is not None], dtype=int
        )
        return pipeline, pipeline.contacts(), model.state(), model.shape_body.numpy(), moving

    def exact_scene_penetration(self, joints, options):
        """Measure Newton collider penetration (m) at an arm and payload endpoint."""
        physics = self.env.physics
        pipeline, buffer, scratch, shape_body, moving = self._narrow_collision
        q = physics.state_0.joint_q.numpy().copy()
        q[self.coordinates] = joints
        scratch.joint_q.assign(q)
        scratch.joint_qd.assign(physics.state_0.joint_qd)
        newton.eval_fk(physics.model, scratch.joint_q, scratch.joint_qd, scratch)
        fk_q = scratch.body_q.numpy()
        ref = self.root if self.root >= 0 else (physics.robot_bodies[0] if physics.robot_bodies else -1)
        if ref >= 0 and not np.allclose(self.env.body_q[ref], fk_q[ref], atol=1e-6):
            delta = wp.transform_multiply(
                wp.transform(*np.split(self.env.body_q[ref], [3])),
                wp.transform_inverse(wp.transform(*np.split(fk_q[ref], [3]))),
            )
            robot = list(physics.robot_bodies)
            shifted = [
                wp.transform_multiply(delta, wp.transform(*np.split(pose, [3]))) for pose in fk_q[robot]
            ]
            fk_q[robot] = np.array([(*pose.p, *pose.q) for pose in shifted], dtype=fk_q.dtype)
            scratch.body_q.assign(fk_q)
        payload = ()
        if options.held_objects:
            payload = tuple(body for name in options.held_objects for body in self.env.rigid_links(name))
            live = physics.state_0.body_q.numpy()
            delta = wp.transform_multiply(
                transform(fk_q[self.tool]), wp.transform_inverse(transform(live[self.tool]))
            )
            for body in payload:
                shifted = wp.transform_multiply(delta, transform(live[body]))
                fk_q[body] = (*shifted.p, *shifted.q)
            scratch.body_q.assign(fk_q)
        pipeline.collide(scratch, buffer)
        contacts = RigidContacts(buffer)
        if contacts.count > buffer.rigid_contact_max:
            raise RuntimeError("Scratch collision query exceeded its contact capacity")
        selected = np.flatnonzero(contacts.distinct)
        pair = contacts.pair[selected]
        bodies = shape_body[pair]
        is_moving = np.isin(bodies, moving)
        checked = is_moving[:, 0] ^ is_moving[:, 1]
        if payload:
            is_payload = np.isin(bodies, payload)
            touching_payload = is_payload[:, 0] ^ is_payload[:, 1]
            gripping = touching_payload & np.isin(bodies, self.finger_bodies).any(axis=1)
            checked = (checked | touching_payload) & ~gripping
        excluded = tuple(
            shape
            for name, _, _, shapes in physics.objects
            if name not in options.held_objects and name in options.exclude_objects
            for shape in shapes
        )
        if excluded:
            checked &= ~np.isin(pair, excluded).any(axis=1)
        distances = contacts.distances(fk_q, bodies[checked], selected[checked], margins=True)
        return float(-distances.min(initial=0))

    @cached_property
    def collision_checker(self):
        return RobotCollisionChecker(
            RobotCollisionCheckerCfg.load_from_config(
                self.planner.config.ik_solver_config.robot_config, device_cfg=self.device
            )
        )

    @cached_property
    def rigid_collision_query(self):
        return RigidCollisionQuery(self.env)

    @cached_property
    def fixed_transforms(self):
        return self.planner.kinematics.kinematics_config.fixed_transforms

    @cached_property
    def stationary_links(self):
        indices = self.planner.kinematics.kinematics_config.link_name_to_idx_map
        return [indices[f"b{body}"] for body in self.stationary_bodies]

    @cached_property
    def locked(self):
        indices = self.planner.kinematics.kinematics_config.link_name_to_idx_map
        locks = self.robot_config["robot_cfg"]["kinematics"]["lock_joints"]
        return [
            LockedJoint(
                coord,
                indices[link],
                locks[name],
                self.fixed_transforms[indices[link]].cpu().numpy().copy(),
                axis,
                prismatic,
            )
            for name, coord, link, axis, prismatic in self.lock_coordinates
        ]

    def _handles(self, planner):
        key = id(planner)
        handles = self._planner_handles.get(key)
        if handles is None:
            fixed = planner.kinematics.kinematics_config.fixed_transforms
            indices = planner.kinematics.kinematics_config.link_name_to_idx_map
            stationary = [indices[f"b{body}"] for body in self.stationary_bodies]
            locks = self.robot_config["robot_cfg"]["kinematics"]["lock_joints"]
            locked = [
                LockedJoint(
                    coord,
                    indices[link],
                    locks[name],
                    fixed[indices[link]].cpu().numpy().copy(),
                    axis,
                    prismatic,
                )
                for name, coord, link, axis, prismatic in self.lock_coordinates
            ]
            handles = (fixed, stationary, locked)
            self._planner_handles[key] = handles
        return handles

    def sync_locked_joints(self, positions, planner=None):
        fixed, _, locked = self._handles(self.planner if planner is None else planner)
        if locked:
            indices = [joint.link_index for joint in locked]
            matrices = np.stack([joint.at(positions[joint.coordinate]) for joint in locked])
            fixed[indices] = self.device.to_device(matrices)

    def sync(self, planner=None, *, planning_start=None):
        """Refresh locked joints and stationary bodies from the selected start state."""
        target = self.planner if planner is None else planner
        fixed, stationary, _ = self._handles(target)
        body_q = self.env.body_q if planning_start is None else planning_start.body_q
        joint_q = self.env.joint_q if planning_start is None else planning_start.joint_q
        if self.stationary_bodies:
            body_poses = column_matrices(
                [self.env.physics.rigid_pose(body, body_q) for body in self.stationary_bodies]
            )
            root = column_matrices([body_q[self.root] if self.root >= 0 else IDENTITY])[0]
            fixed[stationary] = self.device.to_device((np.linalg.inv(root) @ body_poses)[:, :3])
        self.sync_locked_joints(joint_q, target)
        return self.state(joint_q[self.coordinates])

    def update_obstacles(self, planner, obstacles):
        """Load world-frame box obstacles into an obstacle-enabled cuRobo planner."""
        if not obstacles:
            planner.clear_scene_cache()
            return
        inverse = wp.transform_inverse(self.root_pose())
        cuboids = []
        for name, dims, world_pose in obstacles:
            local = wp.transform_multiply(inverse, wp.transform(*np.split(world_pose, [3])))
            x, y, z, w = local.q
            cuboids.append(
                Cuboid(
                    name=name,
                    dims=[float(d) for d in dims],
                    pose=[
                        float(local.p[0]),
                        float(local.p[1]),
                        float(local.p[2]),
                        float(w),
                        float(x),
                        float(y),
                        float(z),
                    ],
                )
            )
        planner.update_world(Scene(cuboid=cuboids))

    def pose(self):
        """Measured world XYZ/XYZW pose of the configured tool link."""
        return self.env.body_q[self.tool]

    def state(self, q):
        return JointState.from_position(
            self.device.to_device(np.atleast_2d(q)).contiguous(), joint_names=self.names
        )

    def root_pose(self, body_q=None):
        """World pose of the chain root at the supplied or measured body poses."""
        body_q = self.env.body_q if body_q is None else body_q
        return transform(body_q[self.root]) if self.root >= 0 else wp.transform_identity()

    def local(self, poses, *, body_q=None):
        """World goals in the chain root frame as a batch of cuRobo poses."""
        inverse = wp.transform_inverse(self.root_pose(body_q))
        if len(self.tool_frames) == 1:
            positions, quaternions = [], []
            for pose in poses:
                local = wp.transform_multiply(inverse, wp.transform(*np.split(pose, [3])))
                x, y, z, w = local.q
                positions.append(list(local.p))
                quaternions.append([w, x, y, z])
            return GoalToolPose.from_poses(
                {
                    "tool": Pose(
                        position=self.device.to_device(positions),
                        quaternion=self.device.to_device(quaternions),
                    )
                }
            )
        per_frame = {}
        for link_idx, frame in enumerate(self.tool_frames):
            positions, quaternions = [], []
            for entry in poses:
                local = wp.transform_multiply(inverse, wp.transform(*np.split(entry[link_idx], [3])))
                x, y, z, w = local.q
                positions.append(list(local.p))
                quaternions.append([w, x, y, z])
            per_frame[frame] = Pose(
                position=self.device.to_device(positions), quaternion=self.device.to_device(quaternions)
            )
        return GoalToolPose.from_poses(per_frame, ordered_tool_frames=list(self.tool_frames))

    def tool_world_poses(self, positions):
        """World XYZ/XYZW tool poses for rows of this chain's joint coordinates."""
        self.sync()
        return self._tool_world_poses(self.planner, positions)

    def _tool_world_poses(self, planner, positions, *, body_q=None):
        poses = planner.compute_kinematics(self.state(positions)).tool_poses
        root = self.root_pose(body_q)
        if len(self.tool_frames) == 1:
            out = []
            for p, (w, x, y, z) in zip(
                poses.position.reshape(-1, 3).cpu().numpy(),
                poses.quaternion.reshape(-1, 4).cpu().numpy(),
                strict=True,
            ):
                world = wp.transform_multiply(root, wp.transform(wp.vec3(*p), wp.quat(x, y, z, w)))
                out.append((*world.p, *world.q))
            return np.array(out, dtype=float)
        pos_all = poses.position.reshape(-1, len(self.tool_frames), 3).cpu().numpy()
        quat_all = poses.quaternion.reshape(-1, len(self.tool_frames), 4).cpu().numpy()
        per_target = []
        for link_idx in range(len(self.tool_frames)):
            rows = []
            for p, (w, x, y, z) in zip(pos_all[:, link_idx], quat_all[:, link_idx], strict=True):
                world = wp.transform_multiply(root, wp.transform(wp.vec3(*p), wp.quat(x, y, z, w)))
                rows.append((*world.p, *world.q))
            per_target.append(np.array(rows, dtype=float))
        return tuple(per_target)

    @cached_property
    def sampled_seeds(self):
        # Reuse the same Halton configurations for each goal independently of request
        # order. The caller's seed still supplies the first starting configuration.
        lm = self.planner.ik_solver.seed_ik_solver
        lm.reset_seed()
        return lm.act_sample_gen.get_samples(lm.config.num_seeds - 1, bounded=True)

    def _ik_seeds(self, current_position, *, biased=True):
        """Build the seed batch, blending canonical posture seeds with Halton exploration."""
        batch = current_position.shape[0]
        sampled = self.sampled_seeds
        if not biased or not self._part_seeds:
            return torch.cat((current_position.unsqueeze(1), sampled.expand(batch, -1, -1)), dim=1)
        total = 1 + len(sampled)
        seeds = torch.empty(
            (batch, total, current_position.shape[-1]),
            device=current_position.device,
            dtype=current_position.dtype,
        )
        seeds[:, 0] = current_position
        seeds[:, 1:] = sampled.unsqueeze(0)
        combos = tuple(islice(product(*(range(len(rows)) for _, rows in self._part_seeds)), total))
        slot = 1
        # Pair every canonical posture seed with the current state of the remaining parts.
        for combo in combos:
            if slot >= total:
                break
            seeds[:, slot] = current_position
            for (span, rows), index in zip(self._part_seeds, combo, strict=True):
                seeds[:, slot, span] = current_position.new_tensor(rows[index])
            slot += 1
        # When combining upstream and downstream parts (e.g. torso + arm), also pair canonical
        # postures with the default downstream configuration and with diverse Halton starts.
        if len(self.parts) > 1 and slot < total:
            default = current_position.new_tensor(self._default_qpos)
            for combo in combos:
                if slot >= total:
                    break
                seeds[:, slot] = default
                for (span, rows), index in zip(self._part_seeds, combo, strict=True):
                    seeds[:, slot, span] = current_position.new_tensor(rows[index])
                slot += 1
            biased_end = slot + (total - slot) // 2
            for index, target_slot in enumerate(range(slot, biased_end)):
                combo = combos[index % len(combos)]
                for (span, rows), row_index in zip(self._part_seeds, combo, strict=True):
                    seeds[:, target_slot, span] = current_position.new_tensor(rows[row_index])
        return seeds

    def posture_cost(self, candidates, reference=None):
        """Evaluate soft posture preference and optional continuity penalty on joint rows."""
        cost = np.zeros(candidates.shape[:-1], dtype=float)
        for span, qpos, weight, bounds in self._posture_terms:
            part_q = candidates[..., span]
            if qpos is not None:
                delta = part_q - qpos
                cost += np.sum(weight * delta * delta, axis=-1)
            for coeffs, bound_weight, lower, upper in bounds:
                projection = part_q @ coeffs
                if lower is not None:
                    violation = np.maximum(0.0, lower - projection)
                    cost += bound_weight * violation * violation
                if upper is not None:
                    violation = np.maximum(0.0, projection - upper)
                    cost += bound_weight * violation * violation
        if reference is not None and self._continuity_weight > 0.0:
            delta = candidates - reference
            cost += self._continuity_weight * np.sum(delta * delta, axis=-1)
        return cost

    def _select_ik_solution(self, positions, success, pos_error, rot_error, reference):
        """Pick the lowest-posture-cost valid candidate for each problem in a batch."""
        batch, _, dof = positions.shape
        ok = np.zeros(batch, dtype=bool)
        chosen = np.zeros((batch, dof), dtype=positions.dtype)
        for row in range(batch):
            valid = np.flatnonzero(success[row])
            if not len(valid):
                continue
            candidates = positions[row, valid]
            tiebreak = 1e-3 * (
                pos_error[row, valid] / POSITION_TOLERANCE + rot_error[row, valid] / ORIENTATION_TOLERANCE
            )
            scores = self.posture_cost(candidates, reference[row]) + tiebreak
            if self.mobile:
                # Rank redundant solutions by simultaneous travel time before posture.
                # Use the translation norm so the ranking is independent of world yaw.
                travel = np.abs(candidates - reference[row])
                steps = travel / self.travel_per_step
                linear = np.linalg.norm(travel[:, :2], axis=1) / min(self.travel_per_step[:2])
                frames = np.ceil(np.maximum(linear, steps[:, 2:].max(axis=1)))
                best = valid[np.lexsort((scores, frames))[0]]
            else:
                best = valid[int(np.argmin(scores))]
            ok[row] = True
            chosen[row] = positions[row, best]
        return ok, chosen

    def _select_plan_goal(self, planner, goal, start):
        """Solve scene-checked IK candidates and pick the best posture-preferred endpoint."""
        solver = planner.ik_solver
        for biased in (True, False) if self._part_seeds else (False,):
            seeds = self._ik_seeds(start.position, biased=biased)
            if self.mobile:
                # The planar slides have no mechanical end stops. Seed them at the
                # measured location, keeping the sampled upper-body configurations.
                seeds[:, :, :3] = start.position[:, None, :3]
            result = solver.solve_pose(
                goal, current_state=start, seed_config=seeds, return_seeds=solver.config.num_seeds
            )
            positions = result.solution
            success = (result.success & self.collision_checker.validate(positions)).cpu().numpy()
            ok, chosen = self._select_ik_solution(
                positions.cpu().numpy(),
                success,
                result.position_error.cpu().numpy(),
                result.rotation_error.cpu().numpy(),
                start.position.cpu().numpy(),
            )
            if ok[0]:
                return chosen[0]
        return None

    def solve_mobile(self, poses, *, obstacles=None):
        """Jointly solve tool goals, returning a local base delta (m, m, rad) and absolute joints."""
        planner, start = self._prepare_plan(obstacles, None)
        goal = self.local((poses[0] if len(poses) == 1 else poses,))
        target = self._select_plan_goal(planner, goal, start)
        if target is None:
            return None
        delta = target[:3].astype(float) - self.env.joint_q[self.coordinates[:3]]
        delta[:2] = column_matrices([self.env.robot_base_pose()])[0, :2, :2].T @ delta[:2]
        delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
        return delta, target[3:]

    def _validate_goal(self, pose):
        if len(self.tool_frames) == 1:
            return world_goal(pose, self.part.name)
        if not isinstance(pose, (tuple, list)) or len(pose) != len(self.targets):
            return MotionFailure(
                "invalid_goal", None, f"Expected {len(self.targets)} world poses for targets {self.targets}."
            )
        validated = []
        for target, item in zip(self.targets, pose, strict=True):
            checked = world_goal(item, target)
            if isinstance(checked, MotionFailure):
                return checked
            validated.append(checked)
        return tuple(validated)

    def solve(self, pose, seed=None, *, use_posture=True) -> MotionResult:
        """Joint coordinates near the seed at the world goal, or a diagnostic reason."""
        pose = self._validate_goal(pose)
        if isinstance(pose, MotionFailure):
            return MotionResult(reason=pose)
        if seed is not None:
            seed = finite_vector(seed, len(self.coordinates))
            if seed is None:
                return MotionResult(
                    reason=MotionFailure(
                        "invalid_goal",
                        self.part.name if len(self.targets) == 1 else None,
                        f"Expected {len(self.coordinates)} finite seed coordinates.",
                    )
                )
        return self.solve_many((pose,), seed, use_posture=use_posture)[0]

    def solve_many(self, poses, seed=None, *, use_posture=True) -> list[MotionResult]:
        """Solve validated world poses in input order against one measured robot state."""
        start = self.sync()
        if seed is not None:
            start = self.state(seed)
        elif self.env.task.robot.controller is not None:
            start = self.state(self.env.physics.applied_qpos[self.command_coordinates])
        solver = self.planner.ik_solver
        posture_active = use_posture and self.has_posture
        answers = []
        for offset in range(0, len(poses), IK_BATCH_SIZE):
            batch_poses = poses[offset : offset + IK_BATCH_SIZE]
            goal = self.local(batch_poses)
            current = JointState.from_position(
                start.position.repeat(goal.batch_size, 1), joint_names=self.names
            )
            seeds = self._ik_seeds(current.position, biased=posture_active)
            return_seeds = solver.config.num_seeds if posture_active else 1
            result = solver.solve_pose(
                goal, current_state=current, seed_config=seeds, return_seeds=return_seeds
            )
            positions = result.solution
            success = (result.success & self.collision_checker.validate(positions)).cpu().numpy()
            reasons = None
            if posture_active:
                ok, rows = self._select_ik_solution(
                    positions.cpu().numpy(),
                    success,
                    result.position_error.cpu().numpy(),
                    result.rotation_error.cpu().numpy(),
                    current.position.cpu().numpy(),
                )
                # Preserve the full Halton solution space and avoid cuRobo's multi-seed early-exit
                # shortcut across batch rows by retrying any failed row individually with full Halton seeds.
                if not ok.all() and (goal.batch_size > 1 or self._part_seeds):
                    reasons = [None] * len(batch_poses)
                    for row in np.flatnonzero(~ok):
                        single_goal = self.local((batch_poses[row],))
                        single_current = JointState.from_position(start.position, joint_names=self.names)
                        single_result = solver.solve_pose(
                            single_goal,
                            current_state=single_current,
                            seed_config=self._ik_seeds(single_current.position, biased=False),
                            return_seeds=return_seeds,
                        )
                        single_positions = single_result.solution
                        single_success = (
                            (single_result.success & self.collision_checker.validate(single_positions))
                            .cpu()
                            .numpy()
                        )
                        single_ok, single_rows = self._select_ik_solution(
                            single_positions.cpu().numpy(),
                            single_success,
                            single_result.position_error.cpu().numpy(),
                            single_result.rotation_error.cpu().numpy(),
                            single_current.position.cpu().numpy(),
                        )
                        if single_ok[0]:
                            ok[row] = True
                            rows[row] = single_rows[0]
                        else:
                            # Score failure immediately while metrics_rollout still holds single_goal.
                            reasons[row] = self.ik_failures(
                                single_goal, single_result, np.array([True], dtype=bool)
                            )[0]
            else:
                ok = success[:, 0]
                rows = positions[:, 0].cpu().numpy()
            if reasons is None and not ok.all():
                reasons = self.ik_failures(goal, result, ~ok)
            answers.extend(
                MotionResult(q) if valid else MotionResult(reason=reasons[row])
                for row, (valid, q) in enumerate(zip(ok, rows, strict=True))
            )
        return answers

    def ik_failures(self, goal, result, failed):
        """Score existing optimized seeds when cuRobo's top-one result has failed."""
        solver = self.planner.ik_solver
        seeds = result.optimized_seeds
        batch, count, dof = seeds.shape
        # cuRobo keeps a padded goal registry. Reuse its metrics rollout on the final
        # configurations without running LM or the optimizer again. Its top-one
        # selector adds 1e16 to every unsuccessful seed, losing their pose ranking.
        padding = solver.config.max_batch_size - batch
        padded = torch.cat((seeds, seeds[:1].expand(padding, -1, -1))) if padding else seeds
        metrics = solver.metrics_rollout.compute_metrics_from_action(padded.reshape(-1, 1, dof).contiguous())
        convergence = metrics.convergence
        position_error = convergence.values[convergence.names.index("tool_pose_position_tolerance")]
        rotation_error = convergence.values[convergence.names.index("tool_pose_orientation_tolerance")]
        position_error = position_error.reshape(-1, count, len(self.tool_frames))[:batch].amax(dim=-1)
        rotation_error = rotation_error.reshape(-1, count, len(self.tool_frames))[:batch].amax(dim=-1)
        errors = torch.stack((position_error, rotation_error), dim=-1).cpu().numpy()
        joints = seeds.cpu().numpy()
        out = [None] * batch
        for row in np.flatnonzero(failed):
            position, rotation = errors[row].T
            within_limits = ((joints[row] >= self.lower) & (joints[row] <= self.upper)).all(axis=-1)
            rank = (
                solver.config.position_rank_weight * position
                + solver.config.orientation_rank_weight * rotation
            )
            ordered = np.argsort(rank, kind="stable")
            converged = (
                within_limits
                & (position < solver.config.position_tolerance)
                & (rotation < solver.config.orientation_tolerance)
            )
            for seed in ordered[converged[ordered]]:
                spheres = metrics.state.robot_spheres[row * count + seed, 0]
                if collisions := self.collisions(spheres):
                    out[row] = MotionFailure(
                        "self_collision",
                        self.part.name,
                        "A converged IK posture self-collides.",
                        collisions=collisions,
                    )
                    break
            else:
                finite = np.isfinite(rank)
                candidates = ordered[(finite & within_limits)[ordered]]
                if not len(candidates):
                    candidates = ordered[finite[ordered]]
                if len(candidates):
                    best = int(candidates[0])
                    if len(self.tool_frames) == 1:
                        achieved = metrics.state.tool_poses.quaternion[row * count + best, 0, 0].cpu().numpy()
                        reached = metrics.state.tool_poses.position[row * count + best, 0, 0].cpu().numpy()
                        target = goal.quaternion[row, 0, 0, 0].cpu().numpy()
                        w, x, y, z = achieved
                        world = wp.transform_multiply(
                            self.root_pose(), wp.transform(wp.vec3(*reached), wp.quat(x, y, z, w))
                        )
                        out[row] = MotionFailure(
                            "unreachable",
                            self.part.name,
                            "No IK attempt converged within the joint limits.",
                            float(position[best]),
                            quat_angle(achieved, target),
                            reached_pose=tuple(float(v) for v in (*world.p, *world.q)),
                        )
                    else:
                        angle = max(
                            quat_angle(
                                metrics.state.tool_poses.quaternion[row * count + best, 0, link_idx]
                                .cpu()
                                .numpy(),
                                goal.quaternion[row, 0, link_idx, 0].cpu().numpy(),
                            )
                            for link_idx in range(len(self.tool_frames))
                        )
                        out[row] = MotionFailure(
                            "unreachable",
                            None,
                            "No coupled multi-target IK attempt converged within the joint limits.",
                            float(position[best]),
                            angle,
                        )
                else:
                    out[row] = MotionFailure(
                        "unreachable",
                        self.part.name,
                        "No IK attempt returned finite pose errors.",
                    )
        return out

    @cached_property
    def collision_topology(self):
        model = self.collision_checker.kinematics
        config = model.get_self_collision_config()
        indices = model.kinematics_config.link_name_to_idx_map
        labels = [None] * len(indices)
        for name, label in self.link_names:
            if name in indices:
                labels[indices[name]] = label
        sphere_links = model.kinematics_config.link_sphere_idx_map.cpu().numpy()
        return config.collision_pairs.cpu().numpy(), config.sphere_padding.cpu().numpy(), sphere_links, labels

    def collisions(self, spheres):
        """Recover named link pairs from the same enabled sphere pairs cuRobo checks."""
        pairs, padding, sphere_links, labels = self.collision_topology
        spheres = spheres.detach().cpu().numpy().reshape(-1, 4)
        left, right = pairs.T
        radii = spheres[:, 3]
        distance = np.linalg.norm(spheres[left, :3] - spheres[right, :3], axis=-1)
        penetration = radii[left] + radii[right] + padding[left] + padding[right] - distance
        positive = (penetration > 0) & (radii[left] >= 0) & (radii[right] >= 0)
        links = np.sort(sphere_links[pairs[positive]], axis=1)
        unique, inverse = np.unique(links, axis=0, return_inverse=True)
        depths = np.zeros(len(unique))
        np.maximum.at(depths, inverse, penetration[positive])
        return tuple(
            LinkCollision(tuple(sorted((labels[a], labels[b]))), float(depth))
            for (a, b), depth in zip(unique, depths, strict=True)
        )

    def gripper_stroke(self, gripper, closure):
        """Sample a stroke at the control rate from the measured finger positions."""
        current = self.env.joint_q
        binding = self.env.binding(gripper.name)
        coordinates, dofs = list(binding.coordinates), list(binding.dofs)
        targets = gripper.target(1 - closure)
        physics = self.env.physics
        lower = physics.model.joint_limit_lower.numpy()[dofs]
        upper = physics.model.joint_limit_upper.numpy()[dofs]
        # Compare authored targets in the same precision as the Newton model limits.
        model_targets = targets.astype(lower.dtype, copy=False)
        if np.any(model_targets < lower) or np.any(model_targets > upper):
            return MotionFailure("invalid_goal", self.part.name, "Gripper closure exceeds the joint limits.")
        travel = np.abs(targets - current[coordinates])
        stride = physics.model.joint_velocity_limit.numpy()[dofs] * physics.control_dt
        moving = travel > 0
        if np.any(stride[moving] <= 0):
            return MotionFailure(
                "invalid_goal", self.part.name, "Gripper closure requires a joint that cannot move."
            )
        count = 1 + int(np.ceil(np.max(travel[moving] / stride[moving], initial=0)))
        return np.linspace(current[coordinates], targets, max(2, count))

    def gripper_failures(self, gripper, closure, arm_positions):
        """Return the first blocked sample's reason for each checked gripper stroke."""
        self.sync()
        arm = self.part.name
        current = self.env.joint_q
        coordinates = list(self.env.binding(gripper.name).coordinates)
        samples = self.gripper_stroke(gripper, closure)
        if isinstance(samples, MotionFailure):
            return [samples] * len(arm_positions)
        result = []
        positions = current.copy()
        try:
            for offset in range(0, len(arm_positions), IK_BATCH_SIZE):
                q = self.state(arm_positions[offset : offset + IK_BATCH_SIZE]).position[:, None, :]
                clear = torch.ones_like(q[:, :, 0], dtype=torch.bool)
                checks = []
                for sample in samples:
                    positions[coordinates] = sample
                    self.sync_locked_joints(positions)
                    check = self.collision_checker.validate(q)
                    checks.append(check)
                    clear &= check
                    if not clear.any().item():
                        break
                clear = clear[:, 0].cpu().numpy()
                reasons = [None] * len(q)
                if not clear.all():
                    first = (~torch.cat(checks, dim=1)).to(torch.int32).argmax(dim=1).tolist()
                    for row in np.flatnonzero(~clear):
                        positions[coordinates] = samples[first[row]]
                        self.sync_locked_joints(positions)
                        spheres = self.collision_checker.get_kinematics(q[row : row + 1]).robot_spheres
                        collisions = self.collisions(spheres)
                        reasons[row] = (
                            MotionFailure(
                                "gripper_collision",
                                arm,
                                "The gripper stroke self-collides.",
                                collisions=collisions,
                            )
                            if collisions
                            else MotionFailure(
                                "invalid_goal", arm, "The stroke posture exceeds the joint limits."
                            )
                        )
                result.extend(reasons)
        finally:
            self.sync_locked_joints(current)
        return result

    def _plan_result(self, result, start, *, obstacles=None, privileged_scene=None, speed_scale=1.0):
        trajectory = result.get_interpolated_plan() if result is not None and result.success.any() else None
        if trajectory is not None and trajectory.position.numel():
            positions = trajectory.position.reshape(-1, *trajectory.position.shape[-2:])[0]
            array = positions[:, [trajectory.joint_names.index(n) for n in self.names]].cpu().numpy()
            return MotionResult(scale_trajectory(array, speed_scale))
        if privileged_scene is not None:
            return MotionResult(
                reason=MotionFailure(
                    "plan_failed", self.part.name, "No collision-free scene trajectory found."
                )
            )
        spheres = self.collision_checker.get_kinematics(start.position[:, None, :]).robot_spheres
        collisions = self.collisions(spheres)
        if not collisions and result is not None:
            for metrics in (result.interpolated_metrics, result.metrics):
                if metrics is None or metrics.state is None or metrics.state.robot_spheres is None:
                    continue
                spheres = metrics.state.robot_spheres
                cost = self.collision_checker.get_self_collision(spheres)
                if cost.max() > 0:
                    index = cost.reshape(*spheres.shape[:2], -1).sum(-1).argmax().item()
                    collisions = self.collisions(spheres.flatten(0, 1)[index])
                    break
        message = (
            "No collision-free trajectory found with the supplied obstacles."
            if obstacles
            else "No self-collision-free trajectory found."
        )
        return MotionResult(
            reason=MotionFailure("plan_failed", self.part.name, message, collisions=collisions)
        )

    def plan(
        self,
        pose,
        *,
        obstacles=None,
        speed_scale=1.0,
        privileged_scene: SceneCollisionOptions | None = None,
        planning_start: PlanningStart | None = None,
        path_constraint: ToolPathConstraint | None = None,
        use_posture=True,
    ):
        """Plan to a world pose (or ordered tuple of world poses for multi-target chains)."""
        pose = self._validate_goal(pose)
        if isinstance(pose, MotionFailure):
            return MotionResult(reason=pose)
        if path_constraint is not None and len(self.tool_frames) > 1:
            return MotionResult(
                reason=MotionFailure(
                    "invalid_goal", None, "Path constraints apply only to single-target chains."
                )
            )
        if type(speed_scale) is bool or not (
            isinstance(speed_scale, (int, float)) and np.isfinite(speed_scale) and 0 < speed_scale <= 1
        ):
            return MotionResult(
                reason=MotionFailure("invalid_goal", self.part.name, "speed_scale must be in (0, 1].")
            )
        if privileged_scene is not None and (failure := self._scene_options_failure(privileged_scene)):
            return MotionResult(reason=failure)
        if path_constraint is not None and privileged_scene is None:
            return MotionResult(
                reason=MotionFailure(
                    "invalid_goal", self.part.name, "Path constraints require privileged scene planning."
                )
            )
        if planning_start is not None and privileged_scene is None:
            return MotionResult(
                reason=MotionFailure(
                    "invalid_goal", self.part.name, "A predicted start requires scene planning."
                )
            )
        body_q = None if planning_start is None else planning_start.body_q
        initial = None
        if path_constraint is not None:
            initial = self.pose() if body_q is None else body_q[self.tool]
        if path_constraint is not None and path_constraint.hold_orientation:
            error = quat_angle(initial[3:], pose[3:])
            tolerance = path_constraint.orientation_tolerance_rad or ORIENTATION_TOLERANCE
            if error > tolerance:
                return MotionResult(
                    reason=MotionFailure(
                        "path_constraint",
                        self.part.name,
                        "Target orientation differs from the start. Omit it to hold the start orientation.",
                        orientation_error_rad=error,
                    )
                )
            pose = np.r_[pose[:3], initial[3:]]

        planner, start = self._prepare_plan(obstacles, privileged_scene, planning_start=planning_start)
        goal = self.local((pose,), body_q=body_q)
        if path_constraint is not None:
            result = self._plan_with_path_constraint(
                planner, goal, start, initial, pose, path_constraint, body_q
            )
            motion = self._plan_result(
                result,
                start,
                obstacles=obstacles,
                privileged_scene=privileged_scene,
                speed_scale=float(speed_scale),
            )
        elif (
            use_posture
            and self.has_posture
            and (target := self._select_plan_goal(planner, goal, start)) is not None
        ):
            result = planner.plan_cspace(self.state(target), start)
            motion = self._plan_result(
                result,
                start,
                obstacles=obstacles,
                privileged_scene=privileged_scene,
                speed_scale=float(speed_scale),
            )
            if motion.reason is not None:
                result = planner.plan_pose(goal, start)
                motion = self._plan_result(
                    result,
                    start,
                    obstacles=obstacles,
                    privileged_scene=privileged_scene,
                    speed_scale=float(speed_scale),
                )
        else:
            result = planner.plan_pose(goal, start)
            motion = self._plan_result(
                result,
                start,
                obstacles=obstacles,
                privileged_scene=privileged_scene,
                speed_scale=float(speed_scale),
            )
        if path_constraint is None:
            return motion
        if motion.reason is not None:
            return MotionResult(
                reason=replace(
                    motion.reason,
                    message="No trajectory found with the path constraint and collision checks.",
                )
            )
        if path_constraint.position_tolerance_m is None and path_constraint.orientation_tolerance_rad is None:
            return motion
        poses = self._tool_world_poses(planner, motion.joint_positions, body_q=body_q)
        failure = self._path_constraint_failure(poses, initial, pose, path_constraint)
        return motion if failure is None else MotionResult(reason=failure)

    def _plan_with_path_constraint(self, planner, goal, start, initial, target, constraint, body_q):
        defaults = self._default_tool_pose_criteria()
        fixed_axes = defaults.terminal_rotation_projector
        position = defaults.path_position_projector
        if constraint.linear:
            delta = target[:3].astype(float) - initial[:3]
            length = np.linalg.norm(delta)
            if length == 0:
                position = fixed_axes
            else:
                root_rotation = Rotation.from_quat(np.asarray(self.root_pose(body_q).q))
                direction = root_rotation.inv().apply(delta / length)
                position = ToolPoseCriteria.linear_motion(
                    direction=direction, device_cfg=self.device
                ).path_position_projector
        criteria = replace(
            defaults,
            path_position_projector=position,
            path_rotation_projector=fixed_axes
            if constraint.hold_orientation
            else defaults.path_rotation_projector,
        )
        # The cached planner serves later segments, including unconstrained ones.
        try:
            planner.trajopt_solver.update_tool_pose_criteria({"tool": criteria})
            return planner.plan_pose(goal, start)
        finally:
            planner.trajopt_solver.update_tool_pose_criteria({"tool": defaults})

    def _path_constraint_failure(self, poses, initial, target, constraint):
        if not np.isfinite(poses).all():
            return MotionFailure("path_constraint", self.part.name, "Planned tool poses are non-finite.")
        position_tolerance = constraint.position_tolerance_m
        orientation_tolerance = constraint.orientation_tolerance_rad
        position_error = None
        rotation_error = None
        violated = []
        if position_tolerance is not None:
            along = target[:3].astype(float) - initial[:3]
            offsets = poses[:, :3] - initial[:3]
            length_squared = float(along @ along)
            if length_squared > 0:
                fractions = np.clip((offsets @ along) / length_squared, 0, 1)
                offsets -= fractions[:, None] * along
            position_error = float(np.linalg.norm(offsets, axis=1).max())
            if position_error > position_tolerance:
                violated.append(f"line deviation {position_error:.4g} m exceeds {position_tolerance:.4g} m")
        if orientation_tolerance is not None:
            rotation_error = max(quat_angle(pose[3:], initial[3:]) for pose in poses)
            if rotation_error > orientation_tolerance:
                violated.append(
                    f"orientation deviation {rotation_error:.4g} rad exceeds {orientation_tolerance:.4g} rad"
                )
        if violated:
            return MotionFailure(
                "path_constraint", self.part.name, ", ".join(violated), position_error, rotation_error
            )
        return None

    def plan_joints(
        self,
        target,
        *,
        obstacles=None,
        speed_scale=1.0,
        privileged_scene: SceneCollisionOptions | None = None,
    ):
        """Plan to a joint posture. Only trusted session code may supply privileged_scene."""
        arm = self.part.name
        q = finite_vector(target, len(self.coordinates))
        if q is None:
            return MotionResult(
                reason=MotionFailure(
                    "invalid_goal", arm, f"Expected {len(self.coordinates)} finite joint positions."
                )
            )
        q = q.astype(float)
        if np.any(q < self.lower) or np.any(q > self.upper):
            return MotionResult(
                reason=MotionFailure("invalid_goal", arm, "Target joint positions exceed joint limits.")
            )
        if type(speed_scale) is bool or not (
            isinstance(speed_scale, (int, float)) and np.isfinite(speed_scale) and 0 < speed_scale <= 1
        ):
            return MotionResult(reason=MotionFailure("invalid_goal", arm, "speed_scale must be in (0, 1]."))
        if privileged_scene is not None and (failure := self._scene_options_failure(privileged_scene)):
            return MotionResult(reason=failure)
        planner, start = self._prepare_plan(obstacles, privileged_scene)
        result = planner.plan_cspace(self.state(q), start)
        return self._plan_result(
            result,
            start,
            obstacles=obstacles,
            privileged_scene=privileged_scene,
            speed_scale=float(speed_scale),
        )

    @cached_property
    def moving_sphere_pairs(self):
        """Sphere pairs enabled by this chain's planner, in rigid body coordinates."""
        bodies, centers, radii = zip(*self.body_spheres, strict=True)
        ignored = self.robot_config["robot_cfg"]["kinematics"]["self_collision_ignore"]
        spans = np.split(np.arange(sum(map(len, centers))), np.cumsum(list(map(len, centers)))[:-1])
        link_pairs, left, right = [], [], []
        for index, body in enumerate(bodies):
            for other in range(index + 1, len(bodies)):
                if f"b{bodies[other]}" in ignored[f"b{body}"]:
                    continue
                a, b = spans[index], spans[other]
                left.append(np.repeat(a, len(b)))
                right.append(np.tile(b, len(a)))
                link_pairs.append((body, bodies[other]))
        return (
            bodies,
            np.repeat(np.arange(len(bodies)), list(map(len, centers))),
            np.concatenate(centers),
            np.concatenate(radii),
            link_pairs,
            left,
            right,
        )


def simultaneous_collisions(env, arms, strokes, *, obstacles=(), moving_base=False):
    """Check complete commanded postures using existing robot sphere models and Newton FK."""
    model = env.physics.model
    updates = [(planner.coordinates, rows) for planner, rows in arms]
    updates.extend((coordinates, samples) for coordinates, samples in strokes)
    starts = model.joint_q_start.numpy()
    moving = (np.diff(starts) > 0) & np.isin(
        starts[:-1], [coord for coordinates, _ in updates for coord in coordinates]
    )
    for child, parent in enumerate(model.joint_ancestor.numpy()):
        if parent >= 0:
            moving[child] |= moving[parent]
    mask = wp.array(moving, dtype=wp.bool, device=model.device)
    state = SimpleNamespace(
        body_q=wp.array(env.body_q, dtype=wp.transform, device=model.device),
        body_qd=wp.zeros(model.body_count, dtype=wp.spatial_vector, device=model.device),
    )
    q = wp.empty(model.joint_coord_count, dtype=wp.float32, device=model.device)
    qd = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    fixed = column_matrices([env.rigid_pose(i) for i in range(model.body_count, len(env.rigid_labels))])
    boxes = tuple(
        (
            name,
            np.asarray(dims, dtype=float) * 0.5,
            Rotation.from_quat(pose[3:]).as_matrix(),
            np.asarray(pose[:3], dtype=float),
        )
        for name, dims, pose in (obstacles or ())
    )
    coordinates = env.joint_q.copy()
    depths = {}
    for frame in range(len(arms[0][1])):
        for indices, rows in updates:
            coordinates[indices] = rows[frame]
        q.assign(coordinates.astype(np.float32, copy=False))
        newton.eval_fk(model, q, qd, state, joint_mask=mask)
        transforms = np.concatenate((column_matrices(state.body_q.numpy()), fixed))
        for planner, _ in arms:
            bodies, sphere_bodies, local, radii, links, left, right = planner.moving_sphere_pairs
            poses = transforms[list(bodies)][sphere_bodies]
            centers = np.einsum("nij,nj->ni", poses[:, :3, :3], local) + poses[:, :3, 3]
            for (a, b), i, j in zip(links, left, right, strict=True):
                delta = centers[i] - centers[j]
                gap = radii[i] + radii[j]
                overlap = np.einsum("ij,ij->i", delta, delta) < gap**2
                if overlap.any():
                    penetration = np.max(gap[overlap] - np.linalg.norm(delta[overlap], axis=1))
                    pair = tuple(sorted((env.rigid_labels[a], env.rigid_labels[b])))
                    depths[pair] = max(depths.get(pair, 0.0), float(penetration))
            if boxes:
                active = np.array([moving_base or planner.link_offsets[b] is not None for b in bodies])
                sphere_active = active[sphere_bodies]
                if sphere_active.any():
                    active_centers = centers[sphere_active]
                    active_radii = radii[sphere_active]
                    active_bodies = np.asarray(bodies)[sphere_bodies[sphere_active]]
                    for box_name, half, rot, pos in boxes:
                        rel = (active_centers - pos) @ rot
                        dist = np.linalg.norm(rel - np.clip(rel, -half, half), axis=1)
                        pen = active_radii - dist
                        for idx in np.flatnonzero(pen > 0):
                            pair = tuple(sorted((env.rigid_labels[int(active_bodies[idx])], box_name)))
                            depths[pair] = max(depths.get(pair, 0.0), float(pen[idx]))
    return tuple(LinkCollision(pair, depth) for pair, depth in sorted(depths.items()))


def collision_geometry(env):
    """Cache Newton collision geometry for all chains sharing the same loaded physics scene."""
    physics = env.physics
    if physics not in _SCENES:
        _SCENES[physics] = build_collision_geometry(env)
    return _SCENES[physics]


def cover_link_surface(vertices, faces, centers, radii, cover_radius):
    """Cover triangles missed by the robot's inscribed sphere fit.

    Every triangle is assigned to a sphere containing its three vertices. A
    sphere is convex, so this covers the complete triangle, including between
    vertices. Subdivision lets separate spheres follow a broad flat face.
    """
    vertices, faces = trimesh.remesh.subdivide_to_size(vertices, faces, max_edge=cover_radius)
    missing = []
    for triangles in np.array_split(vertices[faces], 1 + len(faces) // 1024):
        distance = np.linalg.norm(triangles[:, :, None, :] - centers, axis=-1)
        covered = (distance.max(axis=1) <= radii).any(axis=1)
        missing.append(triangles[~covered])
    triangles = np.concatenate(missing)
    if not len(triangles):
        return np.empty((0, 4))
    spheres, groups = [], [triangles]
    while groups:
        group = groups.pop()
        points = group.reshape(-1, 3)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = np.linalg.norm(points - center, axis=-1).max()
        if radius <= cover_radius or len(group) == 1:
            spheres.append((*center, radius))
        else:
            midpoints = group.mean(axis=1)
            axis = np.ptp(midpoints, axis=0).argmax()
            order = np.argsort(midpoints[:, axis], kind="stable")
            middle = len(order) // 2
            groups.extend((group[order[:middle]], group[order[middle:]]))
    return np.asarray(spheres)


def shape_triangles(model, index, kind, scale):
    """Return the Newton collider tessellation in shape coordinates."""
    kind = newton.GeoType.MESH if kind == newton.GeoType.CONVEX_MESH else newton.GeoType(int(kind))
    mesh = shape_mesh(model, index, kind, wp.vec3(*scale))
    return mesh.vertices, np.reshape(mesh.indices, (-1, 3))


def mesh_collider(name, frame, owner, vertices, faces):
    """Build a mesh collider in its Newton rigid frame."""
    mesh = Mesh(name=name, vertices=vertices, faces=faces)
    bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
    return Collider(frame, owner, mesh, IDENTITY, bounds)


def curobo_pose(pose):
    """Convert a Warp transform to CuRobo XYZ/WXYZ order."""
    x, y, z, w = pose.q
    return (*pose.p, w, x, y, z)


def world_pose(env, collider, body_q=None):
    frame = (
        transform(env.physics.rigid_pose(collider.frame, env.body_q if body_q is None else body_q))
        if collider.frame >= 0
        else wp.transform_identity()
    )
    return wp.transform_multiply(frame, transform(collider.pose))


def frame_poses(env, colliders, inverse, body_q=None):
    return tuple(curobo_pose(wp.transform_multiply(inverse, world_pose(env, c, body_q))) for c in colliders)


def build_collision_geometry(env):
    physics = env.physics
    model = physics.model
    types, poses, scales = model.shape_type.numpy(), model.shape_transform.numpy(), model.shape_scale.numpy()
    frames = physics.shape_frames
    collides = model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0
    mask = collides & ~np.isin(frames, physics.robot_bodies)
    owners = np.full(model.shape_count, None, dtype=object)
    for owner, _, _, shapes in physics.objects:
        owners[list(shapes)] = owner
    for mechanism in env.task.room_behaviors:
        owners[np.isin(frames, env.rigid_links(mechanism.name))] = mechanism.name
    colliders, triangles = [], []
    for i in np.flatnonzero(mask):
        frame, owner = int(frames[i]), owners[i]
        pose = transform(poses[i])
        if frame >= model.body_count:
            inverse = wp.transform_inverse(transform(env.rigid_pose(frame)))
            pose = wp.transform_multiply(inverse, pose)
        if types[i] == newton.GeoType.BOX:
            extent = scales[i]
            box = Cuboid(name=f"shape:{i}", pose=list(curobo_pose(pose)), dims=(extent * 2).tolist())
            colliders.append(Collider(frame, owner, box, tuple(pose), np.stack((-extent, extent))))
        else:
            vertices, faces = shape_triangles(model, i, types[i], scales[i])
            triangles.append(((frame, owner or ""), transform_points(pose, vertices), faces))

    # The world-attached room pieces share one BVH. A moving link has its own
    # mesh, so an articulated door can move without rebuilding its triangles.
    key = itemgetter(0)
    groups = groupby(sorted(triangles, key=key), key=key)
    for index, ((frame, owner), parts) in enumerate(groups):
        _, vertices, faces = zip(*parts, strict=True)
        points, indices = trimesh.util.append_faces(vertices, faces)
        colliders.append(mesh_collider(f"mesh:{index}", frame, owner or None, points, indices))
    return tuple(colliders)


def _endpoint_penetration(chain, planner, joints, hits, options):
    """Measure potential finger contacts on the real collision shapes at a discrete IK pose."""
    params = planner.kinematics.kinematics_config
    links = params.link_name_to_idx_map
    digits = [
        links[name]
        for body in chain.finger_bodies
        for name in (f"b{body}", f"scene_b{body}")
        if name in links
    ]
    finger_spheres = torch.isin(params.link_sphere_idx_map, params.link_sphere_idx_map.new_tensor(digits))
    finger_hit = ((hits > 0) & finger_spheres).reshape(len(joints), -1).any(dim=1).cpu().numpy()
    other_hits = torch.where(finger_spheres, 0, hits)
    depth = other_hits.reshape(len(joints), -1).amax(dim=1).cpu().numpy()
    sample = np.flatnonzero(finger_hit & (depth <= 0))
    if len(sample):
        _measure_finger_depth(chain, joints, options, sample, depth)
    return depth


def _measure_finger_depth(chain, joints, options, sample, depth):
    env = chain.env
    query = chain.rigid_collision_query
    excluded = frozenset((*options.exclude_objects, *options.held_objects))
    excluded_bodies = tuple(body for name in excluded for body in env.rigid_links(name))
    for index in sample:
        poses = query.poses(((chain.coordinates, joints[index].cpu().numpy()),))
        reading = query.contacts(poses)
        finger_contact = np.isin(reading.bodies, chain.finger_bodies).any(axis=1)
        included = ~np.isin(reading.bodies, excluded_bodies).any(axis=1)
        depth[index] = -reading.gap_m[finger_contact & included].min(initial=0)
