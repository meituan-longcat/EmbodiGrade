"""Ground-truth world queries shared by scoring and privileged solver sessions."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import newton
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial import ConvexHull

from sim.physics.contacts import Link, contact_records
from sim.physics.snapshot import PhysicsSnapshot
from sim.physics.usd import reference_stage
from sim.robots.kinematics import body_meshes
from sim.utils import get
from sim.utils.geometry import (
    IDENTITY,
    OrientedBox,
    Surface,
    collision_mesh,
    inverse_transform_points,
    quat_angle,
    quat_matrix,
    rotate_vectors,
    transform_points,
    unit,
)


@dataclass(frozen=True)
class JointState:
    name: str
    path: str | None
    kind: str
    position: np.ndarray
    velocity: np.ndarray
    lower_limit: np.ndarray
    upper_limit: np.ndarray
    coordinate_units: tuple[str, ...]
    dof_units: tuple[str, ...]


@dataclass(frozen=True)
class LinkState:
    id: int
    name: str
    pose: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    mass_kg: float
    center_of_mass: np.ndarray


@dataclass(frozen=True)
class ObjectState:
    name: str
    asset: str
    kind: str
    fixed: bool
    collision: bool
    pose: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray | None
    aabb: tuple[np.ndarray, np.ndarray] | None
    obb: OrientedBox | None
    mass_kg: float | None
    center_of_mass: np.ndarray | None
    links: tuple[LinkState, ...]
    joints: tuple[JointState, ...]
    behavior: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class ParticleSummary:
    name: str
    kind: str
    count: int
    active_count: int
    initial_volume_m3: float | None
    active_volume_m3: float | None
    center: np.ndarray | None
    mean_velocity: np.ndarray | None
    aabb: tuple[np.ndarray, np.ndarray] | None


@dataclass(frozen=True)
class SceneState:
    frame: int
    sim_time_s: float
    objects: tuple[ObjectState, ...]
    particles: tuple[ParticleSummary, ...]


@dataclass(frozen=True)
class Contact:
    first: str
    second: str
    first_id: int
    second_id: int
    normal_force_n: float
    normal_force_on_first_n: np.ndarray
    friction_on_first_n: np.ndarray


@dataclass(frozen=True)
class FingerState:
    link: str
    body_id: int
    position: np.ndarray


@dataclass(frozen=True)
class ArmState:
    name: str
    tool_pose: np.ndarray
    tool_velocity: np.ndarray
    fingers: tuple[FingerState, ...]


@dataclass(frozen=True)
class RobotState:
    base_pose: np.ndarray
    base_velocity: np.ndarray
    joints: tuple[JointState, ...]
    arms: tuple[ArmState, ...]


@dataclass(frozen=True)
class CollisionMesh:
    body_id: int
    body: str
    pose: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class SnapshotInfo:
    name: str
    frame: int
    sim_time_s: float


@dataclass(frozen=True)
class _Snapshot:
    info: SnapshotInfo
    physics: PhysicsSnapshot
    score: object
    action: np.ndarray | None


class _PrivilegedSession:
    """Created by Env only with explicit opt-in. All queries read the current control frame."""

    def __init__(self, env):
        self._env = env
        self._snapshots: dict[str, _Snapshot] = {}

    def scene(self, names=None):
        """Object and particle state in world coordinates using metres, seconds and kilograms."""
        env = self._active_env()
        task, physics = env.task, env.physics
        objects = task.all_objects if names is None else tuple(task.object(name) for name in names)
        dynamics = _JointMeasurements(env)
        liquids = {liquid.name for liquid in task.liquids}
        particles = (
            *(
                _particle_summary(env, name, "liquid" if name in liquids else "mpm_group")
                for name, _ in physics.particle_groups
            ),
            *(_particle_summary(env, name, "rigid_group") for name, _ in task.rigid_groups),
            *(_particle_summary(env, name, "cloth") for name, _ in physics.cloths),
        )
        return SceneState(
            physics.frame,
            physics.sim_time,
            tuple(_object_state(env, obj, dynamics) for obj in objects),
            particles,
        )

    def contacts(self):
        """Rigid contact rows, including finger links, with world-space forces in newtons."""
        env = self._active_env()
        first, second, normals, friction = contact_records(env)
        return tuple(
            Contact(_label(env, a), _label(env, b), int(a), int(b), float(load), normal, fric)
            for a, b, load, normal, fric in zip(
                first, second, np.linalg.norm(normals, axis=1), normals, friction, strict=True
            )
        )

    def robot(self):
        """Unnoised joint state, world tool frames and configured fingertip link origins."""
        env = self._active_env()
        physics = env.physics
        dynamics = _JointMeasurements(env)
        children = set(physics.robot_bodies)
        return RobotState(
            env.robot_base_pose().copy(),
            physics.base_velocity().copy(),
            tuple(
                dynamics.state(index)
                for index, child in enumerate(physics.model.joint_child.numpy())
                if child in children and dynamics.has_coordinates(index)
            ),
            tuple(
                ArmState(
                    part.name,
                    env.eef_pose(part.name).copy(),
                    env.eef_velocity(part.name).copy(),
                    tuple(
                        FingerState(name, body, env.rigid_pose(body)[:3].copy())
                        for name in env.fingers(part.name)
                        for body in (env.link_body(part.name, name),)
                    ),
                )
                for part in env.task.robot.parts
                if part.kind == "arm"
            ),
        )

    def collision_meshes(self, body_ids=None):
        """Collision triangles in body-local metres with each body's world XYZ + XYZW pose."""
        env = self._active_env()
        return tuple(
            CollisionMesh(
                body,
                _label(env, body),
                IDENTITY.copy() if body == -1 else env.rigid_pose(body).copy(),
                vertices,
                faces,
            )
            for body, vertices, faces in body_meshes(env, include_bodies=body_ids)
        )

    def score(self):
        """Current scoring result and condition parameters, without evaluating any predicate."""
        env = self._active_env()
        return env.term.inspect() if env.term is not None else None

    def save_snapshot(self, name):
        """Save a named control-frame checkpoint, replacing an existing checkpoint of the same name."""
        env = self._active_env()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A snapshot requires a nonempty name")
        info = SnapshotInfo(name, env.physics.frame, env.physics.sim_time)
        self._snapshots[name] = _Snapshot(
            info,
            PhysicsSnapshot.capture(env.physics),
            env.term.clone() if env.term is not None else None,
            None if env.previous_action is None else env.previous_action.copy(),
        )
        return info

    def list_snapshots(self):
        """List named checkpoints in creation order."""
        self._active_env()
        return tuple(snapshot.info for snapshot in self._snapshots.values())

    def restore_snapshot(self, name):
        """Restore the physics, mechanisms, controller and scoring at the named control frame."""
        env = self._active_env()
        snapshot = self._snapshots[name]
        snapshot.physics.restore(env.physics)
        env.term = snapshot.score.clone() if snapshot.score is not None else None
        env.previous_action = None if snapshot.action is None else snapshot.action.copy()
        env.refresh(recording=False)
        if hasattr(env.renderer, "reset"):
            env.renderer.reset()
        return snapshot.info

    def _clear_snapshots(self):
        self._snapshots.clear()

    def _active_env(self):
        if self._env.privileged is not self:
            raise PermissionError("This handle does not belong to the simulator session")
        if self._env.physics is None:
            raise RuntimeError("Load a simulator scene before using the privileged interface")
        return self._env


class _JointMeasurements:
    def __init__(self, env):
        self.env = env
        model = env.physics.model
        self.labels = model.joint_label
        self.kinds = model.joint_type.numpy()
        self.coordinates = model.joint_q_start.numpy()
        self.dofs = model.joint_qd_start.numpy()
        self.lower = model.joint_limit_lower.numpy()
        self.upper = model.joint_limit_upper.numpy()
        self.dimensions = model.joint_dof_dim.numpy()

    def has_coordinates(self, index):
        return self.coordinates[index] != self.coordinates[index + 1]

    def state(self, index):
        kind = newton.JointType(int(self.kinds[index]))
        q = slice(*self.coordinates[index : index + 2])
        dof = slice(*self.dofs[index : index + 2])
        linear, angular = self.dimensions[index]
        dof_units = ("m/s",) * linear + ("rad/s",) * angular
        units = ("m",) * linear + ("rad",) * angular
        if kind in (newton.JointType.BALL, newton.JointType.FREE, newton.JointType.DISTANCE):
            units = ("m",) * (q.stop - q.start - 4) + ("1",) * 4
        return JointState(
            self.labels[index].rsplit("/", 1)[-1],
            self.labels[index],
            kind.name.lower(),
            self.env.joint_q[q].copy(),
            self.env.joint_qd[dof].copy(),
            self.lower[dof].copy(),
            self.upper[dof].copy(),
            units,
            dof_units,
        )

    def object_joints(self, obj):
        indices = next((joints for name, _, joints, _ in self.env.physics.objects if name == obj.name), ())
        joints = tuple(
            self.state(index)
            for index in indices
            if self.has_coordinates(index)
            and self.kinds[index] not in (newton.JointType.FREE, newton.JointType.DISTANCE)
        )
        locked = tuple(
            JointState(
                name,
                None,
                "locked",
                np.array([position]),
                np.zeros(1),
                np.array([position]),
                np.array([position]),
                (_locked_joint_unit(obj.usd_path, name),),
                (_locked_joint_unit(obj.usd_path, name) + "/s",),
            )
            for name, position in obj.locked_joint_positions
            if not any(joint.name == name for joint in joints)
        )
        return joints + locked


def object_spec(env, name):
    """Authored specification for a scene object."""
    return env.task.object(name)


def scene_object_names(env):
    """Return the names of authored scene objects."""
    return tuple(obj.name for obj in env.task.objects)


def robot_arms(env):
    """Return the robot's names for its arm parts."""
    return tuple(part.name for part in env.task.robot.parts if part.kind == "arm")


def rigid_group_members(env, name):
    """Authored rigid members, or None for a non-rigid group."""
    return get(env.task.rigid_groups, name)


def body_positions(env, bodies):
    """World XYZ rows for a sequence of Newton bodies."""
    return np.asarray([env.rigid_pose(body)[:3] for body in bodies]).reshape(-1, 3)


def object_body_ids(env, name):
    return env.bodies(name)


def body_pose_snapshot(env):
    """Copy the published rigid poses so subsequent physics steps cannot change a scoring sample."""
    return env.body_q.copy()


def root_pose(env, subject, *, substep=False):
    """Read a root's world XYZ and XYZW at the requested sample."""
    if substep and (bodies := env.physics.rigid_links(subject)):
        return frame_poses(env, bodies[:1], substep=True)[0]
    return env.root_pose(subject)


def frame_poses(env, bodies, *, substep=False):
    """Read poses of Newton body indices from one published frame or current substep."""
    if not substep:
        return tuple(env.rigid_pose(body) for body in bodies)
    physics = env.physics
    poses = (
        physics.substep_body_q()
        if hasattr(type(physics), "substep_body_q")
        else physics.state_0.body_q.numpy()
    )
    return tuple(physics.rigid_pose(body, poses) for body in bodies)


def root_poses(env, *subjects, substep=False):
    """Read several root poses from one physical sample."""
    if not substep:
        return tuple(root_pose(env, subject) for subject in subjects)
    return frame_poses(env, tuple(env.physics.rigid_links(subject)[0] for subject in subjects), substep=True)


def robot_base_pose(env, *, substep=False):
    """Read the base frame pose at the current substep or published control frame."""
    return env.physics.base_pose() if substep else env.robot_base_pose()


def link_pose(env, subject, link):
    """Read the authored link's world pose."""
    return env.link_pose(subject, link)


def eef_pose(env, arm):
    """Read the arm's tool-centre pose."""
    return env.eef_pose(arm)


def link_body_id(env, subject, link):
    """Return the body index of an authored link."""
    return env.link_body(subject, link)


def rigid_link_ids(env, subject):
    """Return the available rigid link indices, including world-static frames."""
    return env.rigid_links(subject)


def part_source(env, part):
    """Return the authored source asset of a robot part."""
    return env.part(part).source


def local_bounds(env, name):
    """Read the object's root-local bounding box in metres."""
    return env.bounds_local(name)


def center_of_mass(env, subject, *, substep=False):
    """Read the world centre of mass in metres at the requested sample."""
    physics = env.physics
    if substep:
        frame = physics.rigid_links(subject)[0]
        return transform_points(frame_poses(env, (frame,), substep=True)[0], physics.body_com[frame])
    frames = env.rigid_links(subject)
    return env.body_center_of_mass(frames[0]) if frames else env.root_pose(subject)[:3]


def motion_velocity(env, subject, *, substep=False):
    """Read world linear and angular velocity vectors for one root or Newton body."""
    if substep:
        body = env.root_body(subject)
        physics = env.physics
        velocities = (
            physics.substep_body_qd()
            if hasattr(type(physics), "substep_body_qd")
            else physics.state_0.body_qd.numpy()
        )
        velocity = velocities[body]
        return velocity[:3], velocity[3:]
    return env.lin_vel(subject), env.ang_vel(subject)


def body_velocity(env, body):
    """Read the published linear and angular velocities of a Newton body."""
    velocity = env.rigid_velocity(body)
    return velocity[:3], velocity[3:]


def motion_speeds(env, subject, *, substep=False, componentwise=False):
    """Read the magnitudes or maximum components of the current velocity in SI units."""
    linear, angular = motion_velocity(env, subject, substep=substep)
    if componentwise:
        return np.abs(linear).max(), np.abs(angular).max()
    return np.linalg.norm(linear), np.linalg.norm(angular)


def finger_names(env, arm):
    return env.fingers(arm)


def gripper_spec(env, arm):
    return env.gripper(arm)


def points_in_frame(env, points, target):
    """Transform world points to an object's root frame or a named link, in metres."""
    points = np.atleast_2d(points)
    if isinstance(target, Link):
        pose = env.link_pose(target.entity, target.link)
    elif target is not None:
        pose = env.root_pose(target)
    else:
        return points
    return inverse_transform_points(pose, points)


def world_bounds_corners(env, name):
    return env.bounds_corners_world(name)


def bounds_centre_world(env, name):
    lo, hi = env.bounds_local(name)
    return transform_points(env.root_pose(name), ((lo + hi) / 2)[None])[0]


def cloth_positions(env, name):
    return env.cloth_positions(name)


def particle_positions(env, name):
    return env.particle_positions(name)


def finger_contacts(env, arm, subject):
    return env.finger_contacts(arm, subject)


def grip_load(forces, threshold_n):
    """Return the limiting finger force in N when every finger exceeds the threshold."""
    if forces and all(force > threshold_n for force in forces):
        return min(forces)
    return None


def grasping_arms(env, subject, threshold_n):
    """Return the arms whose grippers load every finger against the object above the force floor."""
    return tuple(
        arm
        for arm in robot_arms(env)
        if grip_load(finger_contacts(env, arm, subject), threshold_n) is not None
    )


def collision_surfaces(env, *, robot_bodies=None, shape_ids=None):
    """Return posed collision triangles, optionally limited to selected bodies or shapes."""
    physics = env.physics
    model = physics.model
    owners, flags = model.shape_body.numpy(), model.shape_flags.numpy()
    poses, kinds, scales = model.shape_transform.numpy(), model.shape_type.numpy(), model.shape_scale.numpy()
    names = {i: name for name, _, _, shapes in physics.objects for i in shapes}
    result = []
    inactive = physics.inactive_bodies()
    selected = (
        ~np.isin(owners, physics.robot_bodies) if robot_bodies is None else np.isin(owners, robot_bodies)
    )
    if shape_ids is not None:
        selected &= np.isin(np.arange(len(owners)), shape_ids)
    if inactive and robot_bodies is None:
        selected &= ~np.isin(owners, tuple(inactive))
    for i in np.flatnonzero(selected & (flags & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0)):
        body = int(owners[i])
        label = model.shape_label[i]
        if kinds[i] == newton.GeoType.CONVEX_MESH:
            # Newton has already cooked the topology, including planar convex shapes.
            mesh = model.shape_source[i]
            points = np.asarray(mesh.vertices) * scales[i]
            faces = np.asarray(mesh.indices).reshape(-1, 3)
        else:
            points, faces = collision_mesh(model, i, kinds[i], scales[i])
        points = transform_points(poses[i], points)
        if body >= 0:
            points = transform_points(env.body_q[body], points)
        result.append(
            Surface(
                label,
                names.get(i, "ground" if label == "ground" else None),
                points,
                faces,
                kinds[i] != newton.GeoType.MESH,
                int(i),
            )
        )
    return result


def _object_state(env, obj, dynamics):
    physics = env.physics
    ids = env.rigid_links(obj.name)
    pose = env.root_pose(obj.name).copy()
    links = tuple(
        LinkState(
            frame,
            env.rigid_labels[frame],
            env.rigid_pose(frame).copy(),
            velocity[:3].copy(),
            velocity[3:].copy(),
            float(mass),
            env.body_center_of_mass(frame),
        )
        for frame, mass in zip(ids, env.body_masses(ids), strict=True)
        for velocity in (env.rigid_velocity(frame),)
    )
    cloth = next((span for name, (span, _, _) in physics.cloths if name == obj.name), None)
    linear_velocity, angular_velocity = env.lin_vel(obj.name).copy(), env.ang_vel(obj.name).copy()
    mass, com = None, None
    if len(links) == 1:
        mass, com = links[0].mass_kg, links[0].center_of_mass.copy()
    elif links:
        masses = np.asarray([link.mass_kg for link in links])
        mass = float(masses.sum())
        com = np.average([link.center_of_mass for link in links], axis=0, weights=masses) if mass else None
    if cloth is not None:
        positions, velocities, _, _ = physics.cloth(obj.name)
        world, speeds = positions.numpy(), velocities.numpy()
        masses = physics.model.particle_mass[cloth].numpy()
        mass = float(np.sum(masses))
        com = np.average(world, axis=0, weights=masses) if mass else None
        linear_velocity = np.average(speeds, axis=0, weights=masses) if mass else speeds.mean(0)
        angular_velocity = None
        local = inverse_transform_points(pose, world)
    elif obj.kind == "articulation" and len(links) > 1:
        boxes = _articulated_link_corners(str(obj.usd_path), obj.scale, tuple(link.name for link in links))
        world = np.concatenate([transform_points(links[i].pose, points) for i, points in boxes])
        local = inverse_transform_points(pose, world)
    elif ids and obj.collision and (obj.kind == "rod" or get(obj.geometry, "rod") is not None):
        world = np.concatenate(
            [
                transform_points(env.rigid_pose(body), vertices)
                for body, vertices, _ in body_meshes(env, include_bodies=ids)
            ]
        )
        local = inverse_transform_points(pose, world)
    elif obj.usd_path is not None:
        local = _box_corners(*env.bounds_local(obj.name))
        world = env.bounds_corners_world(obj.name)
    else:
        local = world = None
    aabb = obb = None
    if local is not None:
        lower, upper = local.min(0), local.max(0)
        obb = OrientedBox(
            transform_points(pose, (lower + upper) / 2), (upper - lower) / 2, quat_matrix(pose[3:])
        )
        aabb = (world.min(0), world.max(0))
    behavior = tuple(
        field
        for mechanism in physics.behaviors
        if mechanism.obj.name == obj.name
        for field in mechanism.privileged_state()
    )
    return ObjectState(
        obj.name,
        obj.asset,
        obj.kind,
        obj.fixed or obj.frozen,
        obj.collision,
        pose,
        linear_velocity,
        angular_velocity,
        aabb,
        obb,
        mass,
        com,
        links,
        dynamics.object_joints(obj),
        behavior,
    )


def _particle_summary(env, name, kind):
    volume = None
    if kind == "cloth":
        positions, velocities, _, _ = env.physics.cloth(name)
        points, velocities = positions.numpy(), velocities.numpy()
        count = len(points)
    else:
        points, velocities = env.particle_positions(name), env.particle_velocities(name)
        count = len(points)
        if kind in ("liquid", "mpm_group"):
            solver_points, _, volume = env.physics.particles(name)
            count = len(solver_points)
            active = env.physics.liquid_activity(name)
            points, velocities = points[active], velocities[active]
    return ParticleSummary(
        name,
        kind,
        count,
        len(points),
        volume,
        volume * len(points) / count if volume is not None else None,
        points.mean(axis=0) if len(points) else None,
        velocities.mean(axis=0) if len(points) else None,
        (points.min(0), points.max(0)) if len(points) else None,
    )


def _label(env, body):
    return "world" if body == -1 else env.rigid_labels[body]


def _box_corners(lower, upper):
    return np.where(np.indices((2, 2, 2)).reshape(3, -1).T, upper, lower)


@lru_cache(maxsize=4096)
def _articulated_link_corners(path, scale, labels):
    stage = reference_stage("Asset", path, IDENTITY, scale, actor_pose=True)
    root = stage.GetPrimAtPath("/Asset")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    xforms = UsdGeom.XformCache()
    links = tuple(
        root.GetPath().AppendPath(label.strip("/").partition("/")[2])
        if "/" in label.strip("/")
        else root.GetPath()
        for label in labels
    )
    corners = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Boundable):
            continue
        candidates = [i for i, link in enumerate(links) if prim.GetPath().HasPrefix(link)]
        owner = max(candidates, key=lambda i: links[i].pathElementCount) if candidates else 0
        frame = Gf.Transform(xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(links[owner])))
        frame.SetScale(Gf.Vec3d(1))
        box = cache.ComputeWorldBound(prim)
        if box.GetRange().IsEmpty():
            continue
        box.Transform(frame.GetMatrix().GetInverse())
        bounds = box.ComputeAlignedRange()
        corners.append((owner, _box_corners(np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax()))))
    return tuple(corners)


@lru_cache(maxsize=4096)
def _locked_joint_unit(path, name):
    stage = Usd.Stage.Open(str(path))
    joint = next(prim for prim in stage.Traverse() if prim.GetName() == name)
    return "m" if joint.GetTypeName() == "PhysicsPrismaticJoint" else "rad"


def substep_centers_in_frame(env, frame, bodies):
    """Rigid centres of mass in the reference body frame at the current physics substep."""
    physics = env.physics
    poses = (
        physics.substep_body_q()
        if hasattr(type(physics), "substep_body_q")
        else physics.state_0.body_q.numpy()
    )
    objects = poses[list(bodies)]
    centers = objects[:, :3] + rotate_vectors(objects[:, 3:], physics.body_com[list(bodies)])
    return inverse_transform_points(poses[frame], centers)


def entity_point(env, subject, point):
    return transform_points(env.root_pose(subject), np.atleast_2d(point))[0]


def rigid_centers_in_frame(env, frame, subjects):
    """Rigid centres of mass in the reference frame, in metres."""
    points = np.asarray([center_of_mass(env, subject) for subject in subjects]).reshape(-1, 3)
    return points_in_frame(env, points, frame)


def region_bounds(env, target, region):
    if region is None:
        return env.bounds_local(target)
    center, size = np.asarray(get(region, "center")), np.asarray(get(region, "size"))
    return center - size / 2, center + size / 2


def rotated(env, subject, axis):
    return quat_matrix(env.root_pose(subject)[3:]) @ np.asarray(axis, float)


def bounds_center(env, subject, target):
    """Centre of the subject's bounds in the target frame, in metres."""
    return points_in_frame(env, bounds_centre_world(env, subject), target)[0]


def bounds_corners(env, subject, target):
    """Corners of the subject's bounds in the target frame, in metres."""
    return points_in_frame(env, env.bounds_corners_world(subject), target)


def base_corners(env, subject, target):
    """Corners of the subject's local bottom face in the target frame."""
    lower, upper = env.bounds_local(subject)
    corners = tuple(product((lower[0], upper[0]), (lower[1], upper[1]), (lower[2],)))
    return points_in_frame(env, transform_points(env.root_pose(subject), corners), target)


def container_geometry(env, subject, target):
    """Mean corner position and lowest corner Z in the target frame, in metres."""
    corners = bounds_corners(env, subject, target)
    return corners.mean(0), corners[:, 2].min()


def point_coordinates(env, subject, point, target):
    """An object-local point expressed in the target frame, in metres."""
    return points_in_frame(env, entity_point(env, subject, point), target)[0]


def axis_cosine(env, subject, target, subject_axis, target_axis, *, planar=False):
    """Signed cosine between object-local axes in world coordinates or in the world XY plane."""
    a = rotated(env, subject, subject_axis)
    b = rotated(env, target, target_axis)
    if planar:
        a, b = a[:2], b[:2]
    return float(a @ b / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def root_coordinates(env, subject, target):
    """Subject root coordinates in the target frame, in metres."""
    return points_in_frame(env, env.root_pose(subject)[:3], target)[0]


def lowest_world_z(env, subject):
    """Lowest world Z of the subject bounds, in metres."""
    return env.bounds_corners_world(subject)[:, 2].min()


def fixture_alignment(env, subject, fixture):
    """Part origin and orientation matrix in fixture coordinates."""
    pose, frame = env.root_pose(subject), env.root_pose(fixture)
    frame_axes = quat_matrix(frame[3:])
    return (pose[:3] - frame[:3]) @ frame_axes, frame_axes.T @ quat_matrix(pose[3:])


def eef_point(env, arm, point):
    """Tool point expressed in world coordinates, in metres."""
    return transform_points(env.eef_pose(arm), np.atleast_2d(point))[0]


def subject_points_in_frame(env, subject, points, target):
    """Subject-local XYZ rows expressed in the target frame, in metres."""
    return points_in_frame(env, transform_points(env.root_pose(subject), points), target)


def mesh_bottom_height(env, subject, target):
    """Lowest transformed vertex Z of the scaled subject mesh, in metres."""
    obj = object_spec(env, subject)
    vertices = _placement_mesh_vertices(str(obj.usd_path), obj.scale or (1, 1, 1))
    return subject_points_in_frame(env, subject, vertices, target)[:, 2].min()


@lru_cache(maxsize=128)
def _placement_mesh_vertices(path, scale, *, visible=False):
    stage, pieces = Usd.Stage.Open(path), []
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if visible:
            image = UsdGeom.Imageable(prim)
            if image.ComputeVisibility() == UsdGeom.Tokens.invisible or image.ComputePurpose() in (
                UsdGeom.Tokens.guide,
                UsdGeom.Tokens.proxy,
            ):
                continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        pieces.append(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3])
    vertices = np.concatenate(pieces) * scale
    return vertices[ConvexHull(vertices).vertices] if visible else vertices


def relative_pose_metrics(env, subject, target, initial_height):
    """World XY separation, height offset from a reference, and local Z cosine."""
    pose = env.root_pose(subject)
    return (
        np.linalg.norm(pose[:2] - target[:2]),
        pose[2] - initial_height,
        quat_matrix(pose[3:])[2, 2],
    )


def max_finger_force(env, subject):
    """Return the strongest gripper finger contact with the subject in newtons."""
    return max(force for arm in robot_arms(env) for force in finger_contacts(env, arm, subject))


def pose_delta(env, subject, initial_pose):
    """World translation from an initial pose (m) and shortest rotation angle (rad)."""
    pose = env.root_pose(subject)
    return pose[:3] - initial_pose[:3], quat_angle(pose[3:], initial_pose[3:])


def transfer_axis(env, subject, initial_pose, local_axis):
    """Cosines of a subject-local axis against world +Z and against its initial direction."""
    local_axis = unit(local_axis)
    axis = rotated(env, subject, local_axis)
    initial_axis = quat_matrix(initial_pose[3:]) @ local_axis
    return float(axis[2]), float(axis @ initial_axis)


def com_rise(env, subject, initial_z):
    """Change in the world Z coordinate of the subject COM, in metres."""
    return center_of_mass(env, subject)[2] - initial_z


def world_axis_cosine(env, subject, axis, world):
    """Cosine between a subject-local axis and a fixed world direction."""
    axis = rotated(env, subject, axis)
    return axis @ world / (np.linalg.norm(axis) * np.linalg.norm(world))


def initial_axis_cosine(env, subject, initial_pose, axis, *, opposite=False):
    """Cosine between the current axis and the signed initial axis direction."""
    axis = np.asarray(axis, dtype=float)
    initial = quat_matrix(initial_pose[3:]) @ axis
    if opposite:
        initial = -initial
    return rotated(env, subject, axis) @ initial / (axis @ axis)


def heading_change(env, subject, initial_pose, heading):
    """Magnitude of the change in horizontal heading, in radians."""
    a, b = (quat_matrix(initial_pose[3:]) @ heading)[:2], rotated(env, subject, heading)[:2]
    return abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))


def end_effector_body(env, arm):
    """Newton frame index for the arm's tool centre."""
    return env.link_body(arm, env.part(arm).eef)


def arm_name(value):
    """Resolve either arm's short selector to its robot part name."""
    return f"{value}_arm" if value in ("left", "right") else value


def skill_arms(env, selector):
    """Resolve the configured arm selection to the named scene arms."""
    return robot_arms(env) if selector in ("either", "both") else (arm_name(selector),)


def control_hz(env):
    """Return the task's control frequency in Hz for converting steps to seconds."""
    return env.task.control_hz


def physics_substeps(env):
    """Number of physics substeps in one control interval."""
    return env.physics.decimation


def root_position(env, subject):
    """Root origin in world XYZ, converted to double precision."""
    return np.asarray(env.root_pose(subject)[:3], float)


def robot_left_offset(env, subject, point, target):
    """Subject point offset from the target origin along the robot's left axis, in metres."""
    world_point = entity_point(env, subject, point)
    left = quat_matrix(env.robot_base_pose()[3:]) @ np.array((0, 1, 0))
    return (world_point - env.root_pose(target)[:3]) @ left
