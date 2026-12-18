"""Self-collision exclusions for multipart robot imports."""

from dataclasses import dataclass
from itertools import combinations, product
from math import ceil, pi

import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

COLLIDE = newton.ShapeFlags.COLLIDE_SHAPES
OVERLAP_TOLERANCE = 1.0e-6  # m, precision of the imported transforms
ANGLE_INTERVAL = pi / 18  # rad, 10 degrees
SLIDE_INTERVAL = 0.01  # m
COMBINED_SAMPLES = 64


@dataclass(frozen=True)
class Overlap:
    bodies: tuple[int, int]
    shapes: tuple[int, int]
    distance: float


@dataclass(frozen=True)
class SelfCollisionPolicy:
    welded: tuple[tuple[int, int], ...]
    adjacent: tuple[tuple[int, int], ...]
    persistent: tuple[Overlap, ...]
    sample_count: int
    closing: tuple[Overlap, ...] = ()  # finger pairs whose colliders interpenetrate when fully closed

    @property
    def excluded(self):
        pairs = (*self.persistent, *self.closing)
        return frozenset((*self.welded, *self.adjacent, *(item.bodies for item in pairs)))


class RobotGeometry:
    """MuJoCo signed distances on the same convex colliders used by simulation."""

    def __init__(self, builder, bodies):
        spec = mujoco.MjSpec()
        self.shapes = tuple(
            tuple(s for s in builder.body_shapes[b] if builder.shape_flags[s] & COLLIDE) for b in bodies
        )
        for shape in (s for row in self.shapes for s in row):
            _add_geom(spec, builder, shape)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)
        self.local_position = self.data.geom_xpos.copy()
        self.local_rotation = self.data.geom_xmat.reshape(-1, 3, 3).copy()
        self.body_index = np.repeat(np.arange(len(bodies)), list(map(len, self.shapes)))
        self.shape_index = tuple(s for row in self.shapes for s in row)
        offsets = np.r_[0, np.cumsum(list(map(len, self.shapes)))]
        self.geoms = tuple(slice(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True))

    def place(self, position, rotation):
        frames = rotation[self.body_index]
        geom_pos = position[self.body_index] + np.einsum("nij,nj->ni", frames, self.local_position)
        geom_rot = frames @ self.local_rotation
        self.data.geom_xpos[:] = geom_pos
        self.data.geom_xmat[:] = geom_rot.reshape(-1, 9)
        center = geom_pos + np.einsum("nij,nj->ni", geom_rot, self.model.geom_aabb[:, :3])
        half = np.einsum("nij,nj->ni", np.abs(geom_rot), self.model.geom_aabb[:, 3:])
        self.lower, self.upper = center - half, center + half

    def overlap(self, a, b, *, first=False):
        x, y = self.geoms[a], self.geoms[b]
        low_x, high_x = self.lower[x], self.upper[x]
        low_y, high_y = self.lower[y], self.upper[y]
        if np.any((low_x.min(axis=0) > high_y.max(axis=0)) | (low_y.min(axis=0) > high_x.max(axis=0))):
            return None
        possible = (low_x[:, None, 0] <= high_y[:, 0]) & (low_y[:, 0] <= high_x[:, None, 0])
        for axis in (1, 2):
            possible &= (low_x[:, None, axis] <= high_y[:, axis]) & (low_y[:, axis] <= high_x[:, None, axis])
        deepest = None
        for i, j in zip(*np.nonzero(possible), strict=True):
            i, j = x.start + int(i), y.start + int(j)
            distance = mujoco.mj_geomDistance(self.model, self.data, i, j, OVERLAP_TOLERANCE, None)
            if distance < -OVERLAP_TOLERANCE and (deepest is None or distance < deepest.distance):
                deepest = Overlap((a, b), (self.shape_index[i], self.shape_index[j]), distance)
                if first:
                    return deepest
        return deepest


class RobotJointSweep:
    """Evaluate the robot articulation at the imported and swept coordinates."""

    def __init__(self, builder, bodies):
        self.body_index = {body: index for index, body in enumerate(bodies)}
        self.joints = tuple(j for j, b in enumerate(builder.joint_child) if b in self.body_index)
        self.parents = tuple(self.body_index.get(builder.joint_parent[j], -1) for j in self.joints)
        self.children = tuple(self.body_index[builder.joint_child[j]] for j in self.joints)
        self.root = np.asarray([tuple(builder.body_q[b]) for b in bodies], dtype=float)
        self.root_rotation = Rotation.from_quat(self.root[:, 3:]).as_matrix()
        self.origin = np.asarray([tuple(builder.joint_X_p[j]) for j in self.joints], dtype=float)
        self.child_frame = np.asarray([tuple(builder.joint_X_c[j]) for j in self.joints], dtype=float)
        self.origin_rotation = Rotation.from_quat(self.origin[:, 3:]).as_matrix()
        self.child_rotation_inv = Rotation.from_quat(self.child_frame[:, 3:]).as_matrix().transpose(0, 2, 1)
        self.axes = np.zeros((len(self.joints), 3))
        self.coordinates = np.full(len(self.joints), -1, dtype=int)
        self.angular = np.zeros(len(self.joints), dtype=bool)
        has_geometry = np.array(
            [any(builder.shape_flags[s] & COLLIDE for s in builder.body_shapes[b]) for b in bodies], dtype=int
        )
        subtree = has_geometry.copy()
        for parent, child in reversed(tuple(zip(self.parents, self.children, strict=True))):
            if parent >= 0:
                subtree[parent] += subtree[child]
        limits = []
        for i, j in enumerate(self.joints):
            kind = builder.joint_type[j]
            if self.parents[i] == -1 or kind == newton.JointType.FIXED:
                continue
            dof = builder.joint_qd_start[j]
            coordinate = builder.joint_q_start[j]
            self.coordinates[i] = coordinate
            self.axes[i] = tuple(builder.joint_axis[dof])
            angular = kind == newton.JointType.REVOLUTE
            self.angular[i] = angular
            lower, upper = builder.joint_limit_lower[dof], builder.joint_limit_upper[dof]
            if angular and upper - lower >= 2 * pi:
                lower, upper = -pi, pi
            if builder.joint_mimic_joint[j] < 0 and 0 < subtree[self.children[i]] < has_geometry.sum():
                limits.append((coordinate, lower, upper, ANGLE_INTERVAL if angular else SLIDE_INTERVAL))
        self.ranges = tuple(limits)
        self.mimics = tuple(
            (builder.joint_q_start[j], builder.joint_q_start[k], *builder.joint_mimic_coeffs[j])
            for j in self.joints
            if (k := builder.joint_mimic_joint[j]) >= 0
        )

    def poses(self, coordinates):
        q = coordinates.copy()
        for follower, leader, offset, ratio in self.mimics:
            q[follower] = q[leader] * ratio + offset
        values = self.axes * q[self.coordinates, None]
        angles = values * self.angular[:, None]
        translation = values * (~self.angular[:, None])
        joint_rotation = Rotation.from_rotvec(angles).as_matrix()
        relative_rotation = self.origin_rotation @ joint_rotation @ self.child_rotation_inv
        relative_position = (
            self.origin[:, :3]
            + np.einsum("nij,nj->ni", self.origin_rotation, translation)
            - np.einsum("nij,nj->ni", relative_rotation, self.child_frame[:, :3])
        )
        positions = self.root[:, :3].copy()
        rotations = self.root_rotation.copy()
        for i, (parent, child) in enumerate(zip(self.parents, self.children, strict=True)):
            if parent >= 0:
                positions[child] = positions[parent] + rotations[parent] @ relative_position[i]
                rotations[child] = rotations[parent] @ relative_rotation[i]
        return positions, rotations

    def samples(self, default):
        yield default
        for coordinate, lower, upper, interval in self.ranges:
            for value in np.linspace(lower, upper, max(2, ceil((upper - lower) / interval) + 1)):
                sample = default.copy()
                sample[coordinate] = value
                yield sample
        if self.ranges:
            coords, lo, hi, _ = np.asarray(self.ranges).T
            scaled = lo + qmc.Halton(len(lo), scramble=False).random(COMBINED_SAMPLES) * (hi - lo)
            for values in scaled:
                sample = default.copy()
                sample[coords.astype(int)] = values
                yield sample


def self_collision_policy(builder, bodies, protected, default, closed=None):
    """Exempt adjacent rigid components and geometry overlapping throughout the joint sweep.

    Protected finger pairs keep colliding unless their colliders already interpenetrate in the
    ``closed`` configuration, where contact would stop a gripper short of closing.
    """
    bodies = tuple(bodies)
    geometry = RobotGeometry(builder, bodies)
    sweep = RobotJointSweep(builder, bodies)
    parents, children = sweep.parents, sweep.children
    welded = list(range(-1, len(bodies)))
    for j, a, b in zip(sweep.joints, parents, children, strict=True):
        if builder.joint_type[j] == newton.JointType.FIXED:
            welded[b + 1] = welded[a + 1]
    connected_components = {
        tuple(sorted((welded[a + 1], welded[b + 1])))
        for a, b in zip(parents, children, strict=True)
        if a >= 0 and welded[a + 1] != welded[b + 1]
    }
    geom_bodies = [i for i, shapes in enumerate(geometry.shapes) if shapes]
    welded_pairs, adjacent_pairs, candidates = [], [], []
    for a, b in combinations(geom_bodies, 2):
        pair = (bodies[a], bodies[b])
        components = tuple(sorted((welded[a + 1], welded[b + 1])))
        if components[0] == components[1]:
            welded_pairs.append(pair)
        elif components in connected_components and pair not in protected:
            adjacent_pairs.append(pair)
        elif pair not in protected:
            candidates.append((a, b))

    closing = []
    if closed is not None:
        fingers = [(a, b) for a, b in combinations(geom_bodies, 2) if (bodies[a], bodies[b]) in protected]
        if fingers:
            geometry.place(*sweep.poses(closed))
            closing = [hit for pair in fingers if (hit := geometry.overlap(*pair, first=True)) is not None]

    # Start with both the source rest pose and the robot preset. Layout-specific
    # overrides never determine which pairs the solver ignores.
    geometry.place(sweep.root[:, :3], sweep.root_rotation)
    candidates = [pair for pair in candidates if geometry.overlap(*pair, first=True) is not None]
    persistent = []
    sample_count = 1
    for sample in sweep.samples(default):
        sample_count += 1
        if not candidates:
            break
        geometry.place(*sweep.poses(sample))
        persistent = [hit for pair in candidates if (hit := geometry.overlap(*pair, first=True)) is not None]
        candidates = [hit.bodies for hit in persistent]
    return SelfCollisionPolicy(
        tuple(welded_pairs),
        tuple(adjacent_pairs),
        tuple(Overlap(tuple(bodies[i] for i in hit.bodies), hit.shapes, hit.distance) for hit in persistent),
        sample_count,
        tuple(Overlap(tuple(bodies[i] for i in hit.bodies), hit.shapes, hit.distance) for hit in closing),
    )


def configure_collisions(builder, bodies, protected, default, closed=None):
    """Replace whole-articulation filters with explicit joint and measured body-pair filters."""
    policy = self_collision_policy(builder, bodies, protected, default, closed)
    robot_bodies = frozenset(bodies)
    owners = builder.shape_body
    builder.shape_collision_filter_pairs = [
        (a, b)
        for a, b in builder.shape_collision_filter_pairs
        if owners[a] not in robot_bodies or owners[b] not in robot_bodies
    ]
    for b in bodies:
        for shape in builder.body_shapes[b]:
            if builder.shape_flags[shape] & COLLIDE:
                builder.shape_collision_group[shape] = 1
    # MJCF import retains source masks separately from Newton's pair filters.
    # Recompile masks from this policy so a floor-only source mask cannot suppress self-contact.
    for key in ("mujoco:contype", "mujoco:conaffinity"):
        if (attr := builder.custom_attributes.get(key)) is not None and attr.values:
            for b in bodies:
                for shape in builder.body_shapes[b]:
                    attr.values.pop(shape, None)
    for a, b in policy.excluded:
        for s, t in product(builder.body_shapes[a], builder.body_shapes[b]):
            if builder.shape_flags[s] & builder.shape_flags[t] & COLLIDE:
                builder.add_shape_collision_filter_pair(s, t)
    return policy


def _add_geom(spec, builder, shape):
    kind = builder.shape_type[shape]
    scale = builder.shape_scale[shape]
    pos, rot = builder.shape_transform[shape].p, builder.shape_transform[shape].q
    geom = spec.worldbody.add_geom(
        name=f"shape_{shape}", pos=tuple(pos), quat=(rot[3], *rot[:3]), contype=0, conaffinity=0
    )
    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        mesh = builder.shape_source[shape]
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = geom.name
        spec.add_mesh(
            name=geom.meshname,
            uservert=(mesh.vertices * scale).ravel(),
            userface=mesh.indices.ravel(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            maxhullvert=mesh.maxhullvert,
        )
    else:
        geom.type = getattr(mujoco.mjtGeom, f"mjGEOM_{kind.name}")
        geom.size = scale
