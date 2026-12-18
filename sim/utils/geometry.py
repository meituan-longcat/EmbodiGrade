"""Rigid-body pose utilities: xyz + xyzw quaternion tuples, point transforms and warp conversions.

Pose is the 7-tuple (x, y, z, qx, qy, qz, qw), quaternions in Newton/warp xyzw order.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache

import newton
import numpy as np
import shapely as shp
import trimesh
import warp as wp
from manifold3d import Error, Manifold, Mesh64, OpType
from scipy.optimize import differential_evolution, linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

type Pose = tuple[float, float, float, float, float, float, float]

IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

MARGIN_M = 0.03
PRECISION_M = 0.00001
BUFFER_QUADRANT_SEGMENTS = 24
CONTACT_GAP = 0.001  # m per shape: avoid distant convex-part contact overflow.
BARREL_TOLERANCE_M = 2 * CONTACT_GAP


@dataclass(frozen=True)
class Surface:
    name: str
    owner: str | None
    points: np.ndarray
    faces: np.ndarray
    convex: bool = False
    shape_index: int | None = None

    @cached_property
    def bounds(self):
        points = self.points[np.unique(self.faces)]
        return np.stack((points.min(axis=0), points.max(axis=0)))

    @cached_property
    def triangles(self):
        return self.points[self.faces]

    @cached_property
    def triangle_z(self):
        z = self.triangles[:, :, 2]
        return z.min(axis=1), z.max(axis=1)


@dataclass(frozen=True)
class RobotEnvelope:
    bounds_xy_m: tuple[float, float, float, float]
    radius_m: float
    height_m: float
    reach_by_height_m: tuple[tuple[float, float, float], ...]

    def reach_at(self, height):
        """Return the largest horizontal radius for a height above the floor, in metres."""
        height = np.asarray(height)
        return np.maximum.reduce(
            [
                np.where((low <= height) & (height < high), radius, 0.0)
                for low, high, radius in self.reach_by_height_m
            ]
        )


@dataclass(frozen=True)
class ReservedSpace:
    name: str
    geometry: shp.Geometry
    height_range_m: tuple[float, float]
    excluded: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Overlap:
    name: str
    area_m2: float
    height_range_m: tuple[float, float]
    depth_m: float


@dataclass(frozen=True)
class Obstacle:
    name: str
    geometry: shp.Geometry
    height_range_m: tuple[float, float] | None = None


@dataclass(frozen=True)
class RouteTarget:
    name: str
    geometry: shp.Geometry
    reach_m: float | None = None
    stand: shp.Geometry | None = None

    def zone(self, component):
        if self.stand is not None:
            component = component.intersection(self.stand)
        if self.reach_m is None:
            return self.geometry.intersection(component)
        return stand_zone(self.geometry, self.reach_m, component)


@dataclass(frozen=True)
class Connection:
    target: str
    connected: bool
    blockers: tuple[str, ...]
    component: int | None = None


@dataclass(frozen=True)
class Navigation:
    components: tuple[shp.Geometry, ...]
    connections: tuple[Connection, ...]


def is_convex_solid(vertices, indices):
    """Check if the triangles already enclose a convex solid, including meshes split at UV seams."""
    points, inverse = np.unique(vertices, axis=0, return_inverse=True)
    if len(points) < 4:
        return False
    faces = inverse.ravel()[np.asarray(indices).reshape(-1, 3)]
    mesh = trimesh.Trimesh(points, faces, process=False)
    if not mesh.is_volume or mesh.body_count != 1 or not mesh.is_convex:
        return False
    # Check the whole boundary as well as adjacent faces. A recess or an
    # unused exterior vertex would change the solid under a support query.
    try:
        volume = ConvexHull(points).volume
    except QhullError:
        return False
    return math.isclose(mesh.volume, volume, rel_tol=np.finfo(np.float32).eps)


def solid_barrel_hull(parts):
    """Return a single exterior for a nearly solid round barrel in local metres, Z along its axis."""
    points = np.vstack(parts)
    span = np.ptp(points, axis=0)
    if span[2] < max(span[:2]) or min(span) <= 2 * BARREL_TOLERANCE_M:
        return None
    xy = points[:, :2]
    if np.linalg.matrix_rank(xy) < 2:
        return None
    circle = shp.minimum_bounding_circle(shp.multipoints(xy))
    center = np.asarray(circle.centroid.coords[0])
    xy = xy - center
    radius = np.linalg.norm(xy, axis=1).max()
    inradius = -ConvexHull(xy).equations[:, -1].max()
    if radius - inradius > BARREL_TOLERANCE_M:
        return None

    hull = Manifold.hull_points(points)
    solids = [Manifold.hull_points(v) for v in parts]
    if any(s.is_empty() for s in solids) or sum(s.volume() for s in solids) <= hull.volume():
        return None
    # Count overlaps only once. A shell, a handle or a substantial recess must keep its parts.
    union = Manifold.batch_boolean(solids, OpType.Add)
    if union.status() != Error.NoError or union.volume() < 0.97 * hull.volume():
        return None

    # A narrow bore can have negligible volume. Check the central 90% of the height for
    # unsupported space, allowing a recessed rim at each end. Expansion is only used here.
    core = points.copy()
    mid = (points[:, 2].min() + points[:, 2].max()) / 2
    core[:, 2] = mid + 0.9 * (points[:, 2] - mid)
    offsets = Manifold.sphere(BARREL_TOLERANCE_M, 8).to_mesh64().vert_properties
    covers = [Manifold.hull_points((v[:, None, :] + offsets).reshape(-1, 3)) for v in parts]
    void = Manifold.batch_boolean([Manifold.hull_points(core), *covers], OpType.Subtract)
    if void.status() != Error.NoError or not void.is_empty():
        return None

    # Preserve the two support planes. A raw 3-D hull is irregular and Newton's vertex
    # reduction can turn its base into a few isolated points. Revolve the outer profile.
    z = points[:, 2]
    rz = np.column_stack((np.linalg.norm(xy, axis=1), z))
    rz = np.vstack((rz, (0, z.min()), (0, z.max())))
    profile = rz[ConvexHull(rz).vertices]
    profile = profile[profile[:, 0] > 0]
    if len(profile) < 2 or np.ptp(profile[:, 1]) != span[2]:
        return None
    line = shp.LineString(profile[np.argsort(profile[:, 1])])
    rings = np.asarray(line.simplify(BARREL_TOLERANCE_M).coords)
    # Keep complete, fourfold symmetric rings within Newton's convex vertex budget.
    sides = 4 * (newton.Mesh.MAX_HULL_VERTICES // (4 * len(rings)))
    if sides < 4 or radius * (1 - math.cos(math.pi / sides)) > BARREL_TOLERANCE_M:
        return None
    # A regular polygon of the same cross-sectional area preserves the volume of each
    # frustum. Put a face on the local X axis for a flat support in a side grasp.
    step = 2 * math.pi / sides
    angles = (np.arange(sides) + 0.5) * step
    unit = np.column_stack((np.cos(angles), np.sin(angles))) * math.sqrt(step / math.sin(step))
    vertices = np.vstack([np.column_stack((center + r * unit, np.full(sides, h))) for r, h in rings])
    return manifold_mesh(Manifold.hull_points(vertices))


def solid_union(meshes):
    """Combine material volumes without double-counting overlapping convex pieces."""
    volumes = []
    for mesh in meshes:
        pieces = (mesh,) if mesh.is_volume else mesh.split(only_watertight=False, repair=False)
        volumes.extend(piece for piece in pieces if piece.is_volume)
    if len(volumes) <= 1:
        return next(iter(volumes), None)
    # The float32 pairwise adapter can leave interior faces at coplanar joins.
    solids = [
        Manifold(
            Mesh64(
                np.array(mesh.vertices, dtype=np.float64, order="C"),
                np.array(mesh.faces, dtype=np.uint64, order="C"),
            )
        )
        for mesh in volumes
    ]
    union = Manifold.batch_boolean(solids, OpType.Add)
    if (status := union.status()) != Error.NoError:
        raise ValueError(f"Solid union failed ({status.name}).")
    return manifold_mesh(union)


def manifold_mesh(solid):
    """Convert a Manifold boundary to a mesh with shared seam vertices."""
    data = solid.to_mesh64()
    indices = np.arange(len(data.vert_properties))
    indices[data.merge_from_vert] = data.merge_to_vert
    return trimesh.Trimesh(data.vert_properties[:, :3], indices[data.tri_verts], process=False)


def reservoir_mesh(surfaces):
    """Build the intrinsic storage volume up to each spillway in the collider frame's +Z direction."""
    if not surfaces or (len(surfaces) == 1 and surfaces[0].convex):
        return None
    solids = []
    for surface in surfaces:
        if surface.convex:
            part = Manifold.hull_points(surface.points)
        else:
            data = Mesh64(
                np.array(surface.points, dtype=np.float64, order="C"),
                np.array(surface.faces, dtype=np.uint64, order="C"),
            )
            data.merge()
            part = Manifold(data)
        # An open triangle surface does not define a solid boundary for this query.
        if part.status() != Error.NoError or part.volume() <= 0:
            return None
        solids.append(part)

    material = Manifold.batch_boolean(solids, OpType.Add)
    if (status := material.status()) != Error.NoError:
        raise ValueError(f"Reservoir collision union failed ({status.name}).")
    boundary = manifold_mesh(material)
    lower, upper = boundary.bounds
    span = max(upper - lower)
    exterior = lower - span
    air = Manifold.cube(upper + span - exterior).translate(exterior) - material
    levels = np.r_[exterior[2], _critical_heights(boundary), upper[2] + span]
    pockets = []
    for low, high in zip(levels[:-1], levels[1:], strict=True):
        # Cut just below a spillway so a coplanar rim does not join the outside air.
        height = high - min(air.get_tolerance() * 2, (high - low) / 2)
        if low < height < high:
            flooded = air.trim_by_plane((0, 0, -1), -height)
            for shell in flooded.decompose():
                if shell.volume() > 0 and shell.bounding_box()[2] >= lower[2] - air.get_tolerance():
                    pockets.append(shell)
    if not pockets:
        return None
    # Decomposition separates solid islands from their enclosing air shell.
    storage = Manifold.batch_boolean(pockets, OpType.Add) - material
    if (status := storage.status()) != Error.NoError:
        raise ValueError(f"Reservoir volume construction failed ({status.name}).")
    return manifold_mesh(storage)


def collision_mesh(model, index, kind, size):
    """Triangulate a Newton collider in its shape frame for geometric queries."""
    geo = newton.GeoType
    if kind in (geo.MESH, geo.CONVEX_MESH):
        mesh = model.shape_source[index]
        points = np.asarray(mesh.vertices) * size
        faces = ConvexHull(points).simplices if kind == geo.CONVEX_MESH else np.asarray(mesh.indices)
        return points, faces.reshape(-1, 3)
    options = dict(compute_normals=False, compute_uvs=False, compute_inertia=False)
    if kind == geo.BOX:
        mesh = newton.Mesh.create_box(*size, **options)
    else:
        # Subdivide curved colliders until the radial chord error is below 0.1 mm.
        radius = max(size) if kind == geo.ELLIPSOID else size[0]
        segments = max(32, math.ceil(math.pi / math.acos(1 - min(0.00005 / radius, 1))))
        if kind in (geo.SPHERE, geo.ELLIPSOID):
            mesh = newton.Mesh.create_sphere(1, num_latitudes=segments, num_longitudes=segments, **options)
            scale = size if kind == geo.ELLIPSOID else size[0]
            return np.asarray(mesh.vertices) * scale, np.asarray(mesh.indices).reshape(-1, 3)
        make = {
            geo.CAPSULE: newton.Mesh.create_capsule,
            geo.CYLINDER: newton.Mesh.create_cylinder,
            geo.CONE: newton.Mesh.create_cone,
        }[kind]
        mesh = make(size[0], size[1], up_axis=newton.Axis.Z, segments=segments, **options)
    return np.asarray(mesh.vertices), np.asarray(mesh.indices).reshape(-1, 3)


def convex_overlap_bound(first, second):
    """Return the signed overlap bound of two convex polyhedra in meters.

    With the origin inside their Minkowski difference, this is the exact
    shortest separating translation. Outside, the distance to the farthest
    separating face gives a lower bound on the gap.
    """
    difference = (first[:, None, :] - second[None, :, :]).reshape(-1, 3)
    return float(-ConvexHull(difference).equations[:, 3].max())


def quat_angle(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return 2 * float(np.arccos(min(1.0, dot)))


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = np.moveaxis(np.asarray(q), -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape((*np.shape(x), 3, 3))


def column_matrices(poses: np.ndarray) -> np.ndarray:
    """``[N, 7]`` rigid poses to ``[N, 4, 4]`` column-vector matrices."""
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 7)
    out = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    out[:, :3, :3], out[:, :3, 3] = quat_matrix(poses[:, 3:]), poses[:, :3]
    return out


def transform(pose) -> wp.transform:
    return wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:7]))


def transform_points(pose, points) -> np.ndarray:
    return np.asarray(points) @ quat_matrix(pose[3:7]).T + np.asarray(pose[:3])


def inverse_transform_points(pose, points) -> np.ndarray:
    return (np.asarray(points) - np.asarray(pose[:3])) @ quat_matrix(pose[3:7])


def unit(vector):
    value = np.asarray(vector, float)
    if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) == 0:
        raise ValueError("expected finite nonzero XYZ vector")
    return value / np.linalg.norm(value)


def rotate_vectors(quaternion, vectors):
    """Rotate broadcastable XYZ vectors by unit XYZW quaternions."""
    quaternion = np.asarray(quaternion)
    xyz = quaternion[..., :3]
    twice_cross = 2 * np.cross(xyz, vectors)
    return vectors + quaternion[..., 3:] * twice_cross + np.cross(xyz, twice_cross)


def inverse_rotate_vectors(quaternion, vectors):
    """Rotate broadcastable XYZ vectors by the inverse unit XYZW rotation."""
    conjugate = np.array(quaternion, copy=True)
    conjugate[..., :3] *= -1
    return rotate_vectors(conjugate, vectors)


# Oriented box fitting and intersection adapted from RoboWild (Apache-2.0).


@dataclass(frozen=True)
class OrientedBox:
    center: np.ndarray
    half: np.ndarray
    axes: np.ndarray


def axis_aligned_box(bounds):
    lower, upper = np.asarray(bounds)
    return OrientedBox((lower + upper) * 0.5, (upper - lower) * 0.5, np.eye(3, dtype=lower.dtype))


def obb_separations(a, b):
    """Projected gaps on the 15 separating axes of two oriented boxes."""
    offset = (b.center - a.center) @ a.axes
    rotation = a.axes.T @ b.axes
    absolute = np.abs(rotation) + 1e-8
    gaps_a = np.abs(offset) - (a.half + absolute @ b.half)
    gaps_b = np.abs(offset @ rotation) - (a.half @ absolute + b.half)

    cross = []
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            radius_a = a.half[i1] * absolute[i2, j] + a.half[i2] * absolute[i1, j]
            radius_b = b.half[j1] * absolute[i, j2] + b.half[j2] * absolute[i, j1]
            projection = abs(offset[i2] * rotation[i1, j] - offset[i1] * rotation[i2, j])
            cross.append(projection - (radius_a + radius_b))
    return np.concatenate((gaps_a, gaps_b, cross))


def obb_overlap_ratio(a, b):
    """Fraction of the first box's volume inside the second box."""
    volume = float(8 * a.half.prod())
    if volume < 1e-10 or (obb_separations(a, b) > 0).any():
        return 0.0
    return _obb_halfspace_overlap(a, b, volume)


def _obb_halfspace_overlap(a, b, volume_a):
    """Intersect both boxes around an interior point and measure the resulting hull."""
    planes = []
    for box in (a, b):
        for axis, extent in zip(box.axes.T, box.half, strict=True):
            projected = axis @ box.center
            planes.append(np.append(axis, -(extent + projected)))
            planes.append(np.append(-axis, -(extent - projected)))
    halfspaces = np.array(planes)
    normals, offsets = halfspaces[:, :-1], halfspaces[:, -1]
    norms = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    result = linprog(
        [0, 0, 0, -1],
        A_ub=np.hstack([normals, norms]),
        b_ub=-offsets,
        bounds=[(None, None), (None, None), (None, None), (0, None)],
        method="highs",
    )
    if not result.success:
        if result.status == 2:
            return 0.0
        raise RuntimeError(f"OBB overlap interior solve failed: {result.message}")
    if result.x[3] < 1e-8:
        return 0.0
    interior = result.x[:3]
    if np.any(normals @ interior + offsets > 1e-6):
        raise ArithmeticError("OBB overlap interior violates half-spaces.")
    vertices = HalfspaceIntersection(halfspaces, interior).intersections
    if len(vertices) < 4:
        return 0.0
    if not np.isfinite(vertices).all():
        raise ArithmeticError("OBB overlap returned nonfinite vertices.")
    if np.any(vertices @ normals.T + offsets > 1e-5):
        raise ArithmeticError("OBB overlap vertices violate half-spaces.")
    _, singular_values, _ = np.linalg.svd(vertices - vertices.mean(axis=0))
    if len(singular_values) < 3 or singular_values[2] < 1e-10:
        return 0.0
    volume = ConvexHull(vertices).volume
    volume_b = 8 * b.half.prod()
    if volume > min(volume_a, volume_b) * 1.01:
        raise ArithmeticError("OBB overlap exceeds box volume.")
    return min(volume / volume_a, 1.0)


def oriented_box_corners(box):
    """World positions of the box's eight corners."""
    signs = 2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1
    return (signs * box.half) @ box.axes.T + box.center


def fit_oriented_box(vertices):
    """Fit an oriented box to authored mesh vertices."""
    return _fit_local_box(vertices.dtype.str, vertices.tobytes())


@lru_cache(maxsize=32)
def _fit_local_box(dtype, data):
    vertices = np.frombuffer(data, dtype=dtype).reshape(-1, 3)
    points = np.asarray(vertices, dtype=np.float64)
    work = np.unique(np.round(points, decimals=9), axis=0)
    if len(work) >= 4:
        try:
            hull = ConvexHull(work)
            work = hull.points[hull.vertices]
        except QhullError:
            pass

    def log_volume(angles):
        rotated = work @ Rotation.from_euler("xyz", angles).as_matrix()
        extent = np.maximum(rotated.max(axis=0) - rotated.min(axis=0), 1e-12)
        return float(np.sum(np.log(extent)))

    result = differential_evolution(
        log_volume,
        [(-np.pi, np.pi)] * 3,
        seed=np.random.default_rng(0),
        maxiter=35,
        popsize=10,
        polish=False,
        atol=1e-5,
        tol=1e-5,
    )
    axes = Rotation.from_euler("xyz", result.x).as_matrix()
    rotated = points @ axes
    lower, upper = rotated.min(axis=0), rotated.max(axis=0)
    half = (upper - lower) * 0.5
    if np.any(half <= 1e-15):
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        return axis_aligned_box(np.stack((lower, upper)))
    return OrientedBox(axes @ ((upper + lower) * 0.5), half, axes)


def planar_distance(point, lower, upper):
    """XY distance from a point to the centre of the given bounds, in metres."""
    return np.linalg.norm(point[:2] - (lower[:2] + upper[:2]) / 2)


def xy_distance(a, b):
    """Horizontal distance in metres."""
    return np.linalg.norm(a[:2] - b[:2])


def aabb_gap(corners, lower, upper):
    """Largest signed separating gap between the bounds in metres."""
    return np.maximum(corners.min(0) - upper, lower - corners.max(0)).max()


def xy_radii(points, center=None):
    """Distances from an XY centre, in metres."""
    xy = points[:, :2]
    return np.linalg.norm(xy if center is None else xy - center, axis=1)


def pair_distances(first, second):
    """Pairwise Euclidean distances between points, in metres."""
    return np.linalg.norm(first[:, None] - second[None], axis=-1)


def vector_angle_deg(first, second):
    """Angle in degrees, or NaN if either vector has zero length."""
    lengths = np.linalg.norm(first) * np.linalg.norm(second)
    if lengths == 0:
        return np.nan
    cosine = np.dot(first, second) / lengths
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def footprint_areas(a, b):
    """Intersection and individual XY AABB areas, preserving the input precision."""
    lo, hi = a[:, :2]
    lower, upper = b[:, :2]
    intersection = np.maximum(np.minimum(hi, upper) - np.maximum(lo, lower), 0)
    return intersection.prod(), (hi - lo).prod(), (upper - lower).prod()


def quat_multiply(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    return np.concatenate(
        (aw * bv + bw * av + np.cross(av, bv), aw * bw - (av * bv).sum(axis=-1, keepdims=True)),
        axis=-1,
    )


def footprint_overlap(a, b):
    """XY intersection area divided by the smaller footprint area."""
    overlap = np.maximum(
        np.minimum(a[..., 1, :2], b[..., 1, :2]) - np.maximum(a[..., 0, :2], b[..., 0, :2]), 0
    )
    sizes = [np.maximum(bounds[..., 1, :2] - bounds[..., 0, :2], 0).prod(axis=-1) for bounds in (a, b)]
    smaller = np.minimum(*sizes)
    return overlap.prod(axis=-1) / np.where(smaller > 0, smaller, 1)


def inside_bounds(points, lower, upper):
    """Return one containment flag per point in closed, same-frame axis-aligned bounds."""
    return ((points >= lower) & (points <= upper)).all(axis=-1)


def bounds_overlap_ratio(subject, target, axes="xyz"):
    """Fraction of the subject AABB area or volume inside the target on selected axes."""
    if isinstance(axes, str):
        axes = axes.lower()
        if not axes or any(axis not in "xyz" for axis in axes):
            raise ValueError("check_axes must be a nonempty subset of xyz.")
        axes = ["xyz".index(axis) for axis in axes]
    intersection, extent = bounds_intersection(subject, target, axes)
    return intersection.prod(axis=-1) / (extent.prod(axis=-1) + 1e-8)


def bounds_intersection(subject_bounds, target_bounds, axes):
    """Intersected and original subject extents in the selected dimensions."""
    lower = np.maximum(subject_bounds[..., 0, axes], target_bounds[..., 0, axes])
    upper = np.minimum(subject_bounds[..., 1, axes], target_bounds[..., 1, axes])
    return np.maximum(upper - lower, 0), subject_bounds[..., 1, axes] - subject_bounds[..., 0, axes]


def pose_spans(history, steps):
    """Pairwise position distances (m) and rotation angles (rad) over the last steps + 1 poses."""
    poses = np.array(history[-steps - 1 :])
    p, q = poses[:, :3], poses[:, 3:]
    q = q / np.linalg.norm(q, axis=1)[:, None]
    distances = np.linalg.norm(p[:, None] - p[None], axis=-1)
    angles = 2 * np.arccos(np.clip(np.abs(q @ q.T), 0, 1))
    return distances, angles


def nodal_speed_quantile(velocity, quantile):
    """Quantile of node speeds in metres per second."""
    return np.quantile(np.linalg.norm(velocity, axis=1), quantile)


def region_geometry(entries):
    """Decode room-region polygons and their holes from the asset metadata."""
    polygons = [Polygon(item["exterior"], item.get("holes", ())) for item in entries]
    return shp.union_all(polygons) if polygons else Polygon()


def slab_projections(surface, lower, upper):
    """Project collision triangles clipped to a Z slab onto the XY plane."""
    triangles = surface.triangles
    low, high = surface.triangle_z
    across = (low <= upper) & (high >= lower)
    inside = (low >= lower) & (high <= upper)
    projection = [triangles[inside, :, :2]]
    triangles = triangles[across & ~inside]
    if not len(triangles):
        return projection
    next_vertex = np.roll(triangles, -1, axis=1)
    delta = next_vertex - triangles
    z = triangles[:, :, 2]
    rising = delta[:, :, 2] > 0
    # Keep each vertex and up to two plane crossings in edge order.
    levels = np.stack((np.where(rising, lower, upper), np.where(rising, upper, lower)), axis=-1)
    endpoints = next_vertex[:, :, 2]
    crosses = (levels > np.minimum(z, endpoints)[:, :, None]) & (
        levels < np.maximum(z, endpoints)[:, :, None]
    )
    fraction = (levels - z[:, :, None]) / np.where(delta[:, :, 2] != 0, delta[:, :, 2], 1)[:, :, None]
    intersections = triangles[:, :, None, :2] + fraction[:, :, :, None] * delta[:, :, None, :2]
    points = np.concatenate((triangles[:, :, None, :2], intersections), axis=2).reshape(-1, 9, 2)
    valid = np.concatenate((((z >= lower) & (z <= upper))[:, :, None], crosses), axis=2).reshape(-1, 9)
    counts = valid.sum(axis=1)
    for count in np.unique(counts[counts != 0]):
        rows = counts == count
        projection.append(points[rows][valid[rows]].reshape(-1, count, 2))
    return projection


def slab_ray_hits(surface, origin, directions, lower, distance):
    """Test horizontal rays against triangles anywhere between two world heights in metres."""
    endpoints = origin[:2] + directions * distance
    rays = shp.linestrings(np.stack((np.broadcast_to(origin[:2], endpoints.shape), endpoints), axis=1))
    hits = np.zeros(len(rays), dtype=bool)
    for points in slab_projections(surface, lower, origin[2]):
        if len(points):
            projected = shp.convex_hull(shp.multipoints(points))
            hits |= shp.intersects(rays[:, None], projected).any(axis=1)
    return hits


def chassis_footprint(robot, pose):
    """Place the chassis rectangle at an XYZ/XYZW base pose in world XY."""
    x0, y0, x1, y1 = robot.bounds_xy_m
    corners = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
    return shp.Polygon(transform_points(pose, corners)[:, :2])


def ground_approach_space(robot, pose, target, floor_z, support, support_body, support_z, name):
    """Reserve the ground approach up to the supporting surface's boundary and height."""
    front = robot.bounds_xy_m[2]
    front_edge = transform_points(pose, [[front, robot.bounds_xy_m[1], 0], [front, robot.bounds_xy_m[3], 0]])[
        :, :2
    ]
    edge = shp.get_coordinates(target)
    if target.geom_type == "Polygon":
        corners = np.asarray(target.exterior.coords)
        segments = np.stack((corners[:-1], corners[1:]), axis=1)
        middle = shp.Point(front_edge.mean(axis=0))
        distances = shp.distance(shp.linestrings(segments), middle)
        edge = segments[np.argmin(distances)]
    outline = shp.multipoints(np.vstack((front_edge, edge))).convex_hull
    corridor = outline.difference(chassis_footprint(robot, pose)).difference(target)
    ground_edge = support
    occupied = corridor.intersection(support_body)
    delta = np.asarray(target.centroid.coords[0]) - front_edge.mean(axis=0)
    if not occupied.is_empty and np.any(delta):
        # Sweep the body's outline toward the target. For each parallel approach
        # line, the ground reservation stops at the first piece of the body.
        lower, upper = np.asarray(corridor.bounds).reshape(2, 2)
        offset = delta * (np.linalg.norm(upper - lower) / np.linalg.norm(delta))
        ground_edge = support.union(_sweep_outline(occupied, offset))
    outside = shp.get_parts(corridor.difference(ground_edge))
    ground = shp.union_all(outside[shp.intersects(outside, shp.LineString(front_edge))])
    return ReservedSpace("approach_ground", ground, (floor_z, support_z), frozenset({name}))


def reserved_overlaps(space, surfaces):
    """Measure projected area, maximum inward depth and world Z interval per object."""
    lower, upper = space.height_range_m
    geometry = shp.set_precision(space.geometry, PRECISION_M)
    if upper - lower <= PRECISION_M or geometry.is_empty:
        return ()
    x0, y0, x1, y1 = geometry.bounds
    groups = defaultdict(list)
    for surface in surfaces:
        name = surface.owner or surface.name
        low = max(lower + PRECISION_M, surface.bounds[0, 2])
        high = min(upper - PRECISION_M, surface.bounds[1, 2])
        if name in space.excluded or low > high:
            continue
        bottom, top = surface.bounds
        if np.any(top[:2] < [x0, y0]) or np.any(bottom[:2] > [x1, y1]):
            continue
        overlap = _reservation_projection(surface, geometry, low, high)
        if not overlap.is_empty:
            z = _reservation_heights(surface, geometry, low, high)
            groups[name].append((overlap, *z))
    measurements = []
    for name, hits in sorted(groups.items()):
        overlap = shp.union_all([piece for piece, _, _ in hits], grid_size=PRECISION_M)
        measurements.append(
            Overlap(
                name,
                overlap.area,
                (min(low for _, low, _ in hits), max(high for _, _, high in hits)),
                _intrusion_depth(geometry, overlap),
            )
        )
    return tuple(measurements)


def projected_outline(surfaces, low, high):
    """Union the projected collision geometry in a world height interval in metres."""
    return shp.union_all([part.geometry for part in project_obstacles(surfaces, (low, high))])


def docking_spaces(robot_surfaces, floor_z, band_m):
    """Reserve each height slice of the docking bodies plus the chassis margin."""
    top = max(surface.bounds[1, 2] for surface in robot_surfaces)
    for low in np.arange(floor_z, top, band_m):
        band = (float(low), min(float(low + band_m), top))
        footprint = projected_outline(robot_surfaces, *band)
        if not footprint.is_empty:
            yield ReservedSpace("docking", footprint.buffer(MARGIN_M), band)


def project_obstacles(surfaces, height_range_m):
    """Project clipped collision meshes, grouped by object name, in a world Z interval in metres."""
    lower, upper = height_range_m
    groups = defaultdict(list)
    for surface in surfaces:
        parts = obstacle_parts((surface,), lower, upper)
        if parts:
            groups[surface.owner or surface.name].extend(parts)
    # Triangle vertices are quantized before this overlay. Preserve newly
    # computed edge intersections until the resulting navigation is rounded.
    return tuple(Obstacle(name, shp.union_all(parts), height_range_m) for name, parts in groups.items())


def navigation(floor, obstacles, radius, *, height_range_m=None):
    """Return connected base-centre polygons given XY geometry and clearances in metres."""
    # Round outward to preserve the required clearance between adjacent buffer vertices.
    clearance = radius / np.cos(np.pi / (4 * BUFFER_QUADRANT_SEGMENTS))
    legal = floor.buffer(-clearance, quad_segs=BUFFER_QUADRANT_SEGMENTS)
    shapes = [
        obstacle.geometry
        for obstacle in obstacles
        if height_range_m is None
        or obstacle.height_range_m is None
        or max(height_range_m[0], obstacle.height_range_m[0])
        <= min(height_range_m[1], obstacle.height_range_m[1])
    ]
    if shapes and not legal.is_empty:
        nearby = shp.STRtree(shapes).query(legal, predicate="dwithin", distance=clearance)
        blocked = shp.union_all(np.asarray(shapes, dtype=object)[nearby])
        legal = legal.difference(blocked.buffer(clearance, quad_segs=BUFFER_QUADRANT_SEGMENTS))
    parts = geometry_parts(shp.set_precision(legal, PRECISION_M), "Polygon")
    return tuple(sorted((part.normalize() for part in parts), key=lambda part: (-part.area, part.bounds)))


def route_connections(floor, obstacles, start, targets, radius, *, height_range_m=None):
    """Connect a point or stand zone to each target and diagnose single-obstacle removals."""
    obstacles = tuple(obstacles)
    targets = tuple(targets)
    if isinstance(start, shp.Geometry):
        start = RouteTarget("start", start)

    def compute(blockers):
        return navigation(floor, blockers, radius, height_range_m=height_range_m)

    def match(components, pending):
        valid = []
        for index, part in enumerate(components):
            origin = start.zone(part)
            if _has_stand(origin):
                valid.append((index, part))
        return {
            target.name: next((index for index, part in valid if _has_stand(target.zone(part))), None)
            for target in pending
        }

    components = compute(obstacles)
    matched = match(components, targets)
    missing = [target for target in targets if matched[target.name] is None]
    restored = defaultdict(list)
    if missing and obstacles:
        # A disconnected route on the empty floor cannot be restored by removing one object.
        possible = match(compute(()), missing)
        missing = [target for target in missing if possible[target.name] is not None]
        if missing:
            for name in sorted({obstacle.name for obstacle in obstacles}):
                without = compute(obstacle for obstacle in obstacles if obstacle.name != name)
                for target, component in match(without, missing).items():
                    if component is not None:
                        restored[target].append(name)
    return Navigation(
        components,
        tuple(
            Connection(name, index is not None, tuple(restored[name]), index)
            for name, index in matched.items()
        ),
    )


def stand_zone(target, reach, component):
    """Intersect a navigation component with the target's horizontal reach neighbourhood."""
    if reach <= 0:
        return shp.Polygon()
    return component.intersection(target.buffer(reach, quad_segs=BUFFER_QUADRANT_SEGMENTS))


def geometry_parts(geometry, kind):
    if geometry.geom_type == kind and not geometry.is_empty:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from geometry_parts(part, kind)


def obstacle_parts(surfaces, lower, upper):

    polygons = []
    for surface in surfaces:
        if surface.bounds[1, 2] < lower or surface.bounds[0, 2] > upper:
            continue
        parts = slab_projections(surface, lower, upper)
        if surface.convex:
            points = np.concatenate([p.reshape(-1, 2) for p in parts])
            if len(points):
                polygons.append(shp.multipoints(points).convex_hull)
            continue
        for rings in parts:
            if rings.shape[1] >= 2:
                # A clipped triangle is convex. Form its XY hull after quantizing
                # vertices so triangles collapsed by projection retain clean edges.
                points = np.rint(rings / PRECISION_M) * PRECISION_M
                projected = shp.convex_hull(shp.multipoints(points))
                polygons.extend(projected[shp.get_dimensions(projected) > 0])
    return polygons


def radial_profile_squared(points, profile):
    """Squared radial distances of points and the profile at their heights, in m²."""
    heights, radii = np.asarray(profile).T
    x, y, z = points.T
    return x * x + y * y, np.interp(z, heights, radii) ** 2


def polygon_crossing_coordinates(points, polygon):
    """Point XY, edge crossing X at point Y, and edge endpoint Y coordinates, in metres."""
    a = np.asarray(polygon)
    b = np.roll(a, 1, axis=0)
    x, y = points[:, 0, None], points[:, 1, None]
    dy = b[:, 1] - a[:, 1]
    intercept = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(dy != 0, dy, 1.0)
    return x, y, intercept, a[:, 1], b[:, 1]


def displacement_components(delta, direction):
    """Signed displacement along a unit direction and horizontal cross-track distance."""
    along = delta @ direction
    return along, np.linalg.norm((delta - along * direction)[:2])


def directed_displacement(delta, direction):
    """Signed displacement along a direction, in metres."""
    return (delta @ direction) / np.linalg.norm(direction)


def is_settled(speeds, linear_limit, angular_limit):
    """Require all linear speeds (m/s) and angular speeds (rad/s) at or below their limits."""
    linear, angular = speeds
    return np.all((linear <= linear_limit) & (angular <= angular_limit))


def _reservation_projection(surface, space, low, high):
    projected = shp.set_precision(shp.union_all(obstacle_parts((surface,), low, high)), PRECISION_M)
    overlap = space.intersection(projected)
    if (overlap.area > PRECISION_M**2 or overlap.length > PRECISION_M) and shp.relate_pattern(
        space, projected, "T********"
    ):
        return overlap
    return shp.GeometryCollection()


def _sweep_outline(geometry, offset):
    pieces = [geometry]
    for part in shp.get_parts(geometry):
        edges = shp.get_parts(part.boundary) if part.geom_type == "Polygon" else (part,)
        for edge in edges:
            points = shp.get_coordinates(edge)
            a, b = points[:-1], points[1:]
            strips = shp.polygons(np.stack((a, b, b + offset, a + offset), axis=1))
            pieces.extend(strips[shp.area(strips) > PRECISION_M**2])
    return shp.union_all(pieces, grid_size=PRECISION_M)


def _intrusion_depth(space, overlap):
    """Find the farthest overlap point from the nearest reservation boundary."""
    lower, upper = np.asarray(space.bounds).reshape(2, 2)
    lo, hi = 0.0, min(upper - lower) / 2
    while hi - lo > PRECISION_M:
        middle = (lo + hi) / 2
        if space.buffer(-middle, quad_segs=BUFFER_QUADRANT_SEGMENTS).intersects(overlap):
            lo = middle
        else:
            hi = middle
    return lo


def _reservation_heights(surface, space, lower, upper):
    """Bracket the actual overlapping heights to the precision of the XY geometry."""
    if space.covers(shp.box(*surface.bounds[:, :2].ravel())):
        return lower, upper
    lo, hi = lower, upper
    while hi - lo > PRECISION_M:
        middle = (lo + hi) / 2
        if _reservation_projection(surface, space, lower, middle).is_empty:
            lo = middle
        else:
            hi = middle
    first = lo
    lo, hi = lower, upper
    while hi - lo > PRECISION_M:
        middle = (lo + hi) / 2
        if _reservation_projection(surface, space, middle, upper).is_empty:
            hi = middle
        else:
            lo = middle
    return first, hi


def _has_stand(geometry):
    return not geometry.is_empty and (geometry.geom_type in ("Point", "MultiPoint") or geometry.area > 0)


def _critical_heights(mesh):
    """Return vertex levels at which components of a horizontal slice can appear, merge or split."""
    used, faces = np.unique(mesh.faces, return_inverse=True)
    faces = faces.reshape(-1, 3)
    z = mesh.vertices[used, 2]
    rank = np.empty(len(z), dtype=int)
    rank[np.argsort(z, kind="stable")] = np.arange(len(z))
    changes = np.zeros(len(z), dtype=int)
    for i in range(3):
        vertex, a, b = faces[:, [i, (i + 1) % 3, (i + 2) % 3]].T
        np.add.at(changes, vertex, (rank[a] < rank[vertex]) != (rank[b] < rank[vertex]))
    # At a regular vertex the ring of neighbors changes from below to above and back exactly once.
    return np.unique(z[changes != 2])
