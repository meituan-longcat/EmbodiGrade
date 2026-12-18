"""Material sampling, colliders and rheology for Newton's implicit MPM.

Turns particle groups and liquids into MPM particles, builds rigid colliders for the grid and sets
per-particle rheology. Used by sim/physics/simulation.py and solvers/fluid.py.
"""

from collections import Counter
from dataclasses import dataclass

import newton
import numpy as np
import trimesh
import warp as wp
from newton._src.solvers.implicit_mpm.implicit_mpm_model import _get_shape_mesh as shape_mesh

from sim.utils import REPO, get
from sim.utils.artifact_cache import array_digest, cached_artifact
from sim.utils.geometry import inverse_transform_points, transform_points, xy_radii
from sim.world.privileged import points_in_frame, rigid_group_members

MPM_VOXEL = 0.005  # m: 5 mm grid with particle-level projection against thin walls.
MPM_SPACING = MPM_VOXEL / 2  # m: eight initial material samples per grid cell.
MPM_CAVITY_RAYS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1))  # sides and floor.
MPM_DENSITY = 1000.0  # kg/m³: water when the authored material omits density.
MPM_VISCOSITY = 0.01  # Pa s: legacy particle groups without a material.
MPM_TENSILE_RATIO = 1.0  # Dimensionless tensile limit for those legacy particle groups.


@dataclass(frozen=True)
class ParticleThresholds:
    """Default walls and rim tolerances in metres for vessel measurements."""

    wall_m: float = 0.0005
    cylinder_rim_m: float = 0.02


@dataclass(frozen=True)
class ContainedParticles:
    container: str
    count: int
    volume_m3: float | None


@dataclass(frozen=True)
class ParticlePopulation:
    count: int
    active_count: int
    volume_m3: float | None
    containers: tuple[ContainedParticles, ...]

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "active_count": self.active_count,
            "volume_m3": self.volume_m3,
            "containers": [
                {"id": item.container, "count": item.count, "volume_m3": item.volume_m3}
                for item in self.containers
            ],
        }


def particle_layout(env, name):
    """Read the solver particle count and initial material volume in cubic metres."""
    points, _, volume = env.physics.particles(name)
    return len(points), volume


def particle_flags(env, name):
    """Read Newton flags in the named group's particle order."""
    span, _ = get(env.physics.particle_groups, name)
    return env.physics.model.particle_flags[span].numpy()


def particle_population(env, name, parents=()) -> ParticlePopulation:
    """Read total and active sample counts, with volume apportioned to their assigned containers."""
    if (members := rigid_group_members(env, name)) is not None:
        return ParticlePopulation(len(members), len(members), None, ())
    points, _, volume = env.physics.particles(name)
    count = len(points)
    active = (
        int(env.physics.liquid_activity(name).sum())
        if any(group.name == name for group in env.task.liquids)
        else count
    )
    unit_volume = volume / count
    containers = tuple(
        ContainedParticles(parent, size, unit_volume * size)
        for parent, size in sorted(Counter(parent for parent in parents if parent is not None).items())
    )
    return ParticlePopulation(count, active, unit_volume * active, containers)


def add_particles(builder, task, objects):
    """Sample authored liquid volume; legacy balls contribute volume, never rigid bodies."""
    groups = []
    for group in task.groups + task.liquids:
        density = get(group.params, "density", MPM_DENSITY)
        authored_positions = get(group.params, "positions")
        if authored_positions is not None:
            points = np.asarray(authored_positions, dtype=np.float32).reshape(-1, 3)
            if not len(points):
                raise ValueError(f"empty authored liquid region: {group.name}")
            spacing = get(group.params, "particle_spacing")
            start = builder.particle_count
            builder.add_particles(
                pos=points,
                vel=np.zeros_like(points),
                mass=np.full(len(points), density * spacing**3),
                radius=np.full(len(points), spacing / 2),
            )
            groups.append((group.name, (slice(start, builder.particle_count), len(points) * spacing**3)))
            continue
        volume, radius = get(group.params, "volume"), get(group.params, "radius")
        axes = [np.arange(-v / 2 + MPM_SPACING / 2, v / 2, MPM_SPACING) for v in group.size]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        if radius is not None:
            points = points[np.linalg.norm(points[:, :2], axis=1) < radius]
        # Clip the authored region to the cavity, excluding wall material before filling.
        reference = task.object(group.reference)
        bodies = next(v[1] for v in objects if v[0] == group.reference)
        parts = [
            trimesh.Trimesh(transform_points(builder.body_q[b], m.vertices), m.indices.reshape(-1, 3))
            for b in bodies
            for _, m in (body_mesh(builder, b),)
        ]
        material = trimesh.util.concatenate(parts)
        material.vertices = inverse_transform_points(reference.pose, material.vertices)
        points = cavity_points(material, points + group.center)
        count = min(round(volume / MPM_SPACING**3), len(points))
        if not count:
            raise ValueError(f"empty liquid cavity: {group.name}")
        points = points[np.lexsort((points[:, 0], points[:, 1], points[:, 2]))[:count]]
        points = transform_points(task.object(group.reference).pose, points)
        start = builder.particle_count
        # ImplicitMPM uses cube volume 8r³; preserve total volume and mass exactly.
        builder.add_particles(
            pos=points,
            vel=np.zeros_like(points),
            mass=np.full(len(points), density * volume / len(points)),
            radius=np.full(len(points), np.cbrt(volume / len(points)) / 2),
        )
        groups.append((group.name, (slice(start, builder.particle_count), float(volume))))
    return tuple(groups)


def partition_body_meshes(model, body, *, ids=None):
    """Partition particle-colliding shapes into unioned closed volumes and separate open surfaces."""
    kinds, poses, scales, flags, bodies = (
        v.numpy() if isinstance(v, wp.array) else np.asarray(v)
        for v in (getattr(model, "shape_" + key) for key in ("type", "transform", "scale", "flags", "body"))
    )
    if ids is None:
        ids = np.flatnonzero((bodies == body) & (flags & int(newton.ShapeFlags.COLLIDE_PARTICLES) != 0))
    else:
        ids = np.asarray(ids, dtype=int)
    parts = []
    for i in ids:
        convex = kinds[i] == int(newton.GeoType.CONVEX_MESH)
        kind = newton.GeoType.MESH if convex else newton.GeoType(int(kinds[i]))
        source = shape_mesh(model, int(i), kind, wp.vec3(*scales[i]))
        vertices = transform_points(np.asarray(poses[i], dtype=float), source.vertices)
        indices = np.asarray(source.indices).reshape(-1, 3)
        parts.append((vertices, indices, convex))

    def close():
        meshes = [m.convex_hull if hull else m for v, i, hull in parts for m in (trimesh.Trimesh(v, i),)]
        volumes, vol_indices, surfaces = [], [], []
        for idx, mesh in enumerate(meshes):
            if mesh.is_volume:
                volumes.append(mesh)
                vol_indices.append(idx)
            elif len(mesh.faces):
                surfaces.append((idx, mesh.vertices, mesh.faces.ravel()))
        volume_data = None
        if volumes:
            unioned = trimesh.boolean.union(volumes, engine="manifold") if len(volumes) > 1 else volumes[0]
            volume_data = (vol_indices[0], unioned.vertices, unioned.faces.ravel())
        return volume_data, tuple(surfaces)

    volume_data, surface_data = cached_artifact(
        "partitioned-collider",
        tuple((array_digest(v), array_digest(i), bool(hull)) for v, i, hull in parts),
        close,
        files=(__file__, REPO / "sim/utils/geometry.py"),
        packages=("trimesh", "manifold3d", "numpy", "scipy"),
    )
    volume_mesh = (
        (int(ids[volume_data[0]]), newton.Mesh(volume_data[1], volume_data[2], compute_inertia=False))
        if volume_data is not None
        else None
    )
    surface_meshes = tuple(
        (int(ids[idx]), newton.Mesh(v, f, compute_inertia=False)) for idx, v, f in surface_data
    )
    return ids, volume_mesh, surface_meshes


def body_mesh(model, body):
    """Union closed volumes in a collider and retain authored open surfaces."""
    ids, volume_entry, surface_entries = partition_body_meshes(model, body)
    meshes = ([volume_entry[1]] if volume_entry is not None else []) + [m for _, m in surface_entries]
    if len(meshes) == 1:
        return ids, meshes[0]
    parts = [trimesh.Trimesh(m.vertices, np.asarray(m.indices).reshape(-1, 3), process=False) for m in meshes]
    combined = trimesh.util.concatenate(parts)
    return ids, newton.Mesh(combined.vertices, combined.faces.ravel(), compute_inertia=False)


def cavity_points(material, points):
    """Region samples outside the filled wall voxels and enclosed by the walls on every cavity ray.

    Voxel filling at half the particle spacing dominates fluid scene builds; the result depends only on the
    reference-frame material and the samples, so it is cached by their exact bytes like ``body_mesh``.
    """

    def sample():
        valid = ~material.voxelized(MPM_SPACING / 2).fill().is_filled(points)
        for direction in MPM_CAVITY_RAYS:
            ids = np.flatnonzero(valid)
            valid[ids] &= material.ray.intersects_any(points[ids], np.tile(direction, (len(ids), 1)))
        return points[valid]

    return cached_artifact(
        "cavity",
        tuple(map(array_digest, (material.vertices, material.faces, points))),
        sample,
        files=(__file__,),
        packages=("trimesh", "numpy", "scipy", "embreex", "rtree"),
    )


def configure_fluid_materials(model, task, groups):
    """Resolve liquid viscosity in Pa s and preserve legacy particle-group rheology."""
    model.mpm.friction.zero_()
    model.mpm.tensile_yield_ratio.fill_(MPM_TENSILE_RATIO)
    model.mpm.yield_stress.zero_()
    model.mpm.viscosity.fill_(MPM_VISCOSITY)
    for group in task.groups + task.liquids:
        material = get(group.params, "mpm")
        if not material and group.kind == "liquid":
            # A free surface cannot sustain tensile gauge pressure. Honour the
            # region's own viscosity even when it has no named material preset.
            material = (("tensile_yield_ratio", 0.0), ("viscosity", MPM_VISCOSITY))
        if material:
            span, _ = get(groups, group.name)
            for field, value in material:
                if field == "viscosity":
                    value = get(group.params, field, value)
                getattr(model.mpm, field)[span].fill_(value)


def particle_group_spec(env, name):
    """Authored specification for a particle or liquid group."""
    return next(group for group in env.task.groups + env.task.liquids if group.name == name)


def particle_velocities(env, name):
    return env.particle_velocities(name)


def particle_coordinates(env, group, target):
    """Particle positions in the target frame, in metres."""
    return points_in_frame(env, env.particle_positions(group), target)


def _profile_wall_distances(radial, z, profile_radii, profile_heights):
    """Nearest distance to the piecewise-linear vessel wall in a radial section."""
    meridian = np.c_[radial, z]
    distances = []
    for i in range(len(profile_heights) - 1):
        start = np.array((profile_radii[i], profile_heights[i]))
        end = np.array((profile_radii[i + 1], profile_heights[i + 1]))
        segment = end - start
        projection = np.clip((meridian - start) @ segment / (segment @ segment), 0, 1)
        distances.append(np.linalg.norm(meridian - start - projection[:, None] * segment, axis=1))
    return np.min(distances, axis=0)


def contained_particle_count(env, name, target, profile, points, *, mask=None, check_wall=False, grain=False):
    """Count particles inside a vessel with the authored collision profile."""
    if mask is not None:
        if len(mask) != len(points):
            raise ValueError("Liquid particle identities changed after scene reset")
        points = points[mask]
    if not len(points):
        return 0
    local = points_in_frame(env, points, target)
    z = local[:, 2]
    floor, rim = get(profile, "floor_z_m"), get(profile, "rim_z_m")
    samples = get(profile, "wall_samples", ())
    zs = [floor, *(z for z, _ in samples)]
    rs = [get(profile, "floor_radius_m"), *(r for _, r in samples)]
    for zk, rk in (
        ("lower_transition_z_m", "lower_transition_radius_m"),
        ("upper_transition_z_m", "rim_radius_m"),
        ("wall_top_z_m", "wall_top_radius_m"),
    ):
        if get(profile, zk) is not None:
            zs.append(get(profile, zk))
            rs.append(get(profile, rk))
    zs.append(rim)
    rs.append(get(profile, "rim_radius_m"))
    radius = np.interp(z, zs, rs)
    radii = np.zeros(len(points))
    tolerance = get(profile, "containment_tolerance_m", ParticleThresholds().wall_m) if check_wall else 0.0
    if check_wall:
        members = rigid_group_members(env, name)
        if members:
            lo, hi = env.bounds_local(members[0])
            radii[:] = np.max(hi - lo) / 2
        elif grain:
            *_, volume = env.physics.particles(name)
            radii[:] = np.cbrt(volume / len(points)) / 2
        wall_ok = _profile_wall_distances(xy_radii(local), z, rs, zs) >= radii - tolerance
    else:
        wall_ok = True
    return int(
        np.count_nonzero(
            (z - radii >= floor - tolerance)
            & (z + radii <= rim + tolerance)
            & (xy_radii(local) <= radius + tolerance)
            & wall_ok
        )
    )


def scaled_particle_count(env, group, count):
    """Convert an authored count to the equivalent number of solver particles."""
    initial = len(env.physics.particles(group)[0])
    spec = particle_group_spec(env, group)
    return count * initial / (spec.count or initial)
