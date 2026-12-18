"""Cloth materials, mesh import, self-contact and settling damping for Newton's cloth solvers.

Turns deformable task objects into Newton particles, triangles and hinges, reproducing the PhysX
behaviour the source assets were tuned for. Used by sim/physics/simulation.py and coupling.py.
"""

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from newton.usd import get_mesh
from pxr import UsdGeom, UsdShade

from sim.physics.usd import cloth_rest, prim_name, reference_stage, triangulate
from sim.utils import get
from sim.utils.geometry import inverse_transform_points, pair_distances, unit

from .solids import FABRIC_SLAB_PRESETS, add_soft_volume

SOFT_CONTACT_KE = 1e5  # N/m: rigid/cloth surface contact penalty.
CLOTH_FILTER_EPS = 1e-5  # PhysX surface self-collision filter epsilon, scaled by USD metersPerUnit.
CLOTH_SETTLING_DAMPING, CLOTH_SETTLING_THRESHOLD = 10.0, 0.1  # PhysX body defaults: 1/s and m/s.


@dataclass(frozen=True)
class ClothThresholds:
    """Default patch alignment and coverage limits for folds and flips."""

    orientation_cosine: float = 0.8
    flipped_fraction: float = 0.75
    unfolded_coverage: float = 0.88


@dataclass(frozen=True)
class ClothSurface:
    surface_area_m2: float
    projected_area_m2: float
    rest_area_m2: float
    normal_alignment: float

    def to_dict(self) -> dict:
        return {
            "surface_area_m2": self.surface_area_m2,
            "projected_area_m2": self.projected_area_m2,
            "rest_area_m2": self.rest_area_m2,
            "normal_alignment": self.normal_alignment,
        }


def cloth_surface(env, subject: str) -> ClothSurface:
    """Read a cloth node's surface and projected areas and alignment to its authored rest mesh."""
    points, _, rest, patches = cloth_state(env, subject)
    weights, cosines = triangle_alignment(rest, points, patches)
    return ClothSurface(
        float(np.linalg.norm(triangle_area_vectors(points, patches), axis=1).sum() / 2),
        cloth_projected_area(points, patches),
        float(weights.sum() / 2),
        float((weights * cosines).sum() / weights.sum()),
    )


@wp.kernel
def damp_settled_nodes(
    before: wp.array[wp.vec3],
    after: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    dt: float,
    velocity: wp.array[wp.vec3],
):
    particle = wp.tid()
    displacement = after[particle] - before[particle]
    threshold = CLOTH_SETTLING_THRESHOLD * dt
    if inverse_mass[particle] > 0.0 and wp.length_sq(displacement) < threshold * threshold:
        # PhysX finalizeVertexVelocity damps stored velocity after integrating positions.
        velocity[particle] *= 1.0 - wp.min(CLOTH_SETTLING_DAMPING * dt, 1.0)


def add_cloth(builder, task, *, visuals=False):
    """FEM rest triangles and authored folded positions retain the USD node order."""
    cloths, materials = [], []
    for obj in task.all_objects:
        if obj.kind != "deformable":
            continue
        stage = reference_stage(prim_name(obj.name), obj.usd_path, obj.pose, obj.scale)
        preset = get(obj.params, "cloth_material")
        slab = get(preset or (), "slab")
        if task.deformable_solver == "nedo" and (
            slab is not None or get(preset or (), "yield_angle") is not None
        ):
            raise ValueError(f"{obj.name}: nedo requires an elastic membrane")
        if slab is not None:
            if get(obj.params, "mount_vertices"):
                raise ValueError(f"{obj.name}: mount_vertices requires a surface mesh")
            mesh, contact = add_fabric_slab(builder, obj, stage, slab, preset=preset)
            materials.append(contact)
            cloths.append((obj.name, mesh))
            continue
        prim = next(p for p in stage.Traverse() if p.GetAttribute("omniphysics:restShapePoints"))
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3].T + matrix[:3, 3]
        if obj.nodal_positions:
            if len(obj.nodal_positions) != len(points):
                raise ValueError(f"{obj.name}: recorded nodes do not match the authored cloth mesh")
            points = np.asarray(obj.nodal_positions)
        rest = (
            np.asarray(prim.GetAttribute("omniphysics:restShapePoints").Get()) @ matrix[:3, :3].T
            + matrix[:3, 3]
        )
        if rest.shape != points.shape:
            raise ValueError(f"{obj.name}: rest and current meshes must share the same cloth nodes")
        triangles = triangulate(mesh)
        start = builder.particle_count
        visual = None
        if visuals and obj.visible and UsdGeom.PrimvarsAPI(prim).GetPrimvar("st"):
            surface, _, source_points = get_mesh(
                prim, load_uvs=True, compute_inertia=False, return_source_point_indices=True
            )
            if surface.texture is not None and surface.uvs is not None:
                visual = surface
        materials.append(
            add_vbd_membrane(builder, stage, prim, preset, points, rest, triangles, visual is not None)
        )
        if visual is not None:
            builder.add_deformable_visual_mesh(
                points[source_points],
                visual.indices,
                kind="particle",
                parent=start + source_points,
                uvs=visual.uvs,
                texture=visual.texture,
                label=obj.name,
            )
        builder.particle_q[start:] = [wp.vec3(*p) for p in points]
        mounted = get(obj.params, "mount_vertices", ())
        if mounted:
            if not obj.reference or not (task.deformable_solver == "nedo" or task.deformable_one_way):
                raise ValueError(
                    f"{obj.name}: a moving boundary needs a rigid reference and one-way coupling"
                )
            if len(set(mounted)) != len(mounted) or any(
                type(i) is not int or not 0 <= i < len(points) for i in mounted
            ):
                raise ValueError(f"{obj.name}: expected unique local vertex indices for the mount")
            for i in mounted:
                builder.particle_mass[start + i] = 0.0
        cloths.append((obj.name, (slice(start, builder.particle_count), rest, triangles)))
    if cloths:
        builder.color(include_bending=any(ke > 0.0 for ke, _ in builder.edge_bending_properties))
    return tuple(cloths), tuple(materials)


def add_vbd_membrane(builder, stage, prim, preset, points, rest, triangles, hide_surface):
    start, edge_start = builder.particle_count, len(builder.edge_indices)
    source_radius = prim.GetAttribute("physxCollision:restOffset").Get()
    detection_gap = prim.GetAttribute("physxCollision:contactOffset").Get() - source_radius
    if preset:
        radius = get(preset, "particle_radius")
        coefficients = tuple(
            get(preset, key) for key in ("areal_density", "tri_ke", "tri_ka", "tri_kd", "edge_ke", "edge_kd")
        )
        friction, contact_ke, contact_kd = (
            get(preset, key) for key in ("friction", "contact_ke", "contact_kd")
        )
        exclusion = get(preset, "rest_shape_contact_exclusion", 0.0)
    else:
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0].GetPrim()
        density, thickness, youngs, poissons, bending, friction = (
            material.GetAttribute("omniphysics:" + key).Get()
            for key in (
                "density",
                "surfaceThickness",
                "youngsModulus",
                "poissonsRatio",
                "surfaceBendStiffness",
                "dynamicFriction",
            )
        )
        radius = source_radius
        # VBD consumes two-dimensional Lamé coefficients in N/m.
        coefficients = (
            density * thickness,
            youngs * thickness / (2.0 * (1.0 + poissons)),
            youngs * thickness * poissons / (1.0 - poissons**2),
            0.0,
            0.0,
            0.0,
        )
        contact_ke, contact_kd = SOFT_CONTACT_KE, None
        exclusion = 2.0 * radius + CLOTH_FILTER_EPS * UsdGeom.GetStageMetersPerUnit(stage)
    margin = get(preset or (), "self_contact_margin", 2.0 * radius)
    gap = get(preset or (), "self_contact_gap", 2.0 * detection_gap)
    areal_density, tri_ke, tri_ka, tri_kd, edge_ke, edge_kd = coefficients
    builder.add_cloth_mesh(
        pos=wp.vec3(0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0),
        vertices=rest,
        indices=np.asarray(triangles).ravel(),
        density=areal_density,
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        tri_kd=tri_kd,
        edge_ke=edge_ke,
        edge_kd=edge_kd,
        particle_radius=radius,
        opacity=0.0 if hide_surface else None,
    )
    if preset:
        if get(preset, "flat_rest", True):
            builder.edge_rest_angle[edge_start:] = [0.0] * (len(builder.edge_indices) - edge_start)
    else:
        edges = np.asarray(builder.edge_indices[edge_start:])
        interior = np.all(edges[:, :2] >= 0, axis=1)
        a, b, c, d = rest[edges[interior] - start].transpose(1, 0, 2)
        length = np.linalg.norm(d - c, axis=1)
        areas = (
            np.linalg.norm(np.cross(c - a, d - a), axis=1) + np.linalg.norm(np.cross(d - b, c - b), axis=1)
        ) / 2.0
        dual_length = 2.0 * areas / (3.0 * length)
        # PhysX hinge energy uses B*h^3*length/dual_length; VBD multiplies edge_ke by length.
        properties = np.zeros((len(edges), 2))
        properties[interior, 0] = bending * thickness**3 / dual_length
        builder.edge_bending_properties[edge_start:] = [tuple(row) for row in properties]
        mass = next(
            (
                p.GetAttribute("omniphysics:mass").Get()
                for p in stage.Traverse()
                if p.GetAttribute("omniphysics:mass").HasAuthoredValueOpinion()
            ),
            0.0,
        )
        if mass <= 0.0:
            a, b, c = points[np.asarray(triangles)].transpose(1, 0, 2)
            mass = areal_density * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2.0
        # PhysX surface bodies distribute total mass uniformly over simulation vertices.
        builder.particle_mass[start:] = [mass / len(points)] * len(points)
    return friction, margin, gap, exclusion, contact_ke, contact_kd


def add_fabric_slab(builder, obj, stage, material, *, preset=()):
    """Import an authored tetrahedral fabric mesh and its recorded node state."""
    prim = next((p for p in stage.Traverse() if p.IsA(UsdGeom.TetMesh)), None)
    if prim is None:
        raise ValueError(f"{obj.name}: {material} requires a USD TetMesh")
    mesh = UsdGeom.TetMesh(prim)
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    rest = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3].T + matrix[:3, 3]
    tets = np.asarray(mesh.GetTetVertexIndicesAttr().Get())
    if np.linalg.det(matrix[:3, :3]) < 0.0:
        tets = tets[:, (0, 1, 3, 2)]
    start, tri_start = builder.particle_count, len(builder.tri_indices)
    add_soft_volume(builder, newton.TetMesh(rest, tets), material, label=obj.name, preset=preset)
    if obj.nodal_positions:
        if len(obj.nodal_positions) != len(rest):
            raise ValueError(f"{obj.name}: recorded nodes do not match the authored cloth mesh")
        builder.particle_q[start:] = [wp.vec3(*point) for point in obj.nodal_positions]
    triangles = np.asarray(builder.tri_indices[tri_start:]) - start
    slab = get(preset, "fabric_slab", get(FABRIC_SLAB_PRESETS, material))
    _, thickness, _, radius = slab if slab is not None else (None, 0.0, None, 0.002)
    contact_settings = (0.25, 2.0 * radius, 2.0 * radius, 1.5 * thickness, 1e4, 10.0)
    return (slice(start, builder.particle_count), rest, triangles), contact_settings


def cloth_support_shapes(builder, shapes):
    """Give VBD world-space contact geometry for a fixed rigid fixture."""
    supports = []
    flag = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    for shape in shapes:
        body = builder.shape_body[shape]
        if body < 0 or not builder.shape_flags[shape] & flag:
            continue
        supports.append(
            builder.add_shape(
                body=-1,
                type=builder.shape_type[shape],
                xform=builder.body_q[body] * builder.shape_transform[shape],
                scale=builder.shape_scale[shape],
                src=builder.shape_source[shape],
                is_static=True,
                cfg=newton.ModelBuilder.ShapeConfig(
                    is_visible=False,
                    has_shape_collision=False,
                    mu=builder.shape_material_mu[shape],
                    margin=builder.shape_margin[shape],
                ),
                label=f"{builder.shape_label[shape]}/cloth_support",
            )
        )
        builder.shape_flags[shape] &= ~flag
    return tuple(supports)


def prepare_cloth_support(builder, task, objects):
    for index, (name, bodies, joints, shapes) in enumerate(objects):
        obj = task.object(name)
        if obj.fixed and obj.kind == "rigid":
            objects[index] = (name, bodies, joints, shapes + cloth_support_shapes(builder, shapes))


def cloth_mounts(model, task, objects, cloths):
    """Resolve a membrane's kinematic boundary in its supporting body's initial local frame (m)."""
    vertices, bodies, offsets = [], [], []
    for name, (span, _, _) in cloths:
        obj = task.object(name)
        indices = get(obj.params, "mount_vertices", ())
        if not indices:
            continue
        owner = next((links for key, links, _, _ in objects if key == obj.reference), ())
        if len(owner) != 1:
            raise ValueError(f"{name}: mount reference {obj.reference!r} must have one rigid body")
        ids = np.asarray(indices) + span.start
        local = inverse_transform_points(model.body_q.numpy()[owner[0]], model.particle_q.numpy()[ids])
        vertices.extend(ids)
        bodies.extend([owner[0]] * len(ids))
        offsets.extend(local)
    if not vertices:
        return None
    return (
        wp.array(vertices, dtype=int, device=model.device),
        wp.array(bodies, dtype=int, device=model.device),
        wp.array(np.asarray(offsets), dtype=wp.vec3, device=model.device),
    )


def settle_cloth(model, cloths, state, out, dt):
    wp.launch(
        damp_settled_nodes,
        dim=cloths[-1][1][0].stop,
        inputs=[state.particle_q, out.particle_q, model.particle_inv_mass, dt],
        outputs=[out.particle_qd],
        device=model.device,
    )


@wp.func
def closest_triangle_point(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Triangle Voronoi regions (Ericson, Real-Time Collision Detection, §5.1.5).
    ab, ac = b - a, c - a
    d1, d2 = wp.dot(ab, p - a), wp.dot(ac, p - a)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    d3, d4 = wp.dot(ab, p - b), wp.dot(ac, p - b)
    if d3 >= 0.0 and d4 <= d3:
        return b
    d5, d6 = wp.dot(ab, p - c), wp.dot(ac, p - c)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 >= d3 and d5 >= d6:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    inv = 1.0 / (va + vb + vc)
    return a + (vb * inv) * ab + (vc * inv) * ac


@wp.kernel
def check_displacement(
    points: wp.array[wp.vec3], reference: wp.array[wp.vec3], limit: float, rebuild: wp.array[int]
):
    node = wp.tid()
    delta = wp.abs(points[node] - reference[node])
    if not wp.isfinite(delta) or wp.max(delta) >= limit:
        wp.atomic_max(rebuild, 0, 1)


def contact_kernels(edge_pair):
    @wp.func
    def distance(points: wp.array[wp.vec3], indices: wp.array2d[int], owner: int, other: int, epsilon: float):
        if wp.static(edge_pair):
            a, b = indices[owner, 2], indices[owner, 3]
            c, d = indices[other, 2], indices[other, 3]
            return wp.closest_point_edge_edge(points[a], points[b], points[c], points[d], epsilon)[2]
        else:
            p = points[owner]
            a, b, c = indices[other, 0], indices[other, 1], indices[other, 2]
            return wp.length(closest_triangle_point(p, points[a], points[b], points[c]) - p)

    @wp.kernel
    def gather(
        tree: wp.uint64,
        points: wp.array[wp.vec3],
        rest: wp.array[wp.vec3],
        indices: wp.array2d[int],
        exclusion: float,
        radius: float,
        epsilon: float,
        filtered: wp.array[int],
        starts: wp.array[int],
        candidates: wp.array2d[int],
        counts: wp.array[int],
        overflow: wp.array[int],
    ):
        owner = wp.tid()
        if wp.static(edge_pair):
            a, b = indices[owner, 2], indices[owner, 3]
            lower, upper = wp.min(points[a], points[b]), wp.max(points[a], points[b])
        else:
            lower, upper = points[owner], points[owner]
        query = wp.bvh_query_aabb(tree, lower - wp.vec3(radius), upper + wp.vec3(radius))
        other, count = wp.int32(0), wp.int32(0)
        while wp.bvh_query_next(query, other):
            if wp.static(edge_pair):
                c, d = indices[other, 2], indices[other, 3]
                if (a == c or a == d) or (b == c or b == d):  # noqa: SIM109 - Warp kernel
                    continue
            else:
                if owner == indices[other, 0] or owner == indices[other, 1] or owner == indices[other, 2]:
                    continue
            if filtered:
                begin, end = starts[owner], starts[owner + 1]
                if begin < end:
                    slot = wp.lower_bound(filtered, begin, end, other)
                    if slot < end and filtered[slot] == other:
                        continue
            if distance(rest, indices, owner, other, epsilon) < exclusion:
                continue
            if count < candidates.shape[1]:
                candidates[owner, count] = other
            else:
                wp.atomic_max(overflow, 0, 1)
            count += 1
        counts[owner] = count

    @wp.kernel
    def evaluate(
        points: wp.array[wp.vec3],
        indices: wp.array2d[int],
        candidates: wp.array2d[int],
        counts: wp.array[int],
        radius: float,
        epsilon: float,
        offsets: wp.array[int],
        pairs: wp.array[int],
        found: wp.array[int],
        minima: wp.array[float],
        overflow: wp.array[int],
    ):
        owner = wp.tid()
        start, end = offsets[owner], offsets[owner + 1]
        count = wp.int32(0)
        # Keep the running minimum independent of the fixed acceptance radius in Warp SSA.
        nearest = wp.float32(radius)
        for slot in range(counts[owner]):
            other = candidates[owner, slot]
            separation = distance(points, indices, owner, other, epsilon)
            if separation < radius:
                nearest = wp.min(nearest, separation)
                if start + count < end:
                    record = 2 * (start + count)
                    pairs[record] = owner
                    pairs[record + 1] = other
                elif wp.static(edge_pair):
                    wp.atomic_max(overflow, 2, 1)
                else:
                    wp.atomic_max(overflow, 0, 1)
                count += 1
        found[owner] = count
        minima[owner] = nearest

    return gather, evaluate


class SurfacePairSearch:
    def __init__(self, detector, edges):
        model = detector.model
        self.device = model.device
        name = "edge_colliding_edges" if edges else "vertex_colliding_triangles"
        self.indices = model.edge_indices if edges else model.tri_indices
        self.tree = detector.bvh_edges if edges else detector.bvh_tris
        self.filtered = detector.edge_filtering_list if edges else detector.vertex_triangle_filtering_list
        self.starts = (
            detector.edge_filtering_list_offsets if edges else detector.vertex_triangle_filtering_list_offsets
        )
        self.gather, self.evaluate = EDGE_KERNELS if edges else VERTEX_KERNELS
        self.epsilon = detector.edge_edge_parallel_epsilon
        self.outputs = tuple(
            getattr(detector, name + suffix) for suffix in ("_offsets", "", "_count", "_min_dist")
        )
        self.size = self.outputs[2].size
        self.counts = wp.empty(self.size, dtype=int, device=self.device)
        self.candidates = wp.empty((self.size, 128), dtype=int, device=self.device)
        self.overflow = wp.zeros(1, dtype=int, device=self.device)
        self.native_overflow = detector.resize_flags

    def refresh(self, points, rest, exclusion, radius):
        self.overflow.zero_()
        wp.launch(
            self.gather,
            self.size,
            inputs=[
                self.tree.id,
                points,
                rest,
                self.indices,
                exclusion,
                radius,
                self.epsilon,
                self.filtered,
                self.starts,
                self.candidates,
                self.counts,
                self.overflow,
            ],
            device=self.device,
            block_dim=16,
        )

    def detect(self, points, radius):
        self.outputs[1].fill_(-1)
        wp.launch(
            self.evaluate,
            self.size,
            inputs=[
                points,
                self.indices,
                self.candidates,
                self.counts,
                radius,
                self.epsilon,
                *self.outputs,
                self.native_overflow,
            ],
            device=self.device,
            block_dim=16,
        )


VERTEX_KERNELS = contact_kernels(False)
EDGE_KERNELS = contact_kernels(True)


class ClothContactCache:
    """Reuse broad-phase candidates while the motion of both primitives fits the padding."""

    def __init__(self, solver, radius):
        self.native = solver.trimesh_collision_detector
        self.rest = solver.particle_q_rest
        self.exclusion = solver.particle_rest_shape_contact_exclusion_radius
        self.radius = radius
        self.padding = 0.6 * radius
        self.reference = wp.full_like(self.rest, wp.vec3(wp.inf))
        self.changed = wp.zeros(1, dtype=int, device=self.rest.device)
        self.vertices = SurfacePairSearch(self.native, False)
        self.edges = SurfacePairSearch(self.native, True)
        self.points = self.rest

    def invalidate(self):
        self.reference.fill_(wp.vec3(wp.inf))

    def rebuild(self, points):
        self.native.rebuild(points)
        self.invalidate()

    def refit(self, points):
        self.points = points
        self.changed.zero_()
        # Both AABBs can move. Leave a little slack at the floating-point boundary.
        wp.launch(
            check_displacement,
            points.size,
            inputs=[points, self.reference, self.padding * 0.49, self.changed],
            device=points.device,
        )
        wp.capture_if(self.changed, self._refresh)

    def _refresh(self):
        self.native.refit(self.points)
        wp.copy(self.reference, self.points)
        for search in (self.vertices, self.edges):
            search.refresh(self.points, self.rest, self.exclusion, self.radius + self.padding)

    def vertex_triangle_collision_detection(
        self, max_query_radius, min_query_radius=0.0, min_distance_filtering_ref_pos=None
    ):
        self.native.triangle_colliding_vertices_min_dist.fill_(max_query_radius)
        self._detect(
            self.vertices,
            self.native.vertex_triangle_collision_detection,
            max_query_radius,
            min_query_radius,
            min_distance_filtering_ref_pos,
        )

    def edge_edge_collision_detection(
        self, max_query_radius, min_query_radius=0.0, min_distance_filtering_ref_pos=None
    ):
        self._detect(
            self.edges,
            self.native.edge_edge_collision_detection,
            max_query_radius,
            min_query_radius,
            min_distance_filtering_ref_pos,
        )

    def _detect(self, search, native_detect, radius, exclusion, reference):
        def native():
            self.native.refit(self.points)
            native_detect(radius, exclusion, reference)

        if radius != self.radius or exclusion != self.exclusion or reference is not self.rest:
            native()
        else:
            wp.capture_if(search.overflow, native, lambda: search.detect(self.points, radius))


def cloth_state(env, subject):
    """Cloth positions, velocities, rest positions, and triangles."""
    points, velocity, rest, triangles = env.physics.cloth(subject)
    return points.numpy(), velocity.numpy(), rest, triangles


def triangle_area_vectors(points, patches):
    """Twice the oriented area vector of each triangle, in square metres."""
    triangles = points[patches]
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def triangle_alignment(initial, current, patches):
    """Rest double areas and cosines between rest and current triangle normals."""
    a, b = triangle_area_vectors(initial, patches), triangle_area_vectors(current, patches)
    weights = np.linalg.norm(a, axis=1)
    cosines = np.sum(a * b, axis=1) / (
        np.maximum(weights, 1e-8) * np.maximum(np.linalg.norm(b, axis=1), 1e-8)
    )
    return weights, cosines


def cloth_footprint(env, subject):
    """Area of the cloth's world-XY bounding rectangle, in square metres."""
    return float(np.ptp(env.cloth_positions(subject)[:, :2], axis=0).prod())


def cloth_projected_area(points, patches):
    """EmbodiGrade's triangle union on a 32 x 32 grid, filtered by triangle XY bounds."""
    if len(patches) == 0:
        return 0.0
    xy = points[:, :2]
    lower, extent = xy.min(0), np.ptp(xy, axis=0)
    box_area = extent.prod()
    if box_area == 0:
        return 0.0
    samples = (np.arange(32) + 0.5) / 32
    gx = samples * extent[0] + lower[0]
    gy = samples * extent[1] + lower[1]
    extent64 = np.asarray(extent, dtype=np.float64)
    lower64 = np.asarray(lower, dtype=np.float64)
    pad = 5e-4 * extent64 + 1e-6 * float(np.max(extent64)) + 1e-9 * (np.abs(lower64) + 1.0)
    occupied = np.zeros((32, 32), dtype=bool)
    for chunk in np.array_split(patches, max(1, int(np.ceil(len(patches) / 2048)))):
        t = points[chunk, :2]
        t0 = t[:, 0]
        a, b = t[:, 1] - t0, t[:, 2] - t0
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        valid = np.abs(det) > 1e-10
        if not valid.any():
            continue
        t, t0, a, b, det = t[valid], t0[valid], a[valid], b[valid], det[valid]
        divisor = det.astype(np.result_type(det.dtype, 1), copy=False)
        a64 = a.astype(np.float64, copy=False)
        b64 = b.astype(np.float64, copy=False)
        det_exact = a64[:, 0] * b64[:, 1] - a64[:, 1] * b64[:, 0]
        area_bound = (np.abs(a64[:, 0]) + np.abs(a64[:, 1])) * (np.abs(b64[:, 0]) + np.abs(b64[:, 1]))
        safe = (np.abs(det_exact) > 1e-4 * area_bound) & (
            np.abs(divisor - det_exact) <= 1e-4 * np.abs(det_exact)
        )
        tmin = t.min(axis=1) - pad
        tmax = t.max(axis=1) + pad
        ix0 = np.where(safe, np.searchsorted(gx, tmin[:, 0], side="left"), 0)
        ix1 = np.where(safe, np.searchsorted(gx, tmax[:, 0], side="right"), 32)
        iy0 = np.where(safe, np.searchsorted(gy, tmin[:, 1], side="left"), 0)
        iy1 = np.where(safe, np.searchsorted(gy, tmax[:, 1], side="right"), 32)
        counts = np.maximum(ix1 - ix0, 0) * np.maximum(iy1 - iy0, 0)
        nonempty = counts > 0
        if not nonempty.any():
            continue
        c = counts[nonempty]
        tri_idx = np.repeat(np.flatnonzero(nonempty), c)
        offsets = np.arange(len(tri_idx)) - np.repeat(np.cumsum(c) - c, c)
        ny_rep = np.repeat((iy1 - iy0)[nonempty], c)
        ix = np.repeat(ix0[nonempty], c) + offsets // ny_rep
        iy = np.repeat(iy0[nonempty], c) + offsets % ny_rep
        dx = gx[ix] - t0[tri_idx, 0]
        dy = gy[iy] - t0[tri_idx, 1]
        d = divisor[tri_idx]
        u = (dx * b[tri_idx, 1] - dy * b[tri_idx, 0]) / d
        v = (a[tri_idx, 0] * dy - a[tri_idx, 1] * dx) / d
        hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        occupied[ix[hit], iy[hit]] = True
    return float(occupied.mean() * box_area)


def closest_pad_points(points, triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    delta = points[:, None] - a
    projection = points[:, None] - (delta * normal).sum(-1, keepdims=True) * normal
    relative = projection - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    u, v = (
        (relative * ab).sum(-1) * cc - (relative * ac).sum(-1) * bb,
        (relative * ac).sum(-1) * aa - (relative * ab).sum(-1) * bb,
    )
    inside = (u >= 0) & (v >= 0) & (u + v <= aa * cc - bb * bb)
    candidates = [projection]
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        fraction = np.clip(((points[:, None] - start) * edge).sum(-1) / (edge * edge).sum(-1), 0, 1)
        candidates.append(start + fraction[..., None] * edge)
    candidates = np.stack(candidates, axis=2)
    distances = ((points[:, None, None] - candidates) ** 2).sum(-1)
    distances[:, :, 0] = np.where(inside, distances[:, :, 0], np.inf)
    index = distances.reshape(len(points), -1).argmin(-1)
    closest = candidates.reshape(len(points), -1, 3)[np.arange(len(points)), index]
    return np.linalg.norm(points - closest, axis=1), closest


def cloth_patch_area_ratio(initial, current, patches):
    """Ratio of current to initial surface area for the selected patches."""
    return np.linalg.norm(triangle_area_vectors(current, patches), axis=1).sum() / max(
        np.linalg.norm(triangle_area_vectors(initial, patches), axis=1).sum(), 1e-8
    )


def projected_extent_ratios(initial, current, axes, minimum_extent):
    """Current-to-initial extents along the given axes."""
    return [np.ptp(current @ axis) / max(np.ptp(initial @ axis), minimum_extent) for axis in axes]


def skill_cloth_orientation(initial, current, patches, threshold, *, reversed=False):
    """Measure the area fraction of cloth patches with the requested face orientation."""
    weights, cosines = triangle_alignment(initial, current, patches)
    return (weights * ((-cosines if reversed else cosines) >= threshold)).sum() / weights.sum()


def skill_flip_reference(p, initial, patches):
    """Find originally horizontal patches and the two cloth extent axes."""
    normal = unit(get(p, "surface_normal", (0, 0, 1)))
    hinge = unit(get(p, "flip_axis", (1, 0, 0)))
    vectors = triangle_area_vectors(initial, patches)
    horizontal = np.abs(vectors @ normal) >= get(p, "horizontal_normal_cosine", 0.70) * np.linalg.norm(
        vectors, axis=1
    )
    oriented = np.asarray(get(p, "orientation_patches", patches[horizontal]), dtype=int)
    return oriented, (hinge, unit(np.cross(normal, hinge)))


def skill_cloth_flipped(p, initial, points, patches, axes):
    """Check overturned area and preserve the cloth footprint along both planar axes."""
    defaults = ClothThresholds()
    flipped = skill_cloth_orientation(
        initial,
        points,
        patches,
        abs(get(p, "orientation_cosine_threshold", defaults.orientation_cosine)),
        reversed=True,
    )
    area = cloth_patch_area_ratio(initial, points, patches)
    extents = projected_extent_ratios(initial, points, axes, 1e-8)
    lateral = initial @ axes[1]
    left = lateral > (lateral.min() + lateral.max()) / 2
    landed_lateral = points @ axes[1]
    return (
        flipped >= get(p, "minimum_flipped_patch_fraction", defaults.flipped_fraction)
        and landed_lateral[left].mean() < landed_lateral[~left].mean()
        and get(p, "minimum_surface_area_ratio", 0.5) <= area <= get(p, "maximum_surface_area_ratio", 1.5)
        and all(
            get(p, "minimum_planar_extent_ratio", 0.7)
            <= extent
            <= get(p, "maximum_planar_extent_ratio", 1.35)
            for extent in extents
        )
    )


def skill_fold_reference(p, initial, patches):
    """Partition the material by its initial crease and retain each side's flat patches."""
    axis = unit(get(p, "fold_axis", (1, 0, 0)))
    direction = unit(get(p, "fold_direction", (0, 1, 0)))
    normal = unit(direction - (direction @ axis) * axis)
    plane = np.stack((axis, normal), axis=1)
    center = np.asarray(get(p, "fold_center", (initial.min(0) + initial.max(0)) / 2))
    signed = (initial - center) @ normal
    maximum = get(p, "maximum_overlap_points", 1024)
    halves = []
    for mask in (signed >= 0, signed < 0):
        indices = np.flatnonzero(mask)
        sampled = np.linspace(0, len(indices) - 1, min(len(indices), maximum)).round().astype(int)
        halves.append(indices[sampled])
    vectors = triangle_area_vectors(initial, patches)
    horizontal = np.abs(vectors[:, 2]) >= 0.70 * np.linalg.norm(vectors, axis=1)
    patch_halves = tuple(
        patches[mask.all(1) & horizontal] for mask in (signed[patches] >= 0, signed[patches] <= 0)
    )
    return plane, tuple(halves), patch_halves


def skill_cloth_folded(p, initial, points, plane, halves, patch_halves, *, direction):
    """Check overlap and size of a fold with the requested moving material half."""
    initial_plane = initial @ plane
    initial_span = np.ptp(initial_plane, axis=0)
    current = points @ plane
    a, b = (current[half] for half in halves)
    distances = pair_distances(a, b)
    tolerance = get(p, "overlap_tolerance_m", 0.035)
    overlap = min((distances.min(0) <= tolerance).mean(), (distances.min(1) <= tolerance).mean())
    if overlap < get(p, "minimum_overlap_coverage", 0.8):
        return False
    min_width = get(p, "minimum_width_ratio", 0.75)
    max_width = get(p, "maximum_width_ratio", 1.5)
    min_length = get(p, "minimum_folded_length_ratio", 0.42)
    max_length = get(p, "maximum_folded_length_ratio", 0.72)
    defaults = ClothThresholds()
    cosine = get(p, "orientation_cosine_threshold", defaults.orientation_cosine)
    min_flipped = get(p, "minimum_flipped_patch_fraction", defaults.flipped_fraction)
    min_preserved = get(p, "minimum_preserved_patch_fraction", 0.75)
    options = (
        ((patch_halves[0], patch_halves[1], halves[1]), (patch_halves[1], patch_halves[0], halves[0]))
        if direction == "either"
        else ((patch_halves[1], patch_halves[0], halves[0]),)
    )
    for moving, stationary, stationary_indices in options:
        aligned = _align_fold_plane(initial_plane, current, stationary_indices)
        width, length = np.ptp(aligned, axis=0) / initial_span
        if (
            min_width <= width <= max_width
            and min_length <= length <= max_length
            and skill_cloth_orientation(initial, points, moving, cosine, reversed=True) >= min_flipped
            and skill_cloth_orientation(initial, points, stationary, cosine) >= min_preserved
        ):
            return True
    return False


def skill_unfold_reference(env, subject, patches):
    """Identify both original material halves from the authored rest coordinates."""
    rest = cloth_rest(str(env.task.object(subject).usd_path))
    signed = rest[:, 1] - (rest[:, 1].min() + rest[:, 1].max()) / 2
    return tuple(patches[mask.all(1)] for mask in (signed[patches] >= 0, signed[patches] <= 0))


def skill_cloth_spread(p, rest, points, patches, halves, rest_area):
    """Check unfolded area, projected overlap, and original orientation of both halves."""
    vectors = triangle_area_vectors(points, patches)
    area = np.linalg.norm(vectors, axis=1).sum() / 2
    union = cloth_projected_area(points, patches)
    overlap = 1 - union / (np.abs(vectors[:, 2]).sum() / 2)
    aligned = min(skill_cloth_orientation(rest, points, half, 0.85) for half in halves)
    return (
        0.90 <= area / rest_area <= 1.10
        and union / rest_area >= get(p, "minimum_unfolded_coverage", ClothThresholds().unfolded_coverage)
        and overlap <= get(p, "maximum_overlap_fraction", 0.08)
        and aligned >= get(p, "minimum_normal_aligned_fraction", 0.90)
    )


def _align_fold_plane(initial_plane, current_plane, stationary):
    """Undo in-plane yaw of the stationary half so fold extents follow the cloth's own crease axes."""
    s0 = initial_plane[stationary]
    s1 = current_plane[stationary]
    s0c = s0 - s0.mean(axis=0)
    s1c = s1 - s1.mean(axis=0)
    cross = s1c.T @ s0c
    theta = float(np.arctan2(cross[1, 0] - cross[0, 1], cross[0, 0] + cross[1, 1]))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rotation = np.array(((cos_t, -sin_t), (sin_t, cos_t)))
    return current_plane @ rotation
