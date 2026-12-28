"""Shared USD scene authoring, geometry and Newton import.

Every USD asset entering a simulation is composed and repaired here in memory so add_usd yields a valid
model; source USD files are never written.
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import newton
import numpy as np
import shapely as shp
import warp as wp
from newton.usd import SchemaResolverNewton, SchemaResolverPhysx, get_mesh
from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils, Vt
from scipy.spatial import ConvexHull, QhullError

from sim.utils import REPO
from sim.utils.artifact_cache import cached_artifact, file_digest
from sim.utils.geometry import (
    IDENTITY,
    PRECISION_M,
    Surface,
    geometry_parts,
    solid_barrel_hull,
    transform,
    transform_points,
)

CONVEX_CACHE = REPO / "cache/convex"
RIGID_FRICTION, RIGID_RESTITUTION = 0.5, 0.1  # PhysX material fallback for unbound USD colliders.

GRID_M = 0.02
FLOOR_HEIGHT_BIN_M = 0.02
FLOOR_MAX_SLOPE_DEGREES = 5
MIN_FLOOR_AREA_M2 = 0.8
FLOOR_JOIN_M = 0.05
STOREY_SEPARATION_M = 1.8
WALL_MIN_HEIGHT_M = 0.65
WALL_MIN_AREA_M2 = 0.04
WALL_EDGE_DISTANCE_M = 0.08
WALL_FACE_TOLERANCE = 0.35
WALL_MARGIN_M = 0.005
MIN_FLOOR_RESULT_M2 = 0.5
ROOF_MIN_HEIGHT_M = 2.1
ROOF_MAX_HEIGHT_M = 5.5
ROOF_MIN_PANEL_M2 = 1.0
ROOF_MIN_PANEL_FRACTION = 0.03
ROOF_MIN_COVERAGE = 0.80
OPEN_FLOOR_MIN_WIDTH_M = 1.0
SURFACE_PURPOSES = (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


@dataclass(frozen=True)
class Floor:
    height: float
    geometry: shp.Geometry


def _fit_sphere(points):
    """Return the enclosing sphere for a full spherical mesh within vertex precision."""
    if len(points) < 4:
        return None
    origin = points.mean(axis=0)
    vertices = points - origin
    scale = np.linalg.norm(vertices, axis=1).max()
    if scale == 0:
        return None
    vertices /= scale
    terms = np.column_stack((2 * vertices, np.ones(len(vertices))))
    fit, _, rank, _ = np.linalg.lstsq(terms, np.einsum("ij,ij->i", vertices, vertices), rcond=None)
    offsets = vertices - fit[:3]
    radii = np.linalg.norm(offsets, axis=1)
    radius = radii.max()
    precision = 32 * np.finfo(np.float32).eps * radius
    if rank != 4 or np.ptp(radii) > precision or np.linalg.norm(fit[:3]) <= precision:
        return None
    # The sphere is the minimum enclosure only if its center lies inside the hull.
    try:
        if (ConvexHull(offsets).equations[:, -1] >= 0).any():
            return None
    except QhullError:
        return None
    return origin + fit[:3] * scale, radius * scale


class _UsdModelBuilder(newton.ModelBuilder):
    separated_collision_visuals: frozenset[str] = frozenset()

    def __getstate__(self):
        # Solver declarations include process-local callbacks. Persist their
        # imported values, and reconstruct the declarations when reading them.
        state = vars(self).copy()
        attributes = state.pop("custom_attributes")
        registered = model_builder().custom_attributes
        values = {}
        for key, attr in attributes.items():
            rows = attr.values
            # Warp generates vector types such as vec5 locally in a factory.
            # Store components and use the registered dtype when restoring them.
            if wp.types.type_is_vector(attr.dtype) and "<locals>" in attr.dtype.__qualname__:
                if isinstance(rows, dict):
                    rows = {index: None if value is None else tuple(value) for index, value in rows.items()}
                elif rows is not None:
                    rows = [None if value is None else tuple(value) for value in rows]
            values[key] = rows
        declarations = {key: attr for key, attr in attributes.items() if key not in registered}
        return state, values, declarations

    def __setstate__(self, snapshot):
        state, values, declarations = snapshot
        attributes = model_builder().custom_attributes
        attributes.update(declarations)
        for key, value in values.items():
            attr = attributes[key]
            if wp.types.type_is_vector(attr.dtype) and "<locals>" in attr.dtype.__qualname__:
                if isinstance(value, dict):
                    value = {
                        index: None if components is None else attr.dtype(*components)
                        for index, components in value.items()
                    }
                elif value is not None:
                    value = [None if components is None else attr.dtype(*components) for components in value]
            attr.values = value
        self.__dict__.update(state)
        self.custom_attributes = attributes

    def approximate_meshes(self, method="convex_hull", shape_indices=None, *args, **kwargs):
        if kwargs.get("keep_visual_shapes") and self.separated_collision_visuals:
            for index in shape_indices:
                if self.shape_label[index] in self.separated_collision_visuals:
                    self.shape_flags[index] &= ~int(newton.ShapeFlags.VISIBLE)
        if method != "bounding_sphere":
            return super().approximate_meshes(method, shape_indices, *args, **kwargs)
        if shape_indices is None:
            shape_indices = [
                index
                for index, kind in enumerate(self.shape_type)
                if kind == newton.GeoType.MESH and self.shape_flags[index] & newton.ShapeFlags.COLLIDE_SHAPES
            ]
        # USD mesh import splits vertices at UV and normal seams. Their mean biases
        # the default sphere center, shifting its support line away from the COM.
        spheres = []
        for index in shape_indices:
            mesh = self.shape_source[index]
            if isinstance(mesh, newton.Mesh):
                points = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(self.shape_scale[index])
                sphere = _fit_sphere(points)
                if sphere is not None:
                    spheres.append((index, self.shape_transform[index], *sphere))
        remeshed = super().approximate_meshes(method, shape_indices, *args, **kwargs)
        for index, mesh_transform, center, radius in spheres:
            if index in remeshed:
                offset = wp.transform(wp.vec3(*center), wp.quat_identity())
                self.shape_transform[index] = mesh_transform * offset
                self.shape_scale[index] = (radius, 0.0, 0.0)
                self.shape_collision_radius[index] = radius
        return remeshed


def model_builder():
    """Newton builder carrying the custom attributes of every solver a scene may use."""
    builder = _UsdModelBuilder()
    for solver in (
        newton.solvers.SolverMuJoCo,
        newton.solvers.SolverImplicitMPM,
        newton.solvers.SolverSteel,
        newton.solvers.SolverVBD,
    ):
        solver.register_custom_attributes(builder)
    return builder


def usd_dependencies(path):
    """Resolve and fingerprint the root, sublayers, references and external assets."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    paths = sorted(
        {
            Ar.SplitPackageRelativePathOuter(str(source))[0]
            for source in (path, *(layer.realPath for layer in layers), *assets)
        }
    )
    return tuple((source, file_digest(source)) for source in paths), tuple(sorted(unresolved))


def cached_usd_builder(stage, path, inputs, prepare, *, files=()):
    """Cook one authored USD import into a CPU builder before assembling the scene."""
    device = wp.get_device()

    def build():
        builder = model_builder()
        prepare(builder)
        builder.prepare_convex_support()
        return builder

    return cached_artifact(
        stage,
        (usd_dependencies(path), device.arch, inputs),
        build,
        files=(__file__, REPO / "sim/utils/geometry.py", REPO / "tools/installation/engine.patch", *files),
        packages=(
            "newton",
            "warp-lang",
            "usd-core",
            "coacd",
            "mujoco",
            "numpy",
            "scipy",
            "pillow",
            "manifold3d",
            "shapely",
        ),
    )


def append_usd_builder(builder, imported):
    """Merge an independent USD import, including world-joint filters across the boundary."""
    first_shape = builder.shape_count
    builder.add_builder(imported)
    collide = newton.ShapeFlags.COLLIDE_SHAPES
    static = [[], []]
    for shape in builder.body_shapes[-1]:
        if builder.shape_flags[shape] & collide:
            static[shape >= first_shape].append(shape)
    for body, joint in builder.joint_children.get(-1, ()):
        if builder.joint_collision_filter_parent[joint]:
            for shape in builder.body_shapes[body]:
                if builder.shape_flags[shape] & collide:
                    for other in static[shape < first_shape]:
                        builder.add_shape_collision_filter_pair(shape, other)


def import_asset(builder, name, stage, visuals=False, **kwargs):
    """``visuals`` also imports render geometry (textured meshes) for viewers; simulation leaves it off."""
    b, j, s = builder.body_count, builder.joint_count, builder.shape_count
    defaults = builder.default_shape_cfg
    builder.default_shape_cfg = replace(defaults, mu=RIGID_FRICTION, restitution=RIGID_RESTITUTION)
    try:
        if visuals:
            normalize_preview_meshes(stage)
            normalize_mesh_normals(stage)
            preview_clear_glass(stage)
            builder.separated_collision_visuals = separate_collision_visuals(stage)
        imported = builder.add_usd(
            stage,
            schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx()],
            load_visual_shapes=visuals,
            load_static_visual_shapes=visuals,
            **kwargs,
        )
        _particle_collision_surfaces(builder, stage, imported["path_body_map"])
        if builder.separated_collision_visuals:
            for index in range(s, builder.shape_count):
                if builder.shape_label[index] in builder.separated_collision_visuals:
                    builder.shape_flags[index] &= ~int(newton.ShapeFlags.VISIBLE)
    finally:
        builder.default_shape_cfg = defaults
        builder.separated_collision_visuals = frozenset()
    return (
        name,
        tuple(range(b, builder.body_count)),
        tuple(range(j, builder.joint_count)),
        tuple(range(s, builder.shape_count)),
    )


def _particle_collision_surfaces(builder, stage, body_paths):
    """Replace a body's particle contact with its explicitly authored surface."""
    cache = UsdGeom.XformCache()
    bodies = set()
    for prim in stage.Traverse():
        if prim.GetAttribute("eva:particleCollisionSurface").Get() is not True:
            continue
        if not prim.IsA(UsdGeom.Mesh) or not _has_surface(UsdGeom.Mesh(prim)):
            raise ValueError(f"{prim.GetPath()}: particleCollisionSurface requires a nonempty Mesh.")
        owner = _owning_body(prim, body_paths)
        body = body_paths[str(owner.GetPath())]
        if body in bodies:
            raise ValueError(f"{owner.GetPath()}: expected at most one particle collision surface.")
        bodies.add(body)
        local = (
            cache.GetLocalToWorldTransform(prim)
            * cache.GetLocalToWorldTransform(owner).RemoveScaleShear().GetInverse()
        )
        source = get_mesh(prim, compute_inertia=False, load_visual_materials=False)
        vertices = np.asarray([local.Transform(Gf.Vec3d(*map(float, vertex))) for vertex in source.vertices])
        indices = source.indices.reshape(-1, 3)
        if local.GetDeterminant3() < 0:
            indices = indices[:, (0, 2, 1)]
        for shape in builder.body_shapes[body]:
            builder.shape_flags[shape] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        builder.add_shape_mesh(
            body,
            mesh=newton.Mesh(vertices, indices.ravel(), compute_inertia=False),
            cfg=replace(
                builder.default_shape_cfg,
                density=0.0,
                has_shape_collision=False,
                has_particle_collision=True,
                is_visible=False,
            ),
            label=f"{prim.GetPath()}/__particle_surface",
        )


def import_room(builder, stage, visuals):
    # Blender exports empty mesh placeholders and collision proxies whose faces
    # collapse to a line. Keep their transform/children. Neither has a surface.
    builder.add_custom_attribute(
        newton.ModelBuilder.CustomAttribute(
            name="room_compound", frequency=newton.Model.AttributeFrequency.SHAPE, dtype=wp.int32, default=-1
        )
    )
    for index, prim in enumerate(stage.Traverse()):
        if not prim.IsA(UsdGeom.Mesh) or not (visuals or prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        if not _has_surface(UsdGeom.Mesh(prim)):
            prim.SetTypeName("Xform")
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        elif UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexDecomposition":
            # All cooked pieces inherit this source collider's body and material.
            prim.CreateAttribute("newton:room_compound", Sdf.ValueTypeNames.Int).Set(index)
    _, _, _, shapes = import_asset(builder, "room", stage, visuals=visuals)
    bake_mesh_reflections(builder, shapes)


def _has_surface(mesh):
    counts = mesh.GetFaceVertexCountsAttr().Get()
    if not counts:
        return False
    points, indices = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
    start = 0
    for count in counts:
        if count >= 3:
            a = Gf.Vec3d(points[indices[start]])
            edge = None
            for i in range(start + 1, start + count):
                offset = Gf.Vec3d(points[indices[i]]) - a
                if edge is None:
                    if offset.GetLength() > 0:
                        edge = offset
                elif Gf.Cross(edge, offset).GetLength() > 0:
                    return True
        start += count
    return False


def hide_prims(root, paths, *, deactivate=False):
    """Apply per-prim visibility overrides on the composed stage."""
    stage = root.GetStage()
    for path in paths:
        prim = editable_prim(stage, root.GetPath().AppendPath(path))
        imageable = UsdGeom.Imageable(prim)
        if not imageable:
            raise ValueError(f"{root.GetPath()} has no imageable prim at {path}")
        imageable.MakeInvisible()
        if deactivate:
            prim.SetActive(False)


def reference_stage(
    name: str, usd_path, pose, scale=None, actor_pose=False, *, invisible_prims=()
) -> Usd.Stage:
    """Reference an asset and replace its root transform, as EmbodiGrade's spawner does."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = stage.DefinePrim(f"/{name}", "Xform")
    prim.GetReferences().AddReference(str(usd_path))
    select_newton_variant(prim)
    hide_prims(prim, invisible_prims, deactivate=True)
    set_pose(prim, asset_pose(usd_path, pose, scale) if actor_pose else pose, scale)
    stage.SetDefaultPrim(prim)
    return stage


def attached_frame(obj, path, labels, bodies, *, require_mesh=False):
    """Return the live body index and body-local pose of an authored USD frame."""
    stage = reference_stage(obj.name, obj.usd_path, IDENTITY, obj.scale, actor_pose=True)
    prim = stage.GetPrimAtPath(f"/{obj.name}/{path}")
    if not prim or (require_mesh and not prim.IsA(UsdGeom.Mesh)):
        raise ValueError(f"Invalid frame on {obj.name}: {path}")
    paths = {labels[i]: i for i in bodies}
    body = _owning_body(prim, paths)
    cache = UsdGeom.XformCache()
    local = (
        cache.GetLocalToWorldTransform(prim)
        * cache.GetLocalToWorldTransform(body).RemoveScaleShear().GetInverse()
    )
    rotation = local.RemoveScaleShear().ExtractRotationQuat()
    return paths[str(body.GetPath())], (
        *local.ExtractTranslation(),
        *rotation.GetImaginary(),
        rotation.GetReal(),
    )


def _owning_body(prim, paths):
    body = prim
    while body and str(body.GetPath()) not in paths:
        body = body.GetParent()
    if not body:
        raise ValueError(f"No simulated body owns {prim.GetPath()}")
    return body


def compose_room(stage, usd_path, room_path, shared=(), furniture_variants=()):
    """Keep the authored room and shared resources, including joints outside the asset's default prim."""
    stage.GetRootLayer().subLayerPaths.append(str(usd_path))
    room = stage.GetPrimAtPath(room_path)
    if not room:
        raise ValueError(f"{usd_path} has no room at {room_path}")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath(room.GetPath().GetPrefixes()[0]))
    parent = room.GetParent()
    for name in shared:
        if not parent.GetChild(name):
            raise ValueError(f"{usd_path} has no shared prim at {parent.GetPath()}/{name}")
    for sibling in parent.GetChildren():
        if sibling != room and sibling.GetName() not in shared:
            sibling.SetActive(False)
    for name, selections in furniture_variants:
        furniture = stage.GetPrimAtPath(room.GetPath().AppendPath(f"furniture/{name}"))
        if not furniture:
            raise ValueError(f"{room_path}/furniture has no room behavior target {name!r}")
        for key, value in selections:
            variant = furniture.GetVariantSet(key)
            if value not in variant.GetVariantNames() or not variant.SetVariantSelection(value):
                raise ValueError(f"{furniture.GetPath()} has no {key!r} variant {value!r}")
    # A world joint can live outside the room hierarchy (for example a wall-mounted shelf).
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            targets = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
            if any(
                not stage.GetPrimAtPath(path) or not stage.GetPrimAtPath(path).IsActive() for path in targets
            ):
                prim.SetActive(False)
    return room


def select_newton_variant(prim):
    """Compose a SimReady asset's authored Newton physics and geometry together."""
    sets = prim.GetVariantSets()
    if "Enabled" not in sets.GetVariantSet("Newton").GetVariantNames():
        return
    for name in ("Newton", "PhysX", "MuJoCo", "Genesis"):
        variant = sets.GetVariantSet(name)
        selection = "Enabled" if name == "Newton" else "Disabled"
        if selection in variant.GetVariantNames():
            variant.SetVariantSelection(selection)


def prepare_articulation(stage):
    """Give each connected USD tree a root and preserve loop closures as constraints."""
    prims = tuple(Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()))
    bodies = rigid_bodies(prims)
    paths = tuple(body.GetPath() for body in bodies)
    components = list(range(len(bodies)))
    attached, children, joined, loops = set(), set(), set(), set()
    edges = tuple(
        (j, rigid_owner(j.GetBody0Rel(), paths), rigid_owner(j.GetBody1Rel(), paths))
        for j in active_joints(prims)
    )
    incoming = tuple(child for _, parent, child in edges if parent >= 0)
    for joint, parent, child in sorted(edges, key=lambda edge: incoming.count(edge[2]) > 1):
        # A zero-capacity USD drive exerts no effort at any position or velocity.
        # Import its axis as passive. MuJoCo cannot compile a [0, 0] actuator range.
        for drive in UsdPhysics.DriveAPI.GetAll(joint.GetPrim()):
            if drive.GetMaxForceAttr().Get() == 0.0:
                joint.GetPrim().RemoveAPI(UsdPhysics.DriveAPI, drive.GetMaxForceAttr().SplitName()[1])
        pair = tuple(sorted((parent, child)))
        if pair in loops:
            joint.CreateExcludeFromArticulationAttr(True)
        if parent == child == -1 or pair in joined:
            continue
        joined.add(pair)
        if parent < 0 or child < 0:
            body = max(parent, child)
            component = components[body]
            closes = component in attached
            attached.add(component)
        else:
            a, b = components[parent], components[child]
            closes = a == b or (a in attached and b in attached)
            if not closes:
                components = [a if component == b else component for component in components]
                if b in attached:
                    attached.add(a)
                children.add(child)
        if closes:
            loops.add(pair)
            joint.CreateExcludeFromArticulationAttr(True)

    jointed = {i for _, parent, child in edges for i in (parent, child) if i >= 0}
    covered = set()
    for root in (p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)):
        path = root.GetPath()
        if path in paths:
            covered.add(components[paths.index(path)])
            continue
        ownership = {c for p, c in zip(paths, components, strict=True) if p.HasPrefix(path)}
        ownership.update(
            components[max(parent, child)]
            for joint, parent, child in edges
            if max(parent, child) >= 0 and joint.GetPath() == path
        )
        if len(ownership) > 1:
            root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        else:
            covered.update(ownership)
    for component in sorted(set(components) - covered):
        members = tuple(i for i, c in enumerate(components) if c == component)
        if not jointed.intersection(members):
            continue
        root = next((i for i in members if i not in children), members[0])
        UsdPhysics.ArticulationRootAPI.Apply(bodies[root])
    return tuple(body for i, body in enumerate(bodies) if i not in children)


def active_joints(prims):
    for prim in prims:
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            if joint.GetJointEnabledAttr().Get() and not joint.GetExcludeFromArticulationAttr().Get():
                yield joint


def joint_index(builder, joints, name):
    return next(j for j in joints if builder.joint_label[j].rsplit("/", 1)[-1] == name)


def lock_joints(root, positions):
    """Bake locked scalar coordinates into fixed USD joints in the instance layer."""
    stage = root.GetStage()
    joints = tuple(UsdPhysics.Joint(p) for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint))
    links = tuple(
        (parent, child)
        for joint in joints
        if joint.GetJointEnabledAttr().Get()
        for parent in joint.GetBody0Rel().GetTargets()
        for child in joint.GetBody1Rel().GetTargets()
    )
    for name, position in positions:
        joint = next(joint for joint in joints if joint.GetPrim().GetName() == name)
        prim = joint.GetPrim()
        scalar = (
            UsdPhysics.PrismaticJoint(prim)
            if prim.IsA(UsdPhysics.PrismaticJoint)
            else UsdPhysics.RevoluteJoint(prim)
        )
        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if len(parent) != 1 or len(child) != 1:
            raise ValueError(f"Locked joint {name!r} must connect two rigid bodies")
        axis = Gf.Vec3d.Axis("XYZ".index(scalar.GetAxisAttr().Get()))
        motion = Gf.Matrix4d(1.0)
        if prim.IsA(UsdPhysics.PrismaticJoint):
            motion.SetTranslate(axis * position)
        else:
            motion.SetRotate(Gf.Rotation(axis, math.degrees(position)))
        frame = motion * _joint_frame(joint, 0)
        cache = UsdGeom.XformCache()
        world = cache.GetLocalToWorldTransform
        child_world = world(stage.GetPrimAtPath(child[0]))
        desired = _joint_frame(joint, 1).GetInverse() * frame * world(stage.GetPrimAtPath(parent[0]))
        delta = child_world.GetInverse() * desired
        descendants = [child[0]]
        for link in descendants:
            for source, target in links:
                if source == link:
                    if target in descendants:
                        raise ValueError(f"Locked joint {name!r} requires an acyclic link tree")
                    descendants.append(target)
        bodies = [stage.GetPrimAtPath(p) for p in sorted(descendants, key=lambda p: p.pathElementCount)]
        # Keep the USD body poses consistent with the joint frames for collision and visual import.
        poses = [world(body) * delta for body in bodies]
        for body, pose in zip(bodies, poses, strict=True):
            cache.Clear()
            xform = UsdGeom.Xformable(body)
            reset = xform.GetResetXformStack()
            xform.MakeMatrixXform().Set(pose if reset else pose * world(body.GetParent()).GetInverse())
            xform.SetResetXformStack(reset)
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(frame.ExtractTranslation()))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(frame.ExtractRotationQuat()))
        for schema in prim.GetAppliedSchemas():
            if schema.startswith("PhysicsDriveAPI:"):
                prim.RemoveAPI(UsdPhysics.DriveAPI, schema.split(":", 1)[1])
        prim.SetTypeName("PhysicsFixedJoint")


def _joint_frame(joint, side):
    position = (joint.GetLocalPos0Attr() if side == 0 else joint.GetLocalPos1Attr()).Get()
    rotation = (joint.GetLocalRot0Attr() if side == 0 else joint.GetLocalRot1Attr()).Get()
    return Gf.Matrix4d().SetRotate(Gf.Quatd(rotation)).SetTranslateOnly(Gf.Vec3d(position))


def rigid_bodies(prims):
    return tuple(
        p
        for p in prims
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetAttribute("physics:rigidBodyEnabled").Get() is not False
    )


def actor_roots(prims):
    bodies = rigid_bodies(prims)
    paths = tuple(body.GetPath() for body in bodies)
    children = {
        rigid_owner(joint.GetBody1Rel(), paths)
        for joint in active_joints(prims)
        if rigid_owner(joint.GetBody0Rel(), paths) >= 0
    }
    return tuple(body for i, body in enumerate(bodies) if i not in children)


def rigid_owner(rel, paths):
    """Resolve a joint target on either a rigid body or one of its descendants."""
    targets = rel.GetTargets()
    if targets:
        for path in reversed(targets[0].GetPrefixes()):
            if path in paths:
                return paths.index(path)
    return -1


@lru_cache(maxsize=1024)
def actor_offset(usd_path, scale, dependencies):
    """Inverse actor frame inside one identity asset reference; source USD stays read only."""
    stage = reference_stage("Asset", usd_path, IDENTITY, scale)
    prim = stage.GetDefaultPrim()
    prims = tuple(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    actor = next(iter(actor_roots(prims)), None)
    if actor:
        cache = UsdGeom.XformCache()
        m = cache.GetLocalToWorldTransform(actor)
        local = m * cache.GetLocalToWorldTransform(prim).GetInverse()
        if not np.allclose(local.RemoveScaleShear(), np.eye(4), atol=1e-8):
            q = m.RemoveScaleShear().ExtractRotationQuat()
            return wp.transform_inverse(transform((*m.ExtractTranslation(), *q.GetImaginary(), q.GetReal())))
    return None


def asset_pose(usd_path, pose, scale=None):
    offset = actor_offset(str(usd_path), scale, usd_dependencies(usd_path))
    if offset is None:
        return pose
    placed = wp.transform_multiply(transform(pose), offset)
    return (*placed.p, *placed.q)


def set_pose(prim, pose, scale=None):
    """Author xyzw poses while retaining referenced float/double xform precision."""
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    ops = []
    for kind, name, values in (
        (UsdGeom.XformOp.TypeTranslate, "translate", pose[:3]),
        (UsdGeom.XformOp.TypeOrient, "orient", (pose[6], *pose[3:6])),
        (UsdGeom.XformOp.TypeScale, "scale", scale),
    ):
        if values is None:
            continue
        attr = prim.GetAttribute("xformOp:" + name)
        op = UsdGeom.XformOp(attr) if attr else xform.AddXformOp(kind, UsdGeom.XformOp.PrecisionDouble)
        value_type = op.GetAttr().GetTypeName().type.pythonClass
        op.Set(value_type(*(float(v) for v in values)))
        ops.append(op)
    xform.SetXformOpOrder(ops)


def editable_prim(stage, path):
    for source in path.GetPrefixes():
        prim = stage.GetPrimAtPath(source)
        if prim.IsInstance():
            prim.SetInstanceable(False)
    return stage.GetPrimAtPath(path)


def prim_name(name):
    name = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return name if name[:1].isalpha() or name[:1] == "_" else f"_{name}"


def bake_mesh_reflections(builder, shapes):
    """Move scale signs into the mesh while preserving world geometry and mass properties."""
    for shape in shapes:
        scale = np.asarray(builder.shape_scale[shape])
        mesh = builder.shape_source[shape]
        if not isinstance(mesh, newton.Mesh) or not (scale < 0).any():
            continue
        sign = np.where(scale < 0, -1.0, 1.0).astype(np.float32)
        faces = mesh.indices.reshape(-1, 3)
        if sign.prod() < 0:
            faces = faces[:, (0, 2, 1)]
        mirrored = mesh.copy(vertices=mesh.vertices * sign, indices=faces.ravel())
        mirrored.com = wp.vec3(np.asarray(mesh.com) * sign)
        mirrored.inertia = wp.mat33((np.asarray(mesh.inertia).reshape(3, 3) * np.outer(sign, sign)).ravel())
        if mirrored.normals is not None:
            mirrored.normals[:] *= sign
        builder.shape_source[shape] = mirrored
        builder.shape_scale[shape] = wp.vec3(*abs(scale))


def normalize_preview_meshes(stage):
    """Give non-colliding, faceless visual placeholders their transform-only USD type."""
    placeholders = tuple(
        prim.GetPath()
        for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Mesh)
        and not prim.HasAPI(UsdPhysics.CollisionAPI)
        and not UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
    )
    for path in placeholders:
        editable_prim(stage, path).SetTypeName("Xform")


def normalize_mesh_normals(stage):
    """Resolve static vertex normals against the topology of the composed visual mesh."""
    repairs = []
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        attr = mesh.GetNormalsAttr()
        if not attr.HasAuthoredValue() or mesh.GetNormalsInterpolation() != UsdGeom.Tokens.vertex:
            continue
        if attr.ValueMightBeTimeVarying() or mesh.GetPointsAttr().ValueMightBeTimeVarying():
            continue
        normals = attr.Get()
        points = mesh.GetPointsAttr().Get()
        if not normals or not points or len(normals) == len(points):
            continue
        corners = mesh.GetFaceVertexIndicesAttr().Get()
        repairs.append((prim.GetPath(), bool(corners) and len(normals) == len(corners)))
    for path, per_corner in repairs:
        mesh = UsdGeom.Mesh(editable_prim(stage, path))
        if per_corner:
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        else:
            # A topology override can inherit stale normals. Let USD consumers generate
            # them from the composed faces and subdivision scheme.
            mesh.GetNormalsAttr().Block()


def preview_clear_glass(stage):
    """Represent refractive OmniGlass in Newton's alpha-only viewer geometry."""
    materials = tuple(
        prim.GetPath()
        for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies())
        if prim.IsA(UsdShade.Material)
    )
    for path in materials:
        material = UsdShade.Material.Get(stage, path)
        mdl = material.ComputeSurfaceSource("mdl")[0]
        if not mdl or mdl.GetSourceAssetSubIdentifier("mdl") != "OmniGlass":
            continue
        surface = material.ComputeSurfaceSource()[0]
        opacity = surface.GetInput("opacity") if surface else None
        if not opacity or opacity.HasConnectedSource() or opacity.Get() != 0.0:
            continue
        # Override only this material's universal output in the in-memory import stage.
        # The source MDL supplies refraction in RTX; zero alpha alone makes the wall disappear.
        material = UsdShade.Material(editable_prim(stage, path))
        preview = UsdShade.Shader.Define(stage, path.AppendChild("ViserGlassPreview"))
        preview.CreateIdAttr("UsdPreviewSurface")
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.68, 0.70, 0.72))
        preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.55)
        material.CreateSurfaceOutput().ConnectToSource(
            preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )


def separate_collision_visuals(stage):
    """Route material subsets through Newton's render-mesh importer."""
    meshes = tuple(
        p.GetPath()
        for p in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies())
        if p.IsA(UsdGeom.Mesh)
        and p.HasAPI(UsdPhysics.CollisionAPI)
        and UsdGeom.Imageable(p).ComputePurpose() in ("default", "proxy")
        and UsdGeom.Imageable(p).ComputeVisibility() != "invisible"
        and UsdShade.MaterialBindingAPI(p).GetMaterialBindSubsets()
    )
    source_shapes = []
    for path in meshes:
        prim = editable_prim(stage, path)
        name = path.name + "_render"
        while stage.GetPrimAtPath(path.GetParentPath().AppendChild(name)):
            name += "_"
        visual = stage.DefinePrim(path.GetParentPath().AppendChild(name), "Mesh")
        visual.GetReferences().AddInternalReference(path)
        # Newton collision schemas compose the corresponding USD physics APIs.
        visual.RemoveAppliedSchema("NewtonMeshCollisionAPI")
        visual.RemoveAppliedSchema("NewtonCollisionAPI")
        visual.RemoveAPI(UsdPhysics.CollisionAPI)
        visual.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        visual.RemoveAPI(UsdPhysics.MassAPI)
        UsdGeom.Imageable(visual).CreateVisibilityAttr("inherited")
        subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
        for source in (prim, *(subset.GetPrim() for subset in subsets)):
            source_shapes.append(str(source.GetPath()))
            material, _ = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()
            if material:
                target = stage.GetPrimAtPath(source.GetPath().ReplacePrefix(path, visual.GetPath()))
                UsdShade.MaterialBindingAPI.Apply(target).Bind(material)
    # Keep the source visible to the USD importer so it reads the same collider
    # topology with or without previews. Hide the original mesh and its
    # material subset shapes on the builder after mesh loading.
    return frozenset(source_shapes)


def expose_collision_meshes(stage):
    """Carry a declared Xform collider down to the meshes Newton can import."""
    paths = tuple(
        p.GetPath()
        for p in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies())
        if p.IsA(UsdGeom.Xform) and p.HasAPI(UsdPhysics.CollisionAPI)
    )
    for path in reversed(paths):
        prim = editable_prim(stage, path)
        descendants = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        next(descendants)
        meshes = []
        for child in descendants:
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                descendants.PruneChildren()
            elif child.IsA(UsdGeom.Mesh):
                meshes.append(child.GetPath())
        if not meshes or any(stage.GetPrimAtPath(p).HasAPI(UsdPhysics.CollisionAPI) for p in meshes):
            continue
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        for mesh_path in meshes:
            mesh = editable_prim(stage, mesh_path)
            UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(enabled)
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
        prim.RemoveAPI(UsdPhysics.CollisionAPI)


def merge_barrel_colliders(stage):
    """Remove internal contact planes of a solid barrel on the temporary USD import stage."""
    root = stage.GetDefaultPrim()
    if not root.HasAPI(UsdPhysics.RigidBodyAPI):
        return
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if len(colliders) < 2:
        return
    # Require sibling, invisible, untransformed hulls with all physical properties inherited.
    parent = colliders[0].GetParent()
    geometry = {
        "points",
        "normals",
        "extent",
        "faceVertexCounts",
        "faceVertexIndices",
        "physics:approximation",
    }
    if (
        parent.GetParent() != root
        or parent.HasAPI(UsdPhysics.RigidBodyAPI)
        or any(
            p.GetParent() != parent
            or not p.IsA(UsdGeom.Mesh)
            or p.HasAPI(UsdPhysics.RigidBodyAPI)
            or p.HasAPI(UsdPhysics.MassAPI)
            or p.GetChildren()
            or UsdGeom.Imageable(p).ComputeVisibility() != "invisible"
            or UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "convexHull"
            or set(p.GetAuthoredPropertyNames()) - geometry
            for p in colliders
        )
    ):
        return
    scale = np.linalg.norm(np.array(UsdGeom.XformCache().GetLocalToWorldTransform(parent))[:3, :3], axis=1)
    meshes = [UsdGeom.Mesh(p) for p in colliders]
    parts = [np.asarray(mesh.GetPointsAttr().Get()) for mesh in meshes]
    if any(v.ndim != 2 or len(v) < 4 for v in parts):
        return
    hull = solid_barrel_hull([v * scale for v in parts])
    if hull is None:
        return
    mesh = meshes[0]
    points = Vt.Vec3fArray.FromNumpy(np.asarray(hull.vertices / scale, dtype=np.float32, order="C"))
    mesh.GetPointsAttr().Set(points)
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
    mesh.GetNormalsAttr().Block()
    mesh.GetFaceVertexCountsAttr().Set([3] * len(hull.faces))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(hull.faces.astype(np.int32).ravel()))
    for prim in colliders[1:]:
        prim.SetActive(False)


def is_planar(points):
    """Return whether the vertices have no resolvable thickness."""
    if len(points) < 3:
        return True
    span = np.ptp(points, axis=0)
    tolerance = 1e-6 * np.linalg.norm(span)
    if np.any(span <= tolerance):
        return True
    centred = points - points[0]
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    return bool(np.max(np.abs(centred @ axes[-1])) <= tolerance)


def remove_interior_planar_colliders(builder):
    """Retain the exterior of each rigid convex union and keep its mass and visual data."""
    colliding = int(newton.ShapeFlags.COLLIDE_SHAPES)
    convexes, planar = defaultdict(list), []
    for shape, kind in enumerate(builder.shape_type):
        body = builder.shape_body[shape]
        if body < 0 or kind != newton.GeoType.CONVEX_MESH or not builder.shape_flags[shape] & colliding:
            continue
        vertices = builder.shape_source[shape].vertices * np.asarray(builder.shape_scale[shape])
        if is_planar(vertices):
            planar.append((shape, body, vertices))
        else:
            convexes[body].append((shape, vertices))
    if not planar:
        return

    filtered = defaultdict(set)
    for first, second in builder.shape_collision_filter_pairs:
        filtered[first].add(second)
        filtered[second].add(first)
    attributes = tuple(
        (attr.values, attr.default)
        for attr in builder.custom_attributes.values()
        if attr.namespace == "mujoco"
        and attr.frequency == newton.Model.AttributeFrequency.SHAPE
        and attr.values
    )
    explicit = {
        int(shape)
        for name in ("mujoco:pair_geom1", "mujoco:pair_geom2")
        for shape in (builder.custom_attributes[name].values or ())
    }
    properties = (
        builder.shape_flags,
        builder.shape_collision_group,
        builder.shape_is_solid,
        builder.shape_gap,
        builder.shape_margin,
        builder.shape_material_ke,
        builder.shape_material_kd,
        builder.shape_material_kf,
        builder.shape_material_ka,
        builder.shape_material_mu,
        builder.shape_material_mu_torsional,
        builder.shape_material_mu_rolling,
        builder.shape_material_restitution,
    )
    for shape, body, vertices in planar:
        if shape in explicit:
            continue
        points = transform_points(builder.shape_transform[shape], vertices)
        lower, upper = points.min(axis=0), points.max(axis=0)
        for sibling, volume in convexes[body]:
            if any(values[shape] != values[sibling] for values in properties):
                continue
            if filtered[shape] - {sibling} != filtered[sibling] - {shape} or any(
                not np.array_equal(values.get(shape, default), values.get(sibling, default))
                for values, default in attributes
            ):
                continue
            hull = transform_points(builder.shape_transform[sibling], volume)
            if np.any(lower <= hull.min(axis=0)) or np.any(upper >= hull.max(axis=0)):
                continue
            equations = ConvexHull(hull).equations
            tolerance = 8 * np.finfo(np.float32).eps * np.max(np.abs(hull))
            if np.max(points @ equations[:, :3].T + equations[:, 3]) < -tolerance:
                builder.shape_flags[shape] &= ~colliding
                break


def triangulate(mesh):
    """Fan triangulation preserves the USD face and vertex order."""
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    faces = np.split(indices, np.cumsum(mesh.GetFaceVertexCountsAttr().Get())[:-1])
    return np.asarray([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)], dtype=int)


@lru_cache(maxsize=64)
def cloth_rest(path):
    """Immutable authored material coordinates, in original node order."""
    stage = Usd.Stage.Open(path)
    prim = next(p for p in stage.Traverse() if p.GetAttribute("omniphysics:restShapePoints"))
    return np.asarray(prim.GetAttribute("omniphysics:restShapePoints").Get())


def stage_surfaces(stage):
    """Read world-space display geometry and enabled USD collision geometry."""
    visual, collision = [], []
    transforms = UsdGeom.XformCache()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        shape = UsdGeom.Gprim(prim)
        if not shape or prim.HasAPI(UsdLux.LightAPI):
            continue
        collider = UsdPhysics.CollisionAPI(prim)
        collides = collider and collider.GetCollisionEnabledAttr().Get()
        visible = (
            shape.ComputeVisibility() != UsdGeom.Tokens.invisible
            and shape.ComputePurpose() in SURFACE_PURPOSES
        )
        if not (visible or collides):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh:
            points = np.asarray(mesh.GetPointsAttr().Get() or (), dtype=float)
            faces = surface_face_triangles(mesh)
            if not faces.size:
                continue
            if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                faces = faces[:, ::-1]
        else:
            points, faces = _primitive_mesh(prim)
        matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
        if np.linalg.det(matrix[:3, :3]) < 0:
            faces = faces[:, ::-1]
        name = str(prim.GetPath())
        world = points @ matrix[:3, :3] + matrix[3, :3]
        if visible:
            visual.append(Surface(name, None, world, faces))
        if collides:
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            convex = approximation in ("boundingCube", "convexHull") or not mesh
            if approximation == "boundingCube" and mesh:
                points, faces = _box_mesh(np.stack((points.min(axis=0), points.max(axis=0))))
                world = points @ matrix[:3, :3] + matrix[3, :3]
            if approximation == "convexHull":
                used = world[np.unique(faces)]
                if np.linalg.matrix_rank(used - used[0], tol=1e-7) == 3:
                    hull = ConvexHull(used)
                    faces = hull.simplices.copy()
                    vertices = used[faces]
                    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
                    reversed_faces = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
                    faces[reversed_faces] = faces[reversed_faces, ::-1]
                    world = used
            collision.append(Surface(name, None, world, faces, convex))
    return visual, collision


def room_floors(stage, visual):
    """Find the indoor floor level and any substantial lower storey in the authored room."""
    footprints = _floor_footprints(
        surface
        for surface in visual
        if not stage.GetPrimAtPath(surface.name).GetAttribute("room:exteriorFloor").Get()
    )
    floor = _floor(footprints)
    if floor is None:
        return ()
    levels = [floor]
    lower = [candidate for candidate in footprints if candidate.height < floor.height - STOREY_SEPARATION_M]
    if lower:
        below = _floor(lower)
        if below.geometry.area >= floor.geometry.area / 4:
            levels.append(below)
    return tuple(
        Floor(level.height, _interior_floor(level.geometry, level.height, visual)) for level in levels
    )


def surface_face_triangles(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or (), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or (), dtype=int)
    starts = np.cumsum(counts) - counts
    visible = ~np.isin(np.arange(len(counts)), np.asarray(mesh.GetHoleIndicesAttr().Get() or (), dtype=int))
    triangles = [np.empty((0, 3), dtype=int)]
    for side in range(2, int(counts.max(initial=2))):
        start = starts[(counts > side) & visible]
        triangles.append(indices[np.column_stack((start, start + side - 1, start + side))])
    return np.concatenate(triangles)


def _interior_floor(
    footprint: shp.Geometry,
    floor_z: float,
    visual: list[Surface],
) -> shp.Geometry:
    """Return the floor footprint bounded by wall bands and broad roof panels."""
    if footprint.is_empty or footprint.area < MIN_FLOOR_RESULT_M2:
        return footprint
    enclosed = _inside_walls(footprint, floor_z, visual)
    return _under_roof(enclosed, floor_z, visual)


def _box_mesh(extent):
    mesh = newton.Mesh.create_box(*((extent[1] - extent[0]) / 2), compute_inertia=False)
    return mesh.vertices + extent.mean(axis=0), mesh.indices.reshape(-1, 3)


def _primitive_mesh(prim):
    if sphere := UsdGeom.Sphere(prim):
        mesh = newton.Mesh.create_sphere(sphere.GetRadiusAttr().Get(), compute_inertia=False)
    else:
        for schema, make in (
            (UsdGeom.Capsule, newton.Mesh.create_capsule),
            (UsdGeom.Cylinder, newton.Mesh.create_cylinder),
            (UsdGeom.Cone, newton.Mesh.create_cone),
        ):
            if shape := schema(prim):
                axis = newton.Axis[shape.GetAxisAttr().Get()]
                mesh = make(
                    shape.GetRadiusAttr().Get(),
                    shape.GetHeightAttr().Get() / 2,
                    up_axis=axis,
                    compute_inertia=False,
                )
                break
        else:
            extent = np.asarray(UsdGeom.Boundable(prim).ComputeExtent(Usd.TimeCode.Default()))
            if extent.shape != (2, 3):
                raise ValueError(f"Cannot measure USD primitive: {prim.GetPath()}")
            return _box_mesh(extent)
    return mesh.vertices, mesh.indices.reshape(-1, 3)


def _floor_footprints(surfaces):
    floor_faces = defaultdict(list)
    cosine = np.cos(np.deg2rad(FLOOR_MAX_SLOPE_DEGREES))
    for surface in surfaces:
        triangles = surface.triangles
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        triangles = triangles[np.abs(normal[:, 2]) > cosine * np.linalg.norm(normal, axis=1)]
        heights = triangles[:, :, 2].mean(axis=1)
        bands = np.rint(heights / FLOOR_HEIGHT_BIN_M).astype(int)
        for band in np.unique(bands):
            floor_faces[band].append(triangles[bands == band])
    footprints = []
    for chunks in floor_faces.values():
        faces = np.concatenate(chunks)
        projected = shp.polygons(faces[:, :, :2])
        if shp.area(projected).sum() >= MIN_FLOOR_AREA_M2:
            outline = shp.union_all(projected, grid_size=PRECISION_M)
            if outline.area >= MIN_FLOOR_AREA_M2:
                footprints.append(Floor(float(np.median(faces[:, :, 2])), outline))
    return footprints


def _floor(footprints):
    if not footprints:
        return None
    area = max(floor.geometry.area for floor in footprints)
    lower = min(floor.height for floor in footprints if floor.geometry.area >= area / 4)
    nearby = [floor for floor in footprints if lower <= floor.height < lower + STOREY_SEPARATION_M]
    biggest = max(nearby, key=lambda floor: floor.geometry.area)
    # An overlapping upper slab inside the floor band is the support surface.
    selected = max(
        (
            floor
            for floor in nearby
            if floor.geometry.area >= biggest.geometry.area * 0.75
            and floor.geometry.intersection(biggest.geometry).area >= floor.geometry.area * 0.85
        ),
        key=lambda floor: floor.height,
    )
    coplanar = [floor.geometry for floor in footprints if abs(floor.height - selected.height) <= FLOOR_JOIN_M]
    footprint = shp.union_all(coplanar, grid_size=PRECISION_M)
    # Remove sub-cell cracks between adjacent floor tiles before applying footprint clearance.
    footprint = footprint.buffer(GRID_M / 2).buffer(-GRID_M / 2)
    return Floor(selected.height, footprint)


def _inside_walls(footprint, floor_z, visual):
    boundary = footprint.boundary
    candidates = _wall_bands(visual, footprint, boundary, floor_z)
    if not candidates:
        return footprint
    walls = shp.union_all(candidates, grid_size=WALL_MARGIN_M)
    clipped = footprint.difference(walls.buffer(WALL_MARGIN_M, quad_segs=1))
    parts = [part for part in geometry_parts(clipped, "Polygon") if part.area >= WALL_MIN_AREA_M2]
    if parts:
        largest = max(parts, key=lambda part: part.area)
        parts = [
            part
            for part in parts
            if part is largest or part.distance(footprint.boundary) > WALL_EDGE_DISTANCE_M
        ]
        clipped = shp.union_all(parts, grid_size=WALL_MARGIN_M)
    clipped = shp.set_precision(clipped, WALL_MARGIN_M)
    if clipped.area < MIN_FLOOR_RESULT_M2 or clipped.area < footprint.area * 0.25:
        return footprint
    return clipped


def _under_roof(footprint, floor_z, visual):
    """Clip a shared indoor/outdoor slab when broad roof panels define the enclosure."""
    minimum_area = max(ROOF_MIN_PANEL_M2, footprint.area * ROOF_MIN_PANEL_FRACTION)
    roof_panels = []
    for surface in visual:
        lo, hi = surface.bounds
        if lo[2] < floor_z + ROOF_MIN_HEIGHT_M or hi[2] > floor_z + ROOF_MAX_HEIGHT_M:
            continue
        if np.prod(hi[:2] - lo[:2]) < minimum_area:
            continue
        triangles = surface.triangles
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        roof_faces = np.abs(normal[:, 2]) > np.linalg.norm(normal, axis=1) / np.sqrt(2)
        panel = _project_triangles(triangles[roof_faces]).intersection(footprint)
        if panel.area >= minimum_area:
            roof_panels.append(panel)
    if not roof_panels:
        return footprint
    covered = shp.union_all(roof_panels, grid_size=WALL_MARGIN_M)
    if covered.area < footprint.area * ROOF_MIN_COVERAGE or covered.covers(footprint):
        return footprint
    # Ceiling seams and trim recesses leave narrow holes in the roof projection.
    # A continuous uncovered area must be room-sized to establish an outdoor boundary.
    exterior = [
        part
        for part in geometry_parts(footprint.difference(covered), "Polygon")
        if not part.buffer(-OPEN_FLOOR_MIN_WIDTH_M / 2).is_empty
    ]
    return footprint.difference(shp.union_all(exterior)) if exterior else footprint


def _wall_bands(surfaces, footprint, boundary, floor_z):
    bands = []
    for surface in surfaces:
        bounds = surface.bounds
        height = bounds[1, 2] - bounds[0, 2]
        if height < WALL_MIN_HEIGHT_M or bounds[1, 2] < floor_z + 0.3:
            continue
        if shp.box(*bounds[0, :2], *bounds[1, :2]).distance(boundary) > WALL_EDGE_DISTANCE_M:
            continue
        if _vertical_face_fraction(surface) < WALL_FACE_TOLERANCE:
            continue
        projected = _project_triangles(surface.triangles)
        if projected.area < WALL_MIN_AREA_M2 or projected.distance(boundary) > WALL_EDGE_DISTANCE_M:
            continue
        band = projected.intersection(footprint)
        if not band.is_empty and band.area >= WALL_MIN_AREA_M2:
            bands.append(band)
    return bands


def _project_triangles(triangles):
    """Project actual triangles instead of filling a concave room shell hull."""
    projected = shp.polygons(triangles[:, :, :2])
    projected = projected[shp.area(projected) > WALL_MARGIN_M**2]
    return shp.union_all(projected, grid_size=WALL_MARGIN_M) if len(projected) else shp.GeometryCollection()


def _vertical_face_fraction(surface: Surface) -> float:
    """Return the area fraction whose face normal is close to horizontal."""
    triangles = surface.triangles
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-9
    if not valid.any():
        return 0.0
    area = lengths[valid]
    vertical = np.abs(normals[valid, 2]) / area <= WALL_FACE_TOLERANCE
    return float(area[vertical].sum() / area.sum())
