"""ovrtx backend: the render stage built from EmbodiGrade USD, parent-relative body synchronization.

Path-traced camera images over the authored materials, following the sim.render backend contract.
build_render_stage exports the same composed stage to a USD file.
"""

import os
from atexit import register
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from hashlib import blake2b
from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import numpy as np
import warp as wp
from newton import GeoType as Geo
from newton import Mesh, ShapeFlags
from newton.geometry import ParticleSurface
from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel, Vt

from sim.objects.behaviors import (
    EmissiveIndicator,
    MeshPrimvars,
    NumericOutputs,
    SwitchedLight,
    SwitchedMaterial,
    SwitchedVisibility,
)
from sim.objects.materials.particles import shape_mesh
from sim.objects.materials.water import liquid_optics, particle_roughness
from sim.physics.usd import (
    asset_pose,
    compose_room,
    editable_prim,
    hide_prims,
    lock_joints,
    normalize_mesh_normals,
    prim_name,
    select_newton_variant,
    set_pose,
)
from sim.render.sensors import select_cameras
from sim.utils import get
from sim.utils.geometry import column_matrices

WORLD = "/World"
BACKGROUND = f"{WORLD}/Background"
RIG = "/World/RobotRig"
RENDER_MODE = "RealTimePathTracing"
EVALUATION_RESOLUTION = (640, 480)
REPLAY_RESOLUTION = (1920, 1080)
RTPT_FIRST_ITERATIONS = 17
RTPT_FRAME_ITERATIONS = 3
RTPT_ACCUMULATION_DT = 1 / 24
DLSS_ENV = "SIM_RTX_DLSS"
_DLSS_MODES = frozenset(("auto", "quality", "balanced", "performance", "rtxaa", "none"))
STREAMING_TIMEOUT = "OVRTX_rtx-transient_gpu_streamingStatusManager_timeoutS"
DATASTORE_LOCK = Lock()
_SOFT_SOLID_MATERIALS = frozenset(("dough", "embodiedswe_dough", "plasticine", "clay", "butter", "flour"))
_VISCOUS_LIQUID_MATERIALS = frozenset(("honey", "ketchup", "embodiedswe_latte", "red_wine"))
_GRAIN_AXES = (
    ("rice", (1.75, 0.76, 0.68)),
    ("rolled_oats", (1.45, 1.05, 0.38)),
    ("beans", (1.38, 0.90, 0.75)),
    ("sand", (1.18, 0.96, 0.84)),
)
# Roughness multiplier, coat weight and coat roughness. ORM uses green for roughness.
_FINISHES = (
    ("ash", 0.86, 0.33, 0.235),
    ("walnut", 0.84, 0.34, 0.235),
    ("oak", 0.87, 0.31, 0.245),
    ("planks", 0.90, 0.28, 0.26),
    ("epoxy", 0.79, 0.40, 0.23),
    ("top", 0.79, 0.34, 0.17),
    ("terrazzo", 0.82, 0.30, 0.20),
    ("granite", 0.84, 0.25, 0.21),
    ("porcelain", 0.81, 0.48, 0.15),
    ("ceramic", 0.81, 0.48, 0.15),
    ("wall_tile", 0.91, 0.44, 0.15),
    ("floor_tile", 0.94, 0.24, 0.24),
    ("subway", 0.94, 0.45, 0.16),
    ("island", 0.89, 0.34, 0.19),
    ("wood", 0.93, 0.27, 0.25),
    ("enamel", 0.77, 0.45, 0.18),
    ("graphite", 0.84, 0.34, 0.21),
    ("steel", 0.68, 0, 0),
    ("brass", 0.77, 0, 0),
    ("stainless_satin", 0.82, 0, 0),
    ("stainless_worktop", 0.73, 0, 0),
)


@dataclass(frozen=True)
class _ClothShellBinding:
    triangles: wp.array
    triangle_vertices: wp.array
    barycentric: wp.array
    offsets: wp.array
    inverse_shell: wp.mat44d
    cloth_parent: wp.array
    cloth_normals: wp.array
    shell_local: wp.array


def _behavior_prim_path(task, name, relative=""):
    if name is None:
        root = BACKGROUND
    elif name.startswith("room/"):
        root = f"{task.scene_prim}/furniture/{name.removeprefix('room/')}"
    else:
        root = f"{WORLD}/{prim_name(name)}"
    return f"{root}/{relative}" if relative else root


def _numeric_values(task, fields):
    return {
        (name, relative, key): value
        for field in fields
        for name, relative, key, value in field.numeric_outputs()
        if name is None or task.object(name).visible
    }


def _inactive_liquid_ids(physics, name):
    """Read unused slot IDs without changing the authored particle order."""
    return np.flatnonzero(~physics.liquid_activity(name))


def _reference(stage: Usd.Stage, path: str, usd_path, pose, scale=None, actor_pose=False) -> Usd.Prim:
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(usd_path))
    select_newton_variant(prim)
    set_pose(prim, asset_pose(usd_path, pose, scale) if actor_pose else pose, scale)
    return prim


def _light(stage: Usd.Stage, light) -> None:
    path = f"{WORLD}/Lights/{prim_name(light.name)}"
    if light.kind == "dome":
        lux = UsdLux.DomeLight.Define(stage, path)
        lux.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    else:
        lux = UsdLux.DiskLight.Define(stage, path)
        lux.CreateRadiusAttr(float(light.radius))
    lux.CreateIntensityAttr(float(light.intensity))
    if light.color is not None:
        lux.CreateColorAttr(Gf.Vec3f(*light.color))
    if light.temperature is not None:
        lux.CreateEnableColorTemperatureAttr(True)
        lux.CreateColorTemperatureAttr(float(light.temperature))
    set_pose(lux.GetPrim(), light.pose)


def _render_product(
    stage: Usd.Stage, name: str, camera_path: str, resolution, *, depth=False, transmissive=False
) -> str:
    product = stage.DefinePrim(f"/Render/{name}", "RenderProduct")
    product.CreateRelationship("camera").SetTargets([Sdf.Path(camera_path)])
    product.CreateAttribute("resolution", Sdf.ValueTypeNames.Int2, custom=False).Set(Gf.Vec2i(*resolution))
    product.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set(RENDER_MODE)
    dlss = os.environ.get(DLSS_ENV) or "rtxaa"
    if dlss not in _DLSS_MODES:
        raise ValueError(f"{DLSS_ENV} must be one of {sorted(_DLSS_MODES)}, not {dlss!r}")
    if depth:
        # Depth AOVs are emitted at pre-DLSS resolution and require native pixel alignment.
        dlss = "rtxaa"
    if dlss == "none":
        product.CreateAttribute("omni:rtx:post:aa:op", Sdf.ValueTypeNames.Token).Set("none")
    elif dlss != "auto":
        product.CreateAttribute("omni:rtx:post:dlss:execMode", Sdf.ValueTypeNames.Token).Set(dlss)
    if transmissive:
        # Seeing through a vessel and its liquid can cross six interfaces before hitting a lit surface.
        product.CreateAttribute(
            "omni:rtx:rtpt:extraSpecularAndTransmissiveBounces", Sdf.ValueTypeNames.UInt
        ).Set(6)
    var = stage.DefinePrim(f"/Render/Vars/{name}_LdrColor", "RenderVar")
    var.CreateAttribute("sourceName", Sdf.ValueTypeNames.String, custom=False).Set("LdrColor")
    targets = [var.GetPath()]
    if depth:
        z = stage.DefinePrim(f"/Render/Vars/{name}_DistanceToImagePlaneSD", "RenderVar")
        z.CreateAttribute("sourceName", Sdf.ValueTypeNames.String, custom=False).Set("DistanceToImagePlaneSD")
        z.CreateAttribute("dataType", Sdf.ValueTypeNames.Token, custom=False).Set("float")
        targets.append(z.GetPath())
    product.CreateRelationship("orderedVars").SetTargets(targets)
    return str(product.GetPath())


def _has_translucent_preview_material(stage):
    """Find bound Preview Surfaces that transmit rather than cut out the background."""
    inspected = set()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not UsdGeom.Boundable(prim) and not prim.IsA(UsdGeom.Subset):
            continue
        imageable = UsdGeom.Imageable(prim if not prim.IsA(UsdGeom.Subset) else prim.GetParent())
        if not imageable or imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material or material.GetPath() in inspected:
            continue
        inspected.add(material.GetPath())
        shader = material.ComputeSurfaceSource()[0]
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        opacity = shader.GetInput("opacity")
        threshold = shader.GetInput("opacityThreshold")
        if (
            opacity
            and (value := opacity.Get()) is not None
            and 0 < value < 1
            and not (threshold and threshold.Get())
        ):
            return True
    return False


def ros_to_usd_camera(q_xyzw) -> tuple[float, ...]:
    """ROS optical frame (+Z forward, +Y down) to USD camera (-Z forward, +Y up): 180 deg about X."""
    x, y, z, w = q_xyzw
    return (w, z, -y, -x)


def bind_material(prim, color, texture=None, *, roughness=None, liquid=None, visual_mdl=None):
    """Share Preview Surfaces and the optional RTX dielectric for a liquid preset."""
    stage = prim.GetStage()
    if visual_mdl is not None:
        path = (
            f"{WORLD}/GeneratedMaterials/Mdl_{blake2b(str(visual_mdl).encode(), digest_size=8).hexdigest()}"
        )
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.SetSourceAsset(Sdf.AssetPath(str(visual_mdl)), "mdl")
        shader.SetSourceAssetSubIdentifier(visual_mdl.stem, "mdl")
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        return
    path = f"{WORLD}/GeneratedMaterials/Color_{pack('<3f', *color).hex()}"
    if texture is not None:
        path += "_" + blake2b(texture.encode(), digest_size=8).hexdigest()
    optics = liquid_optics(liquid) if liquid is not None else None
    if optics:
        roughness = optics.roughness
        path += "_" + liquid
    if roughness is not None:
        path += "_roughness_" + pack("<f", roughness).hex()
    material = UsdShade.Material.Get(stage, path)
    if not material:
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        if roughness is not None:
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if texture is None:
            diffuse.Set(Gf.Vec3f(*color))
        else:
            uv = UsdShade.Shader.Define(stage, path + "/UV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            sampler = UsdShade.Shader.Define(stage, path + "/Texture")
            sampler.CreateIdAttr("UsdUVTexture")
            sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
            sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            sampler.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1.0))
            sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(sampler.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        if optics:
            dielectric = UsdShade.Shader.Define(stage, path + "/Dielectric")
            dielectric.SetSourceAsset(Sdf.AssetPath("SimPBR_Translucent.mdl"), "mdl")
            dielectric.SetSourceAssetSubIdentifier("SimPBR_Translucent", "mdl")
            dielectric.CreateInput("ior_constant", Sdf.ValueTypeNames.Float).Set(optics.ior)
            dielectric.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(
                optics.roughness
            )
            dielectric.CreateInput("transmittance_color", Sdf.ValueTypeNames.Color3f).Set(
                optics.transmittance
            )
            dielectric.CreateInput("transmittance_measurement_distance", Sdf.ValueTypeNames.Float).Set(
                optics.transmission_distance_cm
            )
            output = dielectric.CreateOutput("out", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput("mdl").ConnectToSource(output)
            material.CreateVolumeOutput("mdl").ConnectToSource(output)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def water_surfaces(task, physics):
    return tuple(
        (liquid.name, _particle_surface(liquid, physics.model.device))
        for liquid in task.liquids
        if get(liquid.params, "isosurface")
    )


def _particle_surface(liquid, device):
    spacing = get(liquid.params, "particle_spacing")
    material = get(liquid.params, "material")
    if material == "water":
        return ParticleSurface(
            voxel_size=spacing / 2,
            kernel_radius=1.75 * spacing,
            anisotropic=True,
            mesh_smooth_iterations=1,
            device=device,
        )
    if material in _SOFT_SOLID_MATERIALS:
        return ParticleSurface(
            voxel_size=spacing / 2,
            kernel_radius=3.0 * spacing,
            anisotropic=True,
            smooth_lambda=0.7,
            field_smooth_iterations=1,
            mesh_smooth_iterations=3,
            device=device,
        )
    if material in _VISCOUS_LIQUID_MATERIALS:
        return ParticleSurface(
            voxel_size=spacing / 2,
            kernel_radius=3.0 * spacing,
            threshold=0.18,
            anisotropic=True,
            smooth_lambda=0.6,
            field_smooth_iterations=1,
            mesh_smooth_iterations=2,
            device=device,
        )
    return ParticleSurface(
        voxel_size=spacing / 2,
        kernel_radius=3.0 * spacing,
        anisotropic=True,
        mesh_smooth_iterations=2,
        device=device,
    )


def _grain_mesh(stage: Usd.Stage, path: str, radius: float, axes: tuple[float, float, float]) -> UsdGeom.Mesh:
    """Build a smooth tapered ellipsoid grain prototype for granular particle instancing."""
    rings, sectors = 8, 12
    rx, ry, rz = (radius * scale for scale in axes)
    vertices = [(-rx, 0.0, 0.0)]
    for i in range(1, rings):
        theta = np.pi * i / rings
        x = -rx * np.cos(theta)
        profile = np.sin(theta) ** 0.85
        for j in range(sectors):
            phi = 2.0 * np.pi * j / sectors
            vertices.append((x, ry * profile * np.cos(phi), rz * profile * np.sin(phi)))
    vertices.append((rx, 0.0, 0.0))
    verts = np.asarray(vertices, dtype=np.float32)

    indices, counts = [], []
    for j in range(sectors):
        jn = (j + 1) % sectors
        indices.extend((0, 1 + jn, 1 + j))
        counts.append(3)
    for i in range(rings - 2):
        r0 = 1 + i * sectors
        r1 = r0 + sectors
        for j in range(sectors):
            jn = (j + 1) % sectors
            indices.extend((r0 + j, r0 + jn, r1 + jn, r1 + j))
            counts.append(4)
    last = len(verts) - 1
    r_last = 1 + (rings - 2) * sectors
    for j in range(sectors):
        jn = (j + 1) % sectors
        indices.extend((last, r_last + j, r_last + jn))
        counts.append(3)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.asarray(counts, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices, dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def _grain_instances(name: str, count: int):
    """Return deterministic random 3D orientations and mild scale jitter for instanced grains."""
    seed = int.from_bytes(blake2b(name.encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    quats = rng.normal(size=(count, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    # Vt.QuathArray stores (x, y, z, w); matching Gf.Quath's float32-to-half rounding preserves exact parity.
    orientations = Vt.QuathArray.FromNumpy(quats[:, (1, 2, 3, 0)].astype(np.float32).astype(np.float16))
    jitter = rng.uniform(0.88, 1.12, size=(count, 3)).astype(np.float32)
    return orientations, Vt.Vec3fArray.FromNumpy(jitter)


@wp.kernel
def body_deltas(
    poses: wp.array[wp.transform],
    bodies: wp.array[int],
    inv_rest: wp.array[wp.mat44d],
    deltas: wp.array[wp.mat44d],
):
    i = wp.tid()
    pose = poses[bodies[i]]
    rotation = wp.transform_get_rotation(pose)
    q = wp.vec3d(wp.float64(rotation[0]), wp.float64(rotation[1]), wp.float64(rotation[2]))
    w = wp.float64(rotation[3])
    world = wp.identity(n=4, dtype=wp.float64)
    for k in range(3):
        axis = wp.vec3d()
        axis[k] = wp.float64(1)
        column = axis + wp.float64(2) * wp.cross(q, wp.cross(q, axis) + w * axis)
        for j in range(3):
            world[j, k] = column[j]
        world[k, 3] = wp.float64(pose[k])
    deltas[i] = world * inv_rest[i]


@wp.kernel
def usd_local_matrices(
    deltas: wp.array[wp.mat44d],
    ancestor: wp.array[int],
    inv_parent: wp.array[wp.mat44d],
    initial: wp.array[wp.mat44d],
    matrices: wp.array[wp.mat44d],
):
    i = wp.tid()
    local = inv_parent[i]
    if ancestor[i] >= 0:
        local = local * wp.inverse(deltas[ancestor[i]])
    matrices[i] = wp.transpose(local * deltas[i] * initial[i])


@wp.kernel
def mesh_local_points(world: wp.array[wp.vec3], inverse: wp.mat44d, local: wp.array[wp.vec3]):
    i = wp.tid()
    p = world[i]
    x = inverse * wp.vec4d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]), wp.float64(1.0))
    local[i] = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))


@wp.kernel
def rgba_to_rgb(rgba: wp.array2d[wp.vec4ub], rgb: wp.array3d[wp.uint8]):
    y, x = wp.tid()
    pixel = rgba[y, x]
    rgb[y, x, 0] = pixel[0]
    rgb[y, x, 1] = pixel[1]
    rgb[y, x, 2] = pixel[2]


@wp.kernel
def closest_cloth_triangles(
    mesh_id: wp.uint64,
    shell_points: wp.array[wp.vec3],
    faces: wp.array[int],
    bary_uv: wp.array[wp.vec2],
):
    i = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh_id, shell_points[i], 1.0e6)
    faces[i] = query.face
    bary_uv[i] = wp.vec2(query.u, query.v)


@wp.kernel
def accumulate_vertex_normals(
    points: wp.array[wp.vec3],
    triangles: wp.array2d[int],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    a, b, c = triangles[i, 0], triangles[i, 1], triangles[i, 2]
    n = wp.cross(points[b] - points[a], points[c] - points[a])
    wp.atomic_add(normals, a, n)
    wp.atomic_add(normals, b, n)
    wp.atomic_add(normals, c, n)


@wp.kernel
def normalize_vertex_normals(normals: wp.array[wp.vec3]):
    i = wp.tid()
    n = normals[i]
    length = wp.length(n)
    normals[i] = n / length if length > 1.0e-12 else wp.vec3(0.0, 0.0, 1.0)


@wp.kernel
def skin_cloth_shell(
    cloth_points: wp.array[wp.vec3],
    cloth_normals: wp.array[wp.vec3],
    tri_vertices: wp.array2d[int],
    barycentric: wp.array[wp.vec3],
    local_offsets: wp.array[wp.vec3],
    inv_shell: wp.mat44d,
    shell_points: wp.array[wp.vec3],
):
    i = wp.tid()
    a, b, c = tri_vertices[i, 0], tri_vertices[i, 1], tri_vertices[i, 2]
    w = barycentric[i]
    q = w[0] * cloth_points[a] + w[1] * cloth_points[b] + w[2] * cloth_points[c]
    n_raw = w[0] * cloth_normals[a] + w[1] * cloth_normals[b] + w[2] * cloth_normals[c]
    n_len = wp.length(n_raw)
    n = n_raw / n_len if n_len > 1.0e-12 else wp.vec3(0.0, 0.0, 1.0)
    edge = cloth_points[b] - cloth_points[a]
    t1_raw = edge - wp.dot(edge, n) * n
    t1_len = wp.length(t1_raw)
    if t1_len <= 1.0e-8:
        edge = cloth_points[c] - cloth_points[a]
        t1_raw = edge - wp.dot(edge, n) * n
        t1_len = wp.length(t1_raw)
    if t1_len <= 1.0e-8:
        axis = wp.vec3(1.0, 0.0, 0.0) if wp.abs(n[0]) < 0.9 else wp.vec3(0.0, 1.0, 0.0)
        t1_raw = wp.cross(n, axis)
        t1_len = wp.length(t1_raw)
    t1 = t1_raw / t1_len
    t2 = wp.cross(n, t1)
    off = local_offsets[i]
    p = q + off[0] * t1 + off[1] * t2 + off[2] * n
    x = inv_shell * wp.vec4d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]), wp.float64(1.0))
    shell_points[i] = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))


def _cloth_render_targets(stage: Usd.Stage, root_path: str):
    """Return the simulation mesh and active visual mesh(es) for one deformable object."""
    cloth = next(
        (
            p
            for p in Usd.PrimRange(stage.GetPrimAtPath(root_path))
            if p.GetAttribute("omniphysics:restShapePoints")
        ),
        None,
    )
    if cloth is None:
        return None, ()
    shells = tuple(
        prim
        for prim in Usd.PrimRange(cloth.GetParent())
        if prim.IsA(UsdGeom.Mesh)
        and prim != cloth
        and UsdGeom.Imageable(prim).ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
        and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
    )
    return cloth, shells


def _bind_points_attr(prim: Usd.Prim):
    for name in ("deformablePose:default:omniphysics:points", "omniphysics:restShapePoints"):
        attr = prim.GetAttribute(name)
        if attr and attr.HasValue():
            return attr
    return UsdGeom.Mesh(prim).GetPointsAttr()


def _cloth_vertex_normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(points, dtype=np.float64)
    face_n = np.cross(
        points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]
    )
    np.add.at(normals, triangles[:, 0], face_n)
    np.add.at(normals, triangles[:, 1], face_n)
    np.add.at(normals, triangles[:, 2], face_n)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1.0e-12, lengths, 1.0)
    normals = np.where(lengths > 1.0e-12, normals / safe, np.array([0.0, 0.0, 1.0]))
    return normals


def _bind_cloth_shell(cloth: Usd.Prim, shell: Usd.Prim, triangles: np.ndarray, device):
    """Bind a separate visual shell mesh to its simulation cloth triangles in parent bind pose."""
    cache = UsdGeom.XformCache()
    parent = cloth.GetParent()
    m_cloth = np.array(cache.ComputeRelativeTransform(cloth, parent)[0], dtype=np.float64)
    m_shell = np.array(cache.ComputeRelativeTransform(shell, parent)[0], dtype=np.float64)
    cloth_bind_local = np.asarray(_bind_points_attr(cloth).Get(), dtype=np.float64)
    shell_bind_local = np.asarray(_bind_points_attr(shell).Get(), dtype=np.float64)
    cloth_bind = cloth_bind_local @ m_cloth[:3, :3] + m_cloth[3, :3]
    shell_bind = shell_bind_local @ m_shell[:3, :3] + m_shell[3, :3]
    tris = np.asarray(triangles, dtype=np.int32)
    bvh = wp.Mesh(
        points=wp.array(cloth_bind.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(tris.ravel(), dtype=int, device=device),
    )
    faces_wp = wp.empty(len(shell_bind), dtype=int, device=device)
    uv_wp = wp.empty(len(shell_bind), dtype=wp.vec2, device=device)
    wp.launch(
        closest_cloth_triangles,
        len(shell_bind),
        inputs=[
            bvh.id,
            wp.array(shell_bind.astype(np.float32), dtype=wp.vec3, device=device),
            faces_wp,
            uv_wp,
        ],
        device=device,
    )
    faces = faces_wp.numpy()
    uv = uv_wp.numpy().astype(np.float64)
    tri_verts = tris[faces]
    bary = np.column_stack((uv[:, 0], uv[:, 1], 1.0 - uv[:, 0] - uv[:, 1]))
    q = (
        bary[:, 0:1] * cloth_bind[tri_verts[:, 0]]
        + bary[:, 1:2] * cloth_bind[tri_verts[:, 1]]
        + bary[:, 2:3] * cloth_bind[tri_verts[:, 2]]
    )
    normals = _cloth_vertex_normals(cloth_bind, tris)
    n_raw = (
        bary[:, 0:1] * normals[tri_verts[:, 0]]
        + bary[:, 1:2] * normals[tri_verts[:, 1]]
        + bary[:, 2:3] * normals[tri_verts[:, 2]]
    )
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    n = np.where(n_len > 1.0e-12, n_raw / np.where(n_len > 1.0e-12, n_len, 1.0), np.array([0.0, 0.0, 1.0]))
    edge_ab = cloth_bind[tri_verts[:, 1]] - cloth_bind[tri_verts[:, 0]]
    edge_ac = cloth_bind[tri_verts[:, 2]] - cloth_bind[tri_verts[:, 0]]
    t1_ab = edge_ab - np.sum(edge_ab * n, axis=1, keepdims=True) * n
    t1_ac = edge_ac - np.sum(edge_ac * n, axis=1, keepdims=True) * n
    ab_ok = np.linalg.norm(t1_ab, axis=1, keepdims=True) > 1.0e-8
    t1_raw = np.where(ab_ok, t1_ab, t1_ac)
    t1_len = np.linalg.norm(t1_raw, axis=1, keepdims=True)
    t1 = t1_raw / np.where(t1_len > 1.0e-8, t1_len, 1.0)
    bad = t1_len[:, 0] <= 1.0e-8
    if np.any(bad):
        fallback_axis = np.where(
            np.abs(n[bad, 0:1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        )
        fb = np.cross(n[bad], fallback_axis)
        t1[bad] = fb / np.linalg.norm(fb, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    delta = shell_bind - q
    offsets = np.column_stack(
        (np.sum(delta * t1, axis=1), np.sum(delta * t2, axis=1), np.sum(delta * n, axis=1))
    )
    return _ClothShellBinding(
        triangles=wp.array(tris, dtype=int, device=device),
        triangle_vertices=wp.array(tri_verts, dtype=int, device=device),
        barycentric=wp.array(bary.astype(np.float32), dtype=wp.vec3, device=device),
        offsets=wp.array(offsets.astype(np.float32), dtype=wp.vec3, device=device),
        inverse_shell=wp.mat44d(np.linalg.inv(m_shell).T),
        cloth_parent=wp.empty(len(cloth_bind), dtype=wp.vec3, device=device),
        cloth_normals=wp.empty(len(cloth_bind), dtype=wp.vec3, device=device),
        shell_local=wp.empty(len(shell_bind), dtype=wp.vec3, device=device),
    )


def _deform_cloth_target(binding: _ClothShellBinding, points_world: wp.array, inv_parent_world: wp.mat44d):
    device = points_world.device
    wp.launch(
        mesh_local_points,
        len(points_world),
        inputs=[points_world, inv_parent_world, binding.cloth_parent],
        device=device,
    )
    binding.cloth_normals.zero_()
    wp.launch(
        accumulate_vertex_normals,
        len(binding.triangles),
        inputs=[binding.cloth_parent, binding.triangles, binding.cloth_normals],
        device=device,
    )
    wp.launch(
        normalize_vertex_normals,
        len(binding.cloth_normals),
        inputs=[binding.cloth_normals],
        device=device,
    )
    wp.launch(
        skin_cloth_shell,
        len(binding.shell_local),
        inputs=[
            binding.cloth_parent,
            binding.cloth_normals,
            binding.triangle_vertices,
            binding.barycentric,
            binding.offsets,
            binding.inverse_shell,
            binding.shell_local,
        ],
        device=device,
    )
    return binding.shell_local


def build_render_stage(task, path: str | Path, physics, *, surfaces=None):
    """Export the composed render stage to an explicit file and return its cameras."""
    stage, cameras, _, _, _ = _compose_render_stage(task, physics, surfaces)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(path))
    return cameras


def _apply_behavior_render_state(task, physics, stage, numeric_values):
    lamps = []
    for lamp in physics.behaviors:
        if isinstance(lamp, SwitchedLight) and task.object(lamp.obj.name).visible:
            path = _behavior_prim_path(task, lamp.obj.name, lamp.light_path)
            light = UsdLux.LightAPI(stage.GetPrimAtPath(path))
            if not light:
                raise ValueError(f"Missing switched light at {path}")
            light.GetIntensityAttr().Set(lamp.intensity)
            lamps.append((lamp, path))
    for switch in physics.behaviors:
        if isinstance(switch, MeshPrimvars) and task.object(switch.obj.name).visible:
            root = stage.GetPrimAtPath(_behavior_prim_path(task, switch.obj.name))
            for prim, color in switch.render_meshes(root):
                bind_material(prim, color, roughness=0.7)
        if isinstance(switch, EmissiveIndicator) and switch.obj.visible:
            path = _behavior_prim_path(task, switch.obj.name, switch.shader_path)
            shader = UsdShade.Shader.Get(stage, path)
            if not shader or not shader.GetInput("emissiveColor"):
                raise ValueError(f"Missing emissive shader input at {path}")
            shader.GetInput("emissiveColor").Set(Gf.Vec3f(*switch.emissive_color))
            if switch.mdl_shader_path:
                mdl_path = _behavior_prim_path(task, switch.obj.name, switch.mdl_shader_path)
                weight = UsdShade.Shader.Get(stage, mdl_path).GetInput("emission_weight")
                weight.Set(float(any(switch.emissive_color)))
        if isinstance(switch, SwitchedMaterial):
            for name, relative, material in switch.material_bindings():
                if task.object(name).visible:
                    root = _behavior_prim_path(task, name)
                    prim = stage.GetPrimAtPath(f"{root}/{relative}")
                    target = UsdShade.Material.Get(stage, f"{root}/{material}")
                    if not prim or not target:
                        raise ValueError(f"Invalid material binding on {root}/{relative}: {material}")
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(target)
        if isinstance(switch, SwitchedVisibility):
            for name, relative, visible in switch.visible_prims():
                if task.object(name).visible:
                    path = _behavior_prim_path(task, name, relative)
                    prim = UsdGeom.Imageable(stage.GetPrimAtPath(path))
                    if not prim:
                        raise ValueError(f"Missing switchable prim at {path}")
                    prim.CreateVisibilityAttr().Set("inherited" if visible else "invisible")
    if numeric_values is None:
        numeric_values = _numeric_values(
            task, (b for b in physics.behaviors if isinstance(b, NumericOutputs))
        )
    for (name, relative, key), value in numeric_values.items():
        path = Sdf.Path(_behavior_prim_path(task, name, relative))
        attr = editable_prim(stage, path).GetAttribute(key)
        if not attr:
            raise ValueError(f"Missing authored attribute {path}.{key}")
        attr.Set(value)
    return lamps


def _render_cloth_targets(task, physics, stage):
    compose_cache = UsdGeom.XformCache()
    cloth_targets = []
    for name, (_, _, triangles) in physics.cloths:
        if not task.object(name).visible:
            continue
        cloth, shells = _cloth_render_targets(stage, f"{WORLD}/{prim_name(name)}")
        if cloth is None:
            continue
        live_points = physics.cloth(name)[0]
        if shells:
            UsdGeom.Imageable(cloth).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdGeom.Imageable(cloth).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            inv_parent = wp.mat44d(
                np.linalg.inv(np.array(compose_cache.GetLocalToWorldTransform(cloth.GetParent())).T)
            )
            for shell in shells:
                binding = _bind_cloth_shell(cloth, shell, triangles, live_points.device)
                deformed = _deform_cloth_target(binding, live_points, inv_parent).numpy()
                cloth_targets.append((name, str(shell.GetPath()), inv_parent, None, binding))
                mesh = UsdGeom.Mesh(shell)
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(deformed))
                if mesh.GetNormalsAttr().HasAuthoredValueOpinion():
                    mesh.GetNormalsAttr().Block()
        else:
            UsdGeom.Imageable(cloth).CreatePurposeAttr(UsdGeom.Tokens.default_)
            inv_cloth = wp.mat44d(np.linalg.inv(np.array(compose_cache.GetLocalToWorldTransform(cloth)).T))
            local = wp.empty_like(live_points)
            wp.launch(
                mesh_local_points,
                len(live_points),
                inputs=[live_points, inv_cloth, local],
                device=live_points.device,
            )
            UsdGeom.Mesh(cloth).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.numpy()))
            cloth_targets.append((name, str(cloth.GetPath()), inv_cloth, local, None))
    return cloth_targets


def _render_particle_state(task, physics, stage, surfaces):
    if surfaces is None:
        surfaces = water_surfaces(task, physics)
    transmissive = False
    for group in task.groups + task.liquids:
        surface = get(surfaces, group.name)
        if surface is not None:
            mesh = UsdGeom.Mesh.Define(stage, f"{WORLD}/{prim_name(group.name)}")
            vertices, normals, counts, indices = (
                a.numpy() if isinstance(a, wp.array) else a
                for a in surface_arrays(surface, physics, group.name)
            )
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            liquid = get(group.params, "material")
            visual_mdl = get(group.params, "visual_mdl")
            transmissive |= visual_mdl is None and liquid_optics(liquid) is not None
            bind_material(
                mesh.GetPrim(),
                get(group.params, "color"),
                roughness=particle_roughness(liquid),
                liquid=liquid,
                visual_mdl=visual_mdl,
            )
            continue
        positions = physics.particles(group.name)[0].numpy()
        path = f"{WORLD}/{prim_name(group.name)}"
        points = UsdGeom.PointInstancer.Define(stage, path)
        radius = float(
            physics.model.particle_radius.numpy()[get(physics.particle_groups, group.name)[0].start]
        )
        material = get(group.params, "material")
        grain_axes = get(_GRAIN_AXES, material)
        if grain_axes is not None:
            proto = _grain_mesh(stage, path + "/Grain", radius, grain_axes)
            orientations, scales = _grain_instances(group.name, len(positions))
            points.CreateOrientationsAttr(orientations)
            points.CreateScalesAttr(scales)
        else:
            proto = UsdGeom.Sphere.Define(stage, path + "/Sphere")
            proto.CreateRadiusAttr(radius)
        bind_material(
            proto.GetPrim(),
            get(group.params, "color", (0.85, 0.65, 0.25)),
            roughness=particle_roughness(material, default=None),
            visual_mdl=get(group.params, "visual_mdl"),
        )
        points.CreatePrototypesRel().SetTargets([proto.GetPath()])
        points.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(len(positions), dtype=np.int32)))
        points.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(positions, dtype=np.float32)))
        if group.kind == "liquid":
            points.CreateInvisibleIdsAttr(Vt.Int64Array.FromNumpy(_inactive_liquid_ids(physics, group.name)))
    for light in task.lights:
        _light(stage, light)

    return transmissive


def _render_robot_stage(task, physics, stage, transmissive):
    robot = task.robot
    set_pose(stage.DefinePrim(RIG, "Xform"), robot.base)
    if robot.assembly_usd:
        _reference(stage, RIG + "/rig", robot.assembly_usd, (0, 0, 0, 0, 0, 0, 1))
    for arm in (p for p in robot.parts if p.source and not robot.assembly_usd):
        _reference(stage, f"{RIG}/{prim_name(arm.name)}", robot.visual_usd or arm.source, arm.mount)

    if robot.source:
        # The flat body scopes contain authored world poses, so keep their parent at identity.
        set_pose(stage.GetPrimAtPath(RIG), (0, 0, 0, 0, 0, 0, 1))
        whole_robot_stage(stage, physics)
    if task.ground and task.ground.visible:
        ground = UsdGeom.Cube.Define(stage, f"{WORLD}/Ground")
        ground.CreateSizeAttr(1.0)
        set_pose(ground.GetPrim(), task.ground.pose, task.ground.size)
        bind_material(ground.GetPrim(), task.ground.color or (0.3, 0.3, 0.3))
    transmissive = transmissive or _has_translucent_preview_material(stage)
    cameras = []
    for cam in robot.cameras:
        parent = RIG
        if cam.world_space:
            parent = "/Render/Cameras"
        elif cam.parent is not None:
            # Preserve the imported link hierarchy so the camera inherits the body's animated transform.
            part = robot.parts[0].name if cam.parent == "robot" else cam.parent
            link = prim_name(cam.link.rsplit("/", 1)[-1])
            labels = physics.model.body_label
            mount = next(
                (labels[b] for b in physics.bindings[part].bodies if labels[b].endswith("/" + link)),
                None,
            )
            if mount is None or not stage.GetPrimAtPath(RIG + mount):
                raise ValueError(f"Camera {cam.name}: render mount {part}/{cam.link} does not exist")
            parent = RIG + mount
        elif robot.assembly_usd:
            chassis = stage.GetPrimAtPath(RIG + physics.model.body_label[physics.chassis_body])
            frame = UsdGeom.Xform.Define(stage, str(chassis.GetPath()) + "/camera_rig_frame")
            relative = UsdGeom.XformCache().ComputeRelativeTransform(chassis, stage.GetPrimAtPath(RIG))[0]
            frame.MakeMatrixXform().Set(relative.GetInverse())
            parent = str(frame.GetPath())
        cameras.append(_add_camera(stage, cam, parent, transmissive))
    return cameras, transmissive


def _apply_fixed_frame_poses(task, physics, stage):
    normalize_materials(stage)
    apply_surface_finishes(stage, excluded=(RIG, f"{WORLD}/GeneratedMaterials"))
    for obj in task.all_objects:
        if obj.visible and obj.locked_joint_positions and not obj.frozen:
            lock_joints(stage.GetPrimAtPath(f"{WORLD}/{prim_name(obj.name)}"), obj.locked_joint_positions)
    cache = UsdGeom.XformCache()
    fixed = []
    for frame in physics.static_frames:
        prim = stage.GetPrimAtPath(WORLD + frame.label)
        if prim:
            authored = cache.GetLocalToWorldTransform(prim)
            rigid = Gf.Matrix4d(column_matrices([frame.pose])[0].T.tolist())
            fixed.append((prim, authored * authored.RemoveScaleShear().GetInverse() * rigid))
    for prim, world in sorted(fixed, key=lambda item: item[0].GetPath().pathElementCount):
        cache.Clear()
        prim = editable_prim(stage, prim.GetPath())
        xform = UsdGeom.Xformable(prim)
        reset = xform.GetResetXformStack()
        parent = cache.GetLocalToWorldTransform(prim.GetParent())
        xform.MakeMatrixXform().Set(world if reset else world * parent.GetInverse())
        xform.SetResetXformStack(reset)


def _compose_render_stage(task, physics, surfaces, *, numeric_values=None):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    if task.scene_usd:
        compose_room(stage, task.scene_usd, task.scene_prim, task.scene_shared, task.room_variants)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, WORLD).GetPrim())
    if task.background is not None:
        _reference(stage, BACKGROUND, *task.background)
    for obj in task.all_objects:
        if obj.visible:
            prim = _reference(
                stage, f"{WORLD}/{prim_name(obj.name)}", obj.usd_path, obj.pose, obj.scale, True
            )
            hide_prims(prim, tuple(path for path in obj.invisible_prims if path != "."))
            if obj.color is not None:
                _override_diffuse_color(prim, obj.color)
    normalize_mesh_normals(stage)
    lamps = _apply_behavior_render_state(task, physics, stage, numeric_values)
    cloth_targets = _render_cloth_targets(task, physics, stage)
    transmissive = _render_particle_state(task, physics, stage, surfaces)
    cameras, transmissive = _render_robot_stage(task, physics, stage, transmissive)
    _apply_fixed_frame_poses(task, physics, stage)
    return stage, cameras, lamps, transmissive, tuple(cloth_targets)


def _add_camera(stage, cam, parent, transmissive, *, projection=None):
    camera = UsdGeom.Camera.Define(stage, f"{parent}/{cam.prim_name}")
    set_pose(camera.GetPrim(), (*cam.offset[:3], *ros_to_usd_camera(cam.offset[3:7])))
    width, height = cam.resolution
    camera.CreateFocalLengthAttr(cam.focal_length)
    camera.CreateHorizontalApertureAttr(cam.horizontal_aperture)
    camera.CreateVerticalApertureAttr(cam.horizontal_aperture * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*cam.clipping_range))
    if projection is not None:
        camera.CreateProjectionAttr(projection)
    product = _render_product(
        stage,
        cam.name,
        str(camera.GetPath()),
        cam.resolution,
        depth=cam.depth,
        transmissive=transmissive,
    )
    return cam, str(camera.GetPath()), product


def whole_robot_stage(stage, physics):
    model = physics.model
    bodies = physics.bindings[physics.task.robot.parts[0].name].bodies
    exterior = physics.task.robot.visual_usd
    if exterior:
        stage.DefinePrim(RIG + "/robot", "Xform").GetReferences().AddReference(str(exterior))
    poses = model.body_q.numpy()
    for body in bodies:
        set_pose(stage.DefinePrim(RIG + model.body_label[body], "Xform"), poses[body])
    if exterior:
        return
    fields = ["shape_body", "shape_type", "shape_transform", "shape_scale", "shape_flags", "shape_color"]
    values = (getattr(model, name).numpy() for name in fields)
    for i, (body, kind, pose, scale, flags, color) in enumerate(zip(*values, strict=True)):
        if body not in bodies or not flags & int(ShapeFlags.VISIBLE):
            continue
        path = f"{RIG}{model.body_label[body]}/shape_{i}"
        supported = (Geo.MESH, Geo.CONVEX_MESH, Geo.BOX, Geo.SPHERE, Geo.CYLINDER, Geo.CAPSULE)
        if kind not in supported:
            continue
        kind = Geo.MESH if kind == Geo.CONVEX_MESH else Geo(int(kind))
        source = shape_mesh(model, i, kind, wp.vec3(*scale))
        geom = UsdGeom.Mesh.Define(stage, path)
        geom.CreatePointsAttr(source.vertices.tolist())
        geom.CreateFaceVertexIndicesAttr(np.asarray(source.indices).ravel().tolist())
        geom.CreateFaceVertexCountsAttr([3] * (len(source.indices) // 3))
        geom.CreateSubdivisionSchemeAttr("none")
        set_pose(geom.GetPrim(), pose)
        authored = model.shape_source[i]
        texture = None
        if isinstance(authored, Mesh) and isinstance(authored.texture, str) and authored.uvs is not None:
            uv = UsdGeom.PrimvarsAPI(geom).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
            uv.Set(authored.uvs.tolist())
            texture = authored.texture
        bind_material(geom.GetPrim(), tuple(float(v) for v in color), texture)


def normalize_materials(stage):
    """Author equivalent shader inputs on the composed stage. OVRTX never finishes a
    frame on a UsdTransform2d reading another UsdTransform2d, on a UsdUVTexture read through `outputs:result`
    (not a UsdUVTexture output), or on a stale PreviewSurface branch beside a RealisticWearSurface. Each is
    replaced by its exact equivalent. XRDepth also drops opaque surfaces with texture-driven opacity.
    Instances whose prototype holds a material are made plain prims before authoring overrides."""
    while shared := [
        p for p in stage.GetPrototypes() if any(q.IsA(UsdShade.Material) for q in Usd.PrimRange(p))
    ]:
        for prototype in shared:
            for instance in prototype.GetInstances():
                instance.SetInstanceable(False)
    opaque_alpha = cache(_opaque_image_alpha)
    prims = list(stage.Traverse())
    for prim in prims:
        if (
            prim.IsA(UsdShade.Material)
            and prim.GetChild("RealisticWearSurface")
            and prim.GetChild("PreviewSurface")
        ):
            displacement = prim.GetChild("PreviewSurface").GetAttribute("inputs:displacement")
            if displacement and displacement.Get() not in (None, 0.0):
                raise ValueError(
                    f"cannot drop the PreviewSurface with nonzero displacement at {prim.GetPath()}"
                )
            UsdShade.Material(prim).GetDisplacementOutput().DisconnectSource()
            prim.GetChild("PreviewSurface").SetActive(False)
    for prim in prims:
        shader_id = _shader_id(prim) if prim and prim.IsActive() else None
        if shader_id is None:
            continue
        if shader_id == "UsdPreviewSurface":
            opacity = prim.GetAttribute("inputs:opacity")
            links = opacity.GetConnections() if opacity and not opacity.GetNumTimeSamples() else ()
            if len(links) == 1 and links[0].name == "outputs:a":
                texture = stage.GetPrimAtPath(links[0].GetPrimPath())
                if _opaque_texture(texture, opaque_alpha):
                    opacity.SetConnections([])
                    opacity.Set(1.0)
        for attr in prim.GetAttributes():
            links = list(attr.GetConnections())
            for i, link in enumerate(links):
                texture = stage.GetPrimAtPath(link.GetPrimPath())
                if link.name == "outputs:result" and _shader_id(texture) == "UsdUVTexture":
                    channel = "r" if attr.GetTypeName() == Sdf.ValueTypeNames.Float else "rgb"
                    kind = Sdf.ValueTypeNames.Float if channel == "r" else Sdf.ValueTypeNames.Float3
                    UsdShade.Shader(texture).CreateOutput(channel, kind)
                    links[i] = texture.GetPath().AppendProperty("outputs:" + channel)
            if links != list(attr.GetConnections()):
                attr.SetConnections(links)
        outer = _uv_transform(prim)
        links = prim.GetAttribute("inputs:in").GetConnections() if outer else []
        m, b, chained = *(outer or (None, None)), False
        while links and (inner := _uv_transform(stage.GetPrimAtPath(links[0].GetPrimPath()))):
            m, b, chained = m @ inner[0], m @ inner[1] + b, True
            links = stage.GetPrimAtPath(links[0].GetPrimPath()).GetAttribute("inputs:in").GetConnections()
        if not chained:
            continue
        scale = np.linalg.norm(m, axis=0)
        if not np.allclose(m.T @ m, np.diag(scale**2), atol=1e-9):
            raise ValueError(
                f"{prim.GetPath()}: chained UV transforms with shear have no single UsdTransform2d"
            )
        if np.linalg.det(m) < 0:
            scale[1] = -scale[1]
        rotation = m / scale
        prim.GetAttribute("inputs:scale").Set(Gf.Vec2f(*scale))
        prim.GetAttribute("inputs:rotation").Set(
            float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
        )
        prim.GetAttribute("inputs:translation").Set(Gf.Vec2f(*b))
        prim.GetAttribute("inputs:in").SetConnections(links)


def apply_surface_finishes(stage, *, excluded=()):
    """Polish recognized surfaces once, preserving authored coats, MDL and animated inputs."""
    mode = os.environ.get("SIM_RTX_FINISH", "polished")
    if mode == "authored":
        return
    if mode != "polished":
        raise ValueError(f"SIM_RTX_FINISH must be polished or authored, got {mode!r}")
    materials = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
    for prim in materials:
        if any(prim.GetPath().HasPrefix(root) for root in excluded):
            continue
        material = UsdShade.Material(prim)
        mdl = material.GetSurfaceOutput("mdl")
        if mdl and mdl.HasConnectedSource():
            continue
        shader = material.ComputeSurfaceSource()[0]
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        if shader.GetPrim().GetCustomDataByKey("sim:polished"):
            continue
        if _polish_surface(shader, prim.GetName().lower()):
            shader.GetPrim().SetCustomDataByKey("sim:polished", True)


def _constant_shader_input(shader, name, default=None):
    value = shader.GetInput(name)
    if not value:
        return default
    if value.GetAttr().GetConnections() or value.GetAttr().GetNumTimeSamples():
        return None
    return value.Get()


def _polish_surface(shader, key):
    rough = shader.GetInput("roughness")
    if not rough or rough.GetAttr().GetNumTimeSamples():
        return False
    if shader.GetInput("clearcoat") or shader.GetInput("clearcoatRoughness"):
        return False
    source = rough.GetConnectedSource()
    if source:
        node, channel, kind = source
        texture = UsdShade.Shader(node.GetPrim())
        if kind != UsdShade.AttributeType.Output or channel not in ("r", "g"):
            return False
        if not texture or texture.GetIdAttr().Get() != "UsdUVTexture":
            return False
        file = _constant_shader_input(texture, "file")
        if not file:
            return False
        stem = Path(file.path).stem.lower()
        key = stem.removeprefix("t_").removesuffix("_orm").removesuffix("_r")
    else:
        value = _constant_shader_input(shader, "roughness")
        if not value:
            return False
    glass = False
    for finish in _FINISHES:
        if key == finish[0]:
            _, factor, coat, micro = finish
            break
    else:
        if source:
            return False
        metal = _constant_shader_input(shader, "metallic", 0)
        opacity = _constant_shader_input(shader, "opacity", 1)
        if metal is None or opacity is None:
            return False
        if metal > 0.74 and 0.25 <= value <= 0.58:
            factor = 0.78
        elif metal == 0 and 0 < opacity < 0.45 and value < 0.22:
            glass = True
            factor = 0.84
        else:
            return False
        coat = 0
    if source:
        # A sampler can also drive albedo, metallic or other materials. Inherit its
        # UV graph and asset resolution, scaling only this roughness connection.
        scale = _constant_shader_input(texture, "scale", Gf.Vec4f(1))
        bias = _constant_shader_input(texture, "bias", Gf.Vec4f(0))
        if scale is None or bias is None:
            return False
        stage = shader.GetPrim().GetStage()
        path = shader.GetPath().AppendChild("FinishRoughness")
        if stage.GetPrimAtPath(path):
            return False
        sampler = UsdShade.Shader.Define(stage, path)
        sampler.GetPrim().GetInherits().AddInherit(texture.GetPath())
        index = "rg".index(channel)
        for attr, vector in (("scale", scale), ("bias", bias)):
            vector[index] *= factor
            sampler.CreateInput(attr, Sdf.ValueTypeNames.Float4).Set(vector)
        rough.ConnectToSource(sampler.ConnectableAPI(), channel)
    else:
        rough.Set(value * factor)
    if coat:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(coat)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(micro)
    if (glass or coat) and not shader.GetInput("ior"):
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.51)
    return True


def _optical_material_faces(stage, physics, body_paths):
    """Expose opaque faces of mixed polygon meshes to XRDepth on the visibility-only stage."""
    # These meshes receive live Fabric writes. A USD reference cannot inherit those writes.
    dynamic = {name for name, _ in physics.cloths} | {name for name, _ in physics.particle_groups}
    for behavior in physics.behaviors:
        if isinstance(behavior, MeshPrimvars):
            dynamic.update(name for name, _, _ in behavior.mesh_primvars())
        if isinstance(behavior, SwitchedMaterial):
            dynamic.update(name for name, _, _ in behavior.material_bindings())
        if isinstance(behavior, SwitchedVisibility):
            dynamic.update(name for name, _, _ in behavior.visible_prims())
        if isinstance(behavior, NumericOutputs):
            dynamic.update(name for name, _, _, _ in behavior.numeric_outputs())
    dynamic_roots = {Sdf.Path(_behavior_prim_path(physics.task, name)) for name in dynamic}
    moving_bodies = set(map(Sdf.Path, body_paths))
    meshes = []
    prototypes = set()
    iterator = iter(stage.Traverse())
    for prim in iterator:
        if prim.GetPath() in dynamic_roots or prim.IsA(UsdSkel.Root) or prim.IsInstance():
            iterator.PruneChildren()
        elif prim.IsA(UsdGeom.PointInstancer):
            prototypes.update(UsdGeom.PointInstancer(prim).GetPrototypesRel().GetTargets())
        elif prim.IsA(UsdGeom.Mesh) and prim.GetPath() not in moving_bodies:
            meshes.append(UsdGeom.Mesh(prim))
    changed = False
    for mesh in meshes:
        if mesh.GetPath() in prototypes:
            continue
        subsets = UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets()
        if subsets and _partition_optical_mesh(stage, mesh, subsets):
            changed = True
    return changed


def _partition_optical_mesh(stage, mesh, subsets):
    """Reference the original geometry for each material, keeping its indices and primvars intact."""
    source = mesh.GetPrim()
    if (
        mesh.GetSubdivisionSchemeAttr().Get() != "none"
        or mesh.ComputeVisibility() == UsdGeom.Tokens.invisible
        or any(not child.IsA(UsdGeom.Subset) for child in source.GetChildren())
        or any(
            attr.GetNumTimeSamples()
            for attr in (
                mesh.GetVisibilityAttr(),
                mesh.GetFaceVertexCountsAttr(),
                mesh.GetFaceVertexIndicesAttr(),
                mesh.GetHoleIndicesAttr(),
            )
        )
    ):
        return False
    sources = [source, *(subset.GetPrim() for subset in subsets)]
    materials = [UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim() for prim in sources]
    kinds = set()
    for material in set(materials):
        if material:
            shader = UsdShade.Material(material).ComputeSurfaceSource()[0]
            if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
                opacity = shader.GetInput("opacity")
                kinds.add(
                    bool(opacity and (opacity.HasConnectedSource() or opacity.Get() not in (None, 1.0)))
                )
    if len(kinds) < 2:
        return False
    # Preserve render-purpose-specific and unbound groups on the native path.
    if any(
        UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)[0].GetPrim() != material
        for prim, material in zip(sources, materials, strict=True)
        for purpose in (UsdShade.Tokens.preview, UsdShade.Tokens.full)
    ):
        return False
    counts = mesh.GetFaceVertexCountsAttr().Get() or ()
    assignment = np.zeros(len(counts), dtype=np.int32)
    for i, subset in enumerate(subsets, 1):
        indices = subset.GetIndicesAttr()
        if subset.GetElementTypeAttr().Get() != UsdGeom.Tokens.face or indices.GetNumTimeSamples():
            return False
        faces = np.asarray(indices.Get() or (), dtype=int)
        if np.any((faces < 0) | (faces >= len(counts))) or assignment[faces].any():
            return False
        assignment[faces] = i
    groups = {}
    for i in np.unique(assignment):
        material = materials[i]
        if not material:
            return False
        groups.setdefault(material, []).append(i)
    if len(groups) < 2:
        return False
    holes = np.asarray(mesh.GetHoleIndicesAttr().Get() or (), dtype=int)
    if np.any((holes < 0) | (holes >= len(counts))):
        return False
    parent = mesh.GetPath().GetParentPath()
    for i, (material, ids) in enumerate(groups.items()):
        path = parent.AppendChild(f"{mesh.GetPath().name}_Optical{i}")
        while stage.GetPrimAtPath(path):
            path = parent.AppendChild(path.name + "_")
        part = UsdGeom.Mesh.Define(stage, path)
        part.GetPrim().GetReferences().AddInternalReference(mesh.GetPath())
        for child in part.GetPrim().GetChildren():
            child.SetActive(False)
        omitted = ~np.isin(assignment, ids)
        omitted[holes] = True
        part.CreateHoleIndicesAttr(Vt.IntArray.FromNumpy(np.flatnonzero(omitted).astype(np.int32)))
        part.CreateVisibilityAttr(UsdGeom.Tokens.inherited)
        UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(UsdShade.Material(material))
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return True


def _opaque_texture(texture, opaque_alpha):
    """Prove that every sample of this alpha output is opaque, including out-of-range UVs."""
    if _shader_id(texture) != "UsdUVTexture":
        return False
    inputs = {}
    for key in ("file", "wrapS", "wrapT", "scale", "bias", "fallback"):
        attr = texture.GetAttribute(f"inputs:{key}")
        if attr and (attr.GetConnections() or attr.GetNumTimeSamples()):
            return False
        inputs[key] = attr.Get() if attr else None
    if any(inputs[key] not in ("repeat", "mirror", "clamp") for key in ("wrapS", "wrapT")):
        return False
    scale, bias, fallback = (
        inputs[key][3] if inputs[key] is not None else default
        for key, default in (("scale", 1), ("bias", 0), ("fallback", 1))
    )
    asset = inputs["file"]
    return bool(
        scale + bias == 1
        and scale * fallback + bias == 1
        and isinstance(asset, Sdf.AssetPath)
        and asset.resolvedPath
        and opaque_alpha(asset.resolvedPath)
    )


def _opaque_image_alpha(path):
    """Check the native PNG alpha samples without reducing 16-bit alpha to eight bits."""
    import av  # noqa: PLC0415 Decode only authored texture-driven opacity.

    resolver = Ar.GetResolver()
    if resolver.GetExtension(path).lower() != "png":
        return False
    asset = resolver.OpenAsset(Ar.ResolvedPath(path))
    if asset is None:
        return False
    try:
        with av.open(BytesIO(asset.GetBuffer())) as source:
            if source.format.name != "png_pipe":
                return False
            frame = next(source.decode(video=0))
            if frame.format.name not in ("rgba", "rgba64be", "rgba64le"):
                return False
            rgba = frame.to_ndarray()
            return bool(rgba[..., 3].min() == np.iinfo(rgba.dtype).max)
    except (av.FFmpegError, StopIteration, OSError):
        return False


def _uv_transform(prim):
    """A UsdTransform2d as uv -> m @ uv + b (scale, then counter-clockwise rotation, then translation)."""
    if _shader_id(prim) != "UsdTransform2d":
        return None
    angle = np.radians(prim.GetAttribute("inputs:rotation").Get() or 0.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    scale = prim.GetAttribute("inputs:scale").Get()
    translation = prim.GetAttribute("inputs:translation").Get()
    return rotation @ np.diag(scale if scale is not None else (1.0, 1.0)), np.array(translation or (0.0, 0.0))


def _shader_id(prim):
    return UsdShade.Shader(prim).GetIdAttr().Get() if prim and prim.IsA(UsdShade.Shader) else None


def _set_shader_input(shader, name, value_type, value):
    """Author a constant shader input value after clearing any upstream connection."""
    shader_input = shader.CreateInput(name, value_type)
    shader_input.GetAttr().SetConnections([])
    shader_input.GetAttr().Set(value)


def _override_diffuse_color(root, color):
    """Author a diffuse color on the surface shaders owned by this object instance."""
    paths = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdShade.Material):
            material = UsdShade.Material(prim)
            for context in ("", "mdl"):
                shader = material.ComputeSurfaceSource(context)[0]
                if shader and shader.GetPath().HasPrefix(root.GetPath()):
                    paths.add(shader.GetPath())
    stage = root.GetStage()
    rgb = Gf.Vec3f(*color)
    white = Gf.Vec3f(1.0, 1.0, 1.0)
    for path in sorted(paths):
        shader = UsdShade.Shader(editable_prim(stage, path))
        if shader.GetIdAttr().Get() == "UsdPreviewSurface":
            _set_shader_input(shader, "diffuseColor", Sdf.ValueTypeNames.Color3f, rgb)
        mdl_id = shader.GetSourceAssetSubIdentifier("mdl")
        if mdl_id in ("OmniPBR", "OmniPBR_ClearCoat"):
            _set_shader_input(shader, "diffuse_texture", Sdf.ValueTypeNames.Asset, Sdf.ValueBlock())
            _set_shader_input(shader, "diffuse_color_constant", Sdf.ValueTypeNames.Color3f, rgb)
            _set_shader_input(shader, "diffuse_tint", Sdf.ValueTypeNames.Color3f, white)
        elif mdl_id == "OmniPBRBase":
            _set_shader_input(shader, "diffuse_reflection_color", Sdf.ValueTypeNames.Color3f, rgb)
            _set_shader_input(shader, "diffuse_tint", Sdf.ValueTypeNames.Color3f, white)


def surface_arrays(surface, physics, name, *, face_counts=None):
    span, _ = get(physics.particle_groups, name)
    model = physics.model
    vertices, indices, normals = surface.extract(
        physics.state_0.particle_q[span],
        model.particle_radius[span],
        particle_flags=model.particle_flags[span],
    )
    if vertices is None:
        points = np.empty((0, 3), dtype=np.float32)
        indices = np.empty(0, dtype=np.int32)
        return points, points, indices, indices
    n_tris = len(indices) // 3
    counts = face_counts(n_tris) if face_counts is not None else np.full(n_tris, 3, dtype=np.int32)
    return vertices, normals, counts, indices


class RtxRenderer:
    """Path-traced robot cameras over the authored EmbodiGrade materials (the ``sim.render`` contract)."""

    def __init__(
        self,
        task,
        physics,
        *,
        orthographic_cameras=None,
        visibility_depth=False,
        samples_per_pixel=None,
        rtpt_bounces: tuple[int, int] | None = None,
    ):
        device, surfaces, stage, transmissive, cloth_targets, lamps = self._prepare_renderer(
            task, physics, visibility_depth, samples_per_pixel, rtpt_bounces
        )
        self._prepare_body_paths(task, physics, stage, orthographic_cameras, transmissive)
        transform_paths = self._prepare_transform_buffers(
            stage, device, transmissive, samples_per_pixel, rtpt_bounces
        )
        self._start_runtime(
            task,
            physics,
            stage,
            surfaces,
            transform_paths,
            device,
            samples_per_pixel,
            lamps,
            cloth_targets,
        )

    def _prepare_renderer(self, task, physics, visibility_depth, samples_per_pixel, rtpt_bounces):
        import ovrtx  # noqa: PLC0415 (b) Optional RTX runtime, unused by the tiled backend.
        import ovstage  # noqa: PLC0415 (b) Optional RTX stage runtime, unused by the tiled backend.

        device = physics.model.device
        if not device.is_cuda:
            raise ValueError("RTX rendering requires a CUDA simulation device")
        if rtpt_bounces is not None:
            if samples_per_pixel is not None:
                raise ValueError("rtpt_bounces requires real-time path tracing")
            if len(rtpt_bounces) != 2 or any(type(n) is not int or n < 0 for n in rtpt_bounces):
                raise ValueError("rtpt_bounces must contain two nonnegative integers")
        surfaces = water_surfaces(task, physics)
        self.numeric_fields = tuple(b for b in physics.behaviors if isinstance(b, NumericOutputs))
        self.numeric_values = _numeric_values(task, self.numeric_fields)
        stage, self.cameras, lamps, transmissive, cloth_targets = _compose_render_stage(
            task, physics, surfaces, numeric_values=self.numeric_values
        )
        self.visibility_depth_cameras = frozenset(
            cam.name for cam, _, _ in self.cameras if visibility_depth and cam.depth
        )
        for name in self.visibility_depth_cameras:
            depth = stage.GetPrimAtPath(f"/Render/Vars/{name}_DistanceToImagePlaneSD")
            depth.GetAttribute("sourceName").Set("XRDepth")
        self._ovrtx = ovrtx
        self._ovstage = ovstage
        return device, surfaces, stage, transmissive, cloth_targets, lamps

    def _prepare_body_paths(self, task, physics, stage, orthographic_cameras, transmissive):
        labels = list(physics.model.body_label)
        arm_bodies = tuple(
            b for p in task.robot.parts if p.kind == "arm" for b in physics.bindings[p.name].bodies
        )
        if task.robot.assembly_usd:
            arm_bodies += physics.bindings["chassis"].bodies
        visible = tuple(prim_name(o.name) for o in task.all_objects if o.visible)
        cache = UsdGeom.XformCache()

        def world(path):
            return np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T

        self.paths, bodies = [], []
        for body, label in enumerate(labels):
            path = RIG + label if body in arm_bodies else WORLD + label
            if task.scene_usd and body not in arm_bodies and stage.GetPrimAtPath(label):
                path = label
            if (
                body in arm_bodies or path == label or label.split("/")[1] in visible
            ) and stage.GetPrimAtPath(path).IsValid():
                self.paths.append(path)
                bodies.append(body)
        self.optical_material_faces = bool(self.visibility_depth_cameras) and _optical_material_faces(
            stage, physics, self.paths
        )
        self.bodies = np.array(bodies, dtype=int)
        self.b0 = np.array([world(p) for p in self.paths]).reshape(-1, 4, 4)
        body_rows = {Sdf.Path(path): row for row, path in enumerate(self.paths)}

        def parent_binding(path):
            prim = stage.GetPrimAtPath(path)
            xform = UsdGeom.Xformable(prim)
            if xform and xform.GetResetXformStack():
                return np.eye(4), -1
            parent = prim.GetParent()
            parent_world = np.array(cache.GetLocalToWorldTransform(parent)).T
            while not parent.IsPseudoRoot():
                row = body_rows.get(parent.GetPath())
                if row is not None:
                    return parent_world, row
                xform = UsdGeom.Xformable(parent)
                if xform and xform.GetResetXformStack():
                    break
                parent = parent.GetParent()
            return parent_world, -1

        parent_bindings = [parent_binding(path) for path in self.paths]
        parents = np.array([matrix for matrix, _ in parent_bindings]).reshape(-1, 4, 4)
        self.inv_parent0 = np.linalg.inv(parents)
        self.ancestor = np.array([row for _, row in parent_bindings], dtype=int)
        # Studio can compose the stage at edited poses while reusing the original
        # Newton model. Express the body's rest pose in the same layout as b0.
        rest = column_matrices(physics.model.body_q.numpy())

        def place_rest(bodies, original, placed):
            before, after = column_matrices((original, placed))
            indices = list(bodies)
            rest[indices] = (after @ np.linalg.inv(before)) @ rest[indices]

        built = physics.model_task
        if task.objects is not built.objects or task.fixtures is not built.fixtures:
            for name, bodies, _, _ in physics.objects:
                original, placed = built.object(name).pose, task.object(name).pose
                if bodies and original != placed:
                    place_rest(bodies, original, placed)
        if not task.robot.source and task.robot.base != built.robot.base:
            place_rest(arm_bodies, built.robot.base, task.robot.base)
        self.inv_w0 = np.linalg.inv(rest[self.bodies])

        if orthographic_cameras is not None:
            delta = column_matrices(physics.render_body_q()[self.bodies]) @ self.inv_w0
            motion = dict(zip(map(Sdf.Path, self.paths), delta, strict=True))
            self.cameras.extend(
                _add_camera(stage, cam, "/Render/Cameras", transmissive, projection="orthographic")
                for cam in orthographic_cameras(stage, motion)
            )

    def _prepare_transform_buffers(self, stage, device, transmissive, samples_per_pixel, rtpt_bounces):
        self.delta_inputs = (
            wp.array(self.bodies, dtype=int, device=device),
            wp.array(self.inv_w0, dtype=wp.mat44d, device=device),
        )
        self.local_inputs = (
            wp.array(self.ancestor, dtype=int, device=device),
            wp.array(self.inv_parent0, dtype=wp.mat44d, device=device),
            wp.array(self.b0, dtype=wp.mat44d, device=device),
        )
        self.deltas = wp.empty(len(self.bodies), dtype=wp.mat44d, device=device)

        # Attached OVRTX can retain imported world poses on descendants without a local write.
        inherited = {Sdf.Path(path) for path in self.paths}
        pending_scopes, transform_scopes = set(), set()
        child_paths, child_matrices = [], []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            path = prim.GetPath()
            if path in inherited or path.GetParentPath() not in inherited:
                continue
            xform = UsdGeom.Xformable(prim)
            if xform and xform.GetResetXformStack():
                continue
            inherited.add(path)
            if not xform:
                if (not prim.GetTypeName() or prim.IsA(UsdGeom.Scope)) and not prim.IsInstanceProxy():
                    pending_scopes.add(path)
                continue

            # Give untyped groups and scopes above moving geometry a local transform.
            # Otherwise the attached population can stop propagating later body updates.
            scopes = []
            parent = path.GetParentPath()
            while parent in pending_scopes:
                pending_scopes.remove(parent)
                scopes.append(parent)
                parent = parent.GetParentPath()
            transform_scopes.update(scopes)
            child_paths.extend(map(str, reversed(scopes)))
            child_matrices.extend(np.eye(4) for _ in scopes)
            child_paths.append(str(path))
            child_matrices.append(np.array(xform.GetLocalTransformation()))
        for path in sorted(transform_scopes):
            UsdGeom.Xform.Define(stage, path)
        transform_paths = self.paths + child_paths
        matrices = np.empty((len(transform_paths), 4, 4), dtype=np.float64)
        self.child_matrices = np.asarray(child_matrices).reshape(-1, 4, 4)
        matrices[len(self.paths) :] = self.child_matrices
        self.transform_matrices = wp.array(matrices, dtype=wp.mat44d, device=device)
        self.child_paths = child_paths
        if rtpt_bounces is not None:
            # Light passing through multiple bottles needs both a longer path and extra refractions.
            total, extra = rtpt_bounces
            for _, _, path in self.cameras:
                product = stage.GetPrimAtPath(path)
                product.CreateAttribute("omni:rtx:rtpt:maxBounces", Sdf.ValueTypeNames.UInt).Set(total)
                product.CreateAttribute(
                    "omni:rtx:rtpt:extraSpecularAndTransmissiveBounces", Sdf.ValueTypeNames.UInt
                ).Set(extra)
        if samples_per_pixel is not None:
            if not isinstance(samples_per_pixel, int) or samples_per_pixel <= 0:
                raise ValueError("samples_per_pixel must be a positive integer")
            for _, _, path in self.cameras:
                product = stage.GetPrimAtPath(path)
                product.GetAttribute("omni:rtx:rendermode").Set("PathTracing")
                product.CreateAttribute("omni:rtx:pt:samplesPerIteration", Sdf.ValueTypeNames.Int).Set(
                    samples_per_pixel
                )
                product.CreateAttribute("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt).Set(
                    samples_per_pixel
                )
                # Sparse captures must sample the lights at this pose without a warm light cache.
                product.CreateAttribute("omni:rtx:pt:lightCache:enabled", Sdf.ValueTypeNames.Bool).Set(False)
                if transmissive:
                    # PT has separate limits from RTPT. Nested vessels cross both faces of each
                    # wall and still need a light path beyond the last refractive interface.
                    product.CreateAttribute("omni:rtx:pt:limits:maxBounces", Sdf.ValueTypeNames.UInt).Set(10)
                    product.CreateAttribute(
                        "omni:rtx:pt:limits:extraSpecularAndTransmissiveBounces", Sdf.ValueTypeNames.UInt
                    ).Set(24)
        return transform_paths

    def _start_runtime(
        self,
        task,
        physics,
        stage,
        surfaces,
        transform_paths,
        device,
        samples_per_pixel,
        lamps,
        cloth_targets,
    ):
        self._usd_stage = stage
        child_rows = {path: i for i, path in enumerate(self.child_paths)}
        self.numeric_xforms = {}
        for key in self.numeric_values:
            name, relative, attribute = key
            path = _behavior_prim_path(task, name, relative)
            if attribute.startswith("xformOp:") and path in child_rows:
                self.numeric_xforms[key] = child_rows[path], stage.GetPrimAtPath(path).GetAttribute(attribute)

        self.rtx = self.stage = None
        self.queries = []
        self._gpu_rgb_buffers = [None] * len(self.cameras)
        self._rgb_buffers = {}
        self._depth_buffers = {}
        self._face_counts = wp.empty(0, dtype=wp.int32, device=device)
        self.ordinal = 1
        self.last_frame = None
        self._realtime = samples_per_pixel is None
        self._warm_products = set()
        os.environ.setdefault(STREAMING_TIMEOUT, "120")
        os.environ.setdefault("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1")
        machine_cache = Path(
            os.environ.get("OVRTX_CONFIG_CACHE_ROOT_PATH", f"/log/ovrtx/{self._ovrtx.__version__}")
        )
        os.environ.setdefault("OPTIX_CACHE_PATH", str(machine_cache / "optix"))
        with DATASTORE_LOCK:
            datastore = _process_datastore(machine_cache)
        try:
            # OVRTX's read_gpu_transforms path skips per-frame PointInstancer position updates.
            has_point_instancers = any(get(surfaces, name) is None for name, _ in physics.particle_groups)
            config = self._ovrtx.RendererConfig(
                log_level="error",
                enable_crash_reporter=False,  # Breakpad writes carb.tasking dumps in the working directory.
                active_cuda_gpus=str(device.ordinal),
                cache_root_path=str(machine_cache),
                datastore_cache=datastore,
                texture_streaming_mode="disable",
                selection_outline_enabled=False,
                enable_spg=False,
                read_gpu_transforms=not has_point_instancers,
            )
            self.rtx = self._ovrtx.Renderer(config=config)
            self.stage = self._ovstage.Stage(f"{prim_name(task.id)}_{uuid4().hex}")
            self._ovstage.population.open_usd_from_string(
                self.stage, stage.GetRootLayer().ExportToString(), self.ordinal
            )
            self.stage.advance_write_floor(self.ordinal).wait()
            self.rtx.attach_ovstage(self.stage)
            self.path_dictionary = self._ovstage.PathDictionary(self.stage)
            self.transform_query = self.query(transform_paths) if transform_paths else None
            self.lamps = tuple(lamp for lamp, _ in lamps)
            self.lamp_query = self.query([path for _, path in lamps]) if lamps else None
            self.indicators = tuple(
                b for b in physics.behaviors if isinstance(b, EmissiveIndicator) and b.obj.visible
            )
            self.indicator_queries = {
                b: self.query([_behavior_prim_path(task, b.obj.name, b.shader_path)]) for b in self.indicators
            }
            self.indicator_mdl_queries = {
                b: self.query([_behavior_prim_path(task, b.obj.name, b.mdl_shader_path)])
                for b in self.indicators
                if b.mdl_shader_path
            }
            self.indicator_colors = {b: b.emissive_color for b in self.indicators}
            self.material_switches = tuple(b for b in physics.behaviors if isinstance(b, SwitchedMaterial))
            self.bound_materials = {
                (name, relative): material
                for switch in self.material_switches
                for name, relative, material in switch.material_bindings()
                if task.object(name).visible
            }
            self.material_queries = {
                key: self.query([_behavior_prim_path(task, *key)]) for key in self.bound_materials
            }
            self.numeric_queries = {
                (name, relative): self.query([_behavior_prim_path(task, name, relative)])
                for name, relative in dict.fromkeys(
                    key[:2] for key in self.numeric_values if key not in self.numeric_xforms
                )
            }
            self.mesh_fields = tuple(b for b in physics.behaviors if isinstance(b, MeshPrimvars))
            self.mesh_queries = {
                (name, relative): self.query([_behavior_prim_path(task, name, relative)])
                for name, relative in {
                    (name, relative)
                    for field in self.mesh_fields
                    for name, relative, _ in field.mesh_primvars()
                    if task.object(name).visible
                }
            }
            self.mesh_values = {}
            self.switches = tuple(b for b in physics.behaviors if isinstance(b, SwitchedVisibility))
            screens = [
                (name, relative)
                for switch in self.switches
                for name, relative, _ in switch.visible_prims()
                if task.object(name).visible
            ]
            self.switch_queries = {
                (name, relative): self.query([_behavior_prim_path(task, name, relative)])
                for name, relative in screens
            }
            self.visibility = {
                (name, relative): visible
                for switch in self.switches
                for name, relative, visible in switch.visible_prims()
            }
            self.visibility_tokens = (
                tuple(self.path_dictionary.intern_token(value) for value in ("invisible", "inherited"))
                if screens
                else ()
            )
            self.lamp_intensities = tuple(lamp.intensity for lamp in self.lamps)
            self.particles = tuple(
                (name, self.query([f"{WORLD}/{prim_name(name)}"]), get(surfaces, name))
                for name, _ in physics.particle_groups
            )
            self.particle_masks = {
                liquid.name: _inactive_liquid_ids(physics, liquid.name)
                for liquid in task.liquids
                if get(surfaces, liquid.name) is None
            }
            self.cloths = tuple(
                (name, self.query([path]), inverse, local, binding)
                for name, path, inverse, local, binding in cloth_targets
            )
        except BaseException:
            self.close()
            raise

    def reset(self):
        """Clear accumulated rendering history before a discontinuous state change."""
        if self.rtx is not None:
            self.rtx.reset()
        self.last_frame = None
        self._warm_products.clear()

    def render(self, env, *, cameras=None):
        physics = env.physics
        # ovrtx returns product/frame/var mappings at its tensor serialization boundary.
        selected = select_cameras(
            tuple(enumerate(self.cameras)), cameras, name_of=lambda entry: entry[1][0].name
        )
        self.depth_frames = {}
        if not selected:
            return []
        frame = physics.frame
        # Consecutive video samples can be several control steps apart. Cuts call reset() explicitly.
        if self.last_frame is not None and (
            frame < self.last_frame or (not self._realtime and frame != self.last_frame + 1)
        ):
            self.reset()
        self.ordinal += 1
        pending = []
        commits = []
        invalidations = []
        failed = False
        try:
            self._update_numeric_outputs(pending=pending, commits=commits, invalidations=invalidations)
            self.sync(physics.render_body_transforms(), pending=pending)
            intensities = tuple(lamp.intensity for lamp in self.lamps)
            if intensities != self.lamp_intensities:
                arr = np.asarray(intensities, dtype=np.float32)
                values = self._ovstage.make_dltensor(arr)
                pending.append(
                    (
                        arr,
                        values,
                        self.stage.write_attribute(
                            self.lamp_query, "inputs:intensity", self.ordinal, values, is_array=False
                        ),
                    )
                )
                commits.append((setattr, self, "lamp_intensities", intensities))
                invalidations.append((setattr, self, "lamp_intensities", None))
            for indicator in self.indicators:
                color = indicator.emissive_color
                if color != self.indicator_colors[indicator]:
                    dtype = self._ovstage.numpy_to_dldatatype(np.dtype(np.float32), lanes=3)
                    arr = np.asarray(color, dtype=np.float32)
                    values = self._ovstage.make_dltensor(arr, dtype=dtype, shape=[1], ndim=1)
                    pending.append(
                        (
                            arr,
                            values,
                            self.stage.write_attribute(
                                self.indicator_queries[indicator],
                                "inputs:emissiveColor",
                                self.ordinal,
                                values,
                                is_array=False,
                                semantic=self._ovstage.AttributeSemantic.COLOR,
                            ),
                        )
                    )
                    invalidations.append((self.indicator_colors.__setitem__, indicator, None))
                    if indicator.mdl_shader_path:
                        weight = np.asarray([float(any(color))], dtype=np.float32)
                        weight_tensor = self._ovstage.make_dltensor(weight)
                        pending.append(
                            (
                                weight,
                                weight_tensor,
                                self.stage.write_attribute(
                                    self.indicator_mdl_queries[indicator],
                                    "inputs:emission_weight",
                                    self.ordinal,
                                    weight_tensor,
                                    is_array=False,
                                ),
                            )
                        )
                    commits.append((self.indicator_colors.__setitem__, indicator, color))
            for switch in self.material_switches:
                for name, relative, material in switch.material_bindings():
                    key = (name, relative)
                    query = self.material_queries.get(key)
                    if query is not None and self.bound_materials[key] != material:
                        path_id = self.path_dictionary.intern_path(
                            _behavior_prim_path(physics.task, name, material)
                        )
                        arr = np.asarray([path_id], dtype=np.uint64)
                        values = self._ovstage.make_dltensor(arr)
                        pending.append(
                            (
                                arr,
                                values,
                                self.stage.write_attribute(
                                    query,
                                    "material:binding",
                                    self.ordinal,
                                    values,
                                    is_array=True,
                                    semantic=self._ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID,
                                ),
                            )
                        )
                        commits.append((self.bound_materials.__setitem__, key, material))
                        invalidations.append((self.bound_materials.__setitem__, key, None))
            for switch in self.switches:
                for name, relative, visible in switch.visible_prims():
                    key = (name, relative)
                    if (query := self.switch_queries.get(key)) is not None and self.visibility[
                        key
                    ] != visible:
                        token = np.array([self.visibility_tokens[int(visible)]], dtype=np.uint64)
                        values = self._ovstage.make_dltensor(token)
                        pending.append(
                            (
                                token,
                                values,
                                self.stage.write_attribute(
                                    query,
                                    "visibility",
                                    self.ordinal,
                                    values,
                                    is_array=False,
                                    semantic=self._ovstage.AttributeSemantic.TOKEN_ID,
                                ),
                            )
                        )
                        commits.append((self.visibility.__setitem__, key, visible))
                        invalidations.append((self.visibility.__setitem__, key, None))
            for field in self.mesh_fields:
                for key, values in field.mesh_primvars().items():
                    name, relative, attribute = key
                    query = self.mesh_queries.get((name, relative))
                    if query is not None and values is not self.mesh_values.get(key):
                        self.write_array(query, attribute, values, pending=pending)
                        commits.append((self.mesh_values.__setitem__, key, values))
                        invalidations.append((self.mesh_values.__setitem__, key, None))
            for name, query, surface in self.particles:
                if surface is None:
                    self.write_array(query, "positions", physics.particles(name)[0], pending=pending)
                    if name in self.particle_masks:
                        invisible = _inactive_liquid_ids(physics, name)
                        if not np.array_equal(invisible, self.particle_masks[name]):
                            self.write_array(query, "invisibleIds", invisible, pending=pending)
                            commits.append((self.particle_masks.__setitem__, name, invisible))
                            invalidations.append((self.particle_masks.__setitem__, name, None))
                else:
                    arrays = surface_arrays(surface, physics, name, face_counts=self._triangle_counts)
                    for attr, values in zip(
                        ("points", "normals", "faceVertexCounts", "faceVertexIndices"), arrays, strict=True
                    ):
                        self.write_array(query, attr, values, pending=pending)
            for name, query, inverse, local, binding in self.cloths:
                points = physics.cloth(name)[0]
                if binding is not None:
                    target_points = _deform_cloth_target(binding, points, inverse)
                else:
                    wp.launch(
                        mesh_local_points,
                        len(points),
                        inputs=[points, inverse],
                        outputs=[local],
                        device=points.device,
                    )
                    target_points = local
                self.write_array(query, "points", target_points, pending=pending)
        except BaseException:
            failed = True
            raise
        finally:
            first_error = None
            for *_, op in pending:
                try:
                    op.wait()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            if failed or first_error is not None:
                for fn, *args in invalidations:
                    fn(*args)
            if not failed and first_error is not None:
                raise first_error
        try:
            self.stage.advance_write_floor(self.ordinal).wait()
        except BaseException:
            for fn, *args in invalidations:
                fn(*args)
            raise
        for fn, *args in commits:
            fn(*args)
        requested = {p for _, (_, _, p) in selected}
        products = self.rtx.step(
            render_products=requested, delta_time=physics.control_dt, ordinal=self.ordinal
        )
        if self._realtime:
            # Accumulate at a fixed pose and ordinal. Only the final iteration needs a host copy.
            cold = requested - self._warm_products
            if cold:
                for _ in range(RTPT_FIRST_ITERATIONS - RTPT_FRAME_ITERATIONS):
                    self.rtx.step(render_products=cold, delta_time=RTPT_ACCUMULATION_DT, ordinal=self.ordinal)
            for _ in range(RTPT_FRAME_ITERATIONS - 1):
                products = self.rtx.step(
                    render_products=requested, delta_time=RTPT_ACCUMULATION_DT, ordinal=self.ordinal
                )
            self._warm_products.update(requested)
        self.last_frame = frame
        device = physics.model.device
        stream = wp.get_stream(device)
        rgb_hosts = []
        depth_hosts = []
        with ExitStack() as stack:
            mapped_rgb = []
            mapped_depth = []
            for index, (cam, _, product) in selected:
                render_frame = products[product].frames[0]
                var = next(v for k, v in render_frame.render_vars.items() if "LdrColor" in k)
                mapped_rgb.append(
                    (index, product, stack.enter_context(var.map(device=self._ovrtx.Device.CUDA)))
                )
                if cam.depth:
                    depth = next(
                        v for k, v in render_frame.render_vars.items() if "DistanceToImagePlaneSD" in k
                    )
                    mapped_depth.append(
                        (cam, product, stack.enter_context(depth.map(device=self._ovrtx.Device.CUDA)))
                    )
            launched = False
            try:
                for index, product, mapping in mapped_rgb:
                    _, ordinal = mapping.__dlpack_device__()
                    if ordinal != device.ordinal:
                        raise RuntimeError(
                            f"OVRTX mapped {product} on cuda:{ordinal} while Newton uses {device}. "
                            "Run RTX environments for different GPUs in separate processes."
                        )
                    mapping.wait()
                    rgba = wp.from_dlpack(mapping, dtype=wp.vec4ub)
                    rgb_shape = (rgba.shape[0], rgba.shape[1], 3)
                    gpu_rgb = self._gpu_rgb_buffers[index]
                    if gpu_rgb is None or gpu_rgb.shape != rgb_shape:
                        gpu_rgb = wp.empty(rgb_shape, dtype=wp.uint8, device=device)
                        self._gpu_rgb_buffers[index] = gpu_rgb
                    host_rgb = self._rgb_buffers.get(product)
                    if host_rgb is None or host_rgb.shape != rgb_shape:
                        host_rgb = wp.empty(rgb_shape, dtype=wp.uint8, device="cpu", pinned=True)
                        self._rgb_buffers[product] = host_rgb
                    launched = True
                    wp.launch(rgba_to_rgb, dim=rgba.shape, inputs=[rgba, gpu_rgb], device=device)
                    wp.copy(host_rgb, gpu_rgb)
                    del rgba
                    rgb_hosts.append(host_rgb)
                for cam, product, mapping in mapped_depth:
                    mapping.wait()
                    depth_gpu = wp.from_dlpack(mapping, dtype=wp.float32)
                    host_depth = self._depth_buffers.get(product)
                    if host_depth is None or host_depth.shape != depth_gpu.shape:
                        host_depth = wp.empty(depth_gpu.shape, dtype=wp.float32, device="cpu", pinned=True)
                        self._depth_buffers[product] = host_depth
                    launched = True
                    wp.copy(host_depth, depth_gpu)
                    del depth_gpu
                    depth_hosts.append((cam, host_depth))
            finally:
                if launched:
                    wp.synchronize_stream(stream)
        images = [host_rgb.numpy().copy() for host_rgb in rgb_hosts]
        for cam, host_depth in depth_hosts:
            w, h = cam.resolution
            distances = host_depth.numpy().reshape(h, w)
            if cam.name in self.visibility_depth_cameras:
                # XRDepth is reversed perspective clip depth; keep the metric output contract.
                near, far = cam.clipping_range
                self.depth_frames[cam.name] = np.where(
                    distances > 0, near * far / (near + distances * (far - near)), np.inf
                )
            else:
                self.depth_frames[cam.name] = distances.copy()
        return images

    def _triangle_counts(self, count: int) -> wp.array:
        if len(self._face_counts) < count:
            self._face_counts = wp.full(count, 3, dtype=wp.int32, device=self._face_counts.device)
        return self._face_counts[:count]

    def _update_numeric_outputs(self, *, pending=None, commits=None, invalidations=None):
        dirty_xforms = []
        for field in self.numeric_fields:
            for name, relative, attribute, value in field.numeric_outputs():
                key = (name, relative, attribute)
                if key not in self.numeric_values or value == self.numeric_values[key]:
                    continue
                if key in self.numeric_xforms:
                    row, attr = self.numeric_xforms[key]
                    dirty_xforms.append((row, attr, key, value))
                else:
                    payload = (
                        (value.GetReal(), *value.GetImaginary()) if isinstance(value, Gf.Quatf) else value
                    )
                    array = np.atleast_1d(
                        np.asarray(payload, dtype=np.bool_ if isinstance(value, bool) else np.float32)
                    )
                    dtype = self._ovstage.numpy_to_dldatatype(array.dtype, lanes=array.size)
                    values = self._ovstage.make_dltensor(array, dtype=dtype, shape=[1], ndim=1)
                    op = self.stage.write_attribute(
                        self.numeric_queries[name, relative], attribute, self.ordinal, values, is_array=False
                    )
                    if pending is None:
                        op.wait()
                        self.numeric_values[key] = value
                    else:
                        pending.append((array, values, op))
                        commits.append((self.numeric_values.__setitem__, key, value))
                        if invalidations is not None:
                            invalidations.append((self.numeric_values.__setitem__, key, None))
        if dirty_xforms:
            try:
                for row, attr, _, value in dirty_xforms:
                    attr.Set(value)
                    self.child_matrices[row] = np.array(
                        UsdGeom.Xformable(attr.GetPrim()).GetLocalTransformation()
                    )
                self.transform_matrices[len(self.paths) :].assign(self.child_matrices)
            except BaseException:
                for _, _, key, _ in dirty_xforms:
                    self.numeric_values[key] = None
                raise
            for _, _, key, value in dirty_xforms:
                self.numeric_values[key] = value

    def sync(self, body_q, *, pending=None):
        """Publish parent-relative USD matrices on the simulation stream."""
        if self.transform_query is not None:
            matrices = self.transform_matrices
            device = matrices.device
            if isinstance(body_q, np.ndarray):
                body_q = wp.array(body_q, dtype=wp.transform, device=device)
            wp.launch(body_deltas, len(self.bodies), [body_q, *self.delta_inputs, self.deltas], device=device)
            wp.launch(
                usd_local_matrices,
                len(self.bodies),
                [self.deltas, *self.local_inputs, matrices],
                device=device,
            )
            dtype = self._ovstage.numpy_to_dldatatype(np.dtype(np.float64), lanes=16)
            values = self._ovstage.make_dltensor(matrices, dtype=dtype, shape=[len(matrices)], ndim=1)
            op = self.stage.write_attribute(
                self.transform_query,
                "omni:xform",
                self.ordinal,
                values,
                is_array=False,
                semantic=self._ovstage.AttributeSemantic.MATRIX,
                cuda_stream=wp.get_stream(device).cuda_stream,
            )
            if pending is None:
                op.wait()
            else:
                pending.append((matrices, values, op))

    def local_matrices(self, body_q: np.ndarray | wp.array) -> np.ndarray:
        if isinstance(body_q, wp.array):
            body_q = body_q.numpy()
        delta = column_matrices(body_q[self.bodies]) @ self.inv_w0
        parent = np.where((self.ancestor >= 0)[:, None, None], delta[np.maximum(self.ancestor, 0)], np.eye(4))
        local = self.inv_parent0 @ np.linalg.inv(parent) @ delta @ self.b0
        return np.transpose(local, (0, 2, 1))

    def write_array(self, query, attribute, points, *, pending=None):
        stream = None
        if isinstance(points, wp.array):
            if points.device.is_cuda:
                stream = wp.get_stream(points.device).cuda_stream
            if points.dtype == wp.vec3:
                dtype = self._ovstage.numpy_to_dldatatype(np.dtype(np.float32), lanes=3)
                values = self._ovstage.make_dltensor(points, dtype=dtype, shape=[len(points)], ndim=1)
            else:
                values = self._ovstage.make_dltensor(points)
        else:
            points = np.ascontiguousarray(points)
            lanes = points.shape[1] if points.ndim == 2 else 1
            dtype = self._ovstage.numpy_to_dldatatype(points.dtype, lanes=lanes)
            values = self._ovstage.make_dltensor(points, dtype=dtype, shape=[len(points)], ndim=1)
        op = self.stage.write_attribute(
            query, attribute, self.ordinal, values, is_array=True, cuda_stream=stream
        )
        if pending is None:
            op.wait()
        else:
            pending.append((points, values, op))

    def query(self, paths):
        path_list = self.path_dictionary.create_path_list_from_strings(paths)
        try:
            query = self.stage.query_from_path_list(path_list)
        except Exception:
            self.path_dictionary.destroy_path_list(path_list)
            raise
        self.queries.append((path_list, query))
        return query

    def close(self):
        try:
            for paths, query in self.queries:
                query.release().wait()
                self.path_dictionary.destroy_path_list(paths)
            self.queries.clear()
        finally:
            try:
                if self.rtx is not None:
                    # Destroy releases its stage retain without rebuilding the renderer.
                    self.rtx.destroy()
                    self.rtx = None
            finally:
                if self.stage is not None:
                    self.stage.destroy()
                    self.stage = None


@cache
def _process_datastore(root: Path) -> str:
    """Keep one local UJITSO datastore for the lifetime of the OVRTX process."""
    root.mkdir(parents=True, exist_ok=True)
    directory = TemporaryDirectory(prefix="ujitso-", dir=root)
    # Register before OVRTX initializes so its shutdown completes before cleanup.
    register(directory.cleanup)
    return f"local://{directory.name}"
