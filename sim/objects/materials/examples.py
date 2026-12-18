# SPDX-License-Identifier: Apache-2.0
"""Local USD geometry for the Newton material workbench (RoboSimStudio-style example assets).

Regenerate with `python -m sim.objects.materials.examples [asset ids]`; the cable and brush examples are
built as Newton capsule rods at scene-build time by sim/objects/obj.py.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import newton
import numpy as np
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from sim.objects.materials.solids import ROD_PRESETS, add_rod
from sim.objects.package import decode_manifest
from sim.objects.registry import ASSET_CATALOG, OBJECTS, catalog_object_entries, object_package_path
from sim.utils import ASSETS, get
from sim.utils.geometry import transform, transform_points

LABEL_TAB_HALF = (0.021, 0.008, 0.0015)


def generate_example_asset(geometry, path):
    """Regenerate the recipe declared by the owning package."""
    shape = get(geometry, "example")
    rod = get(geometry, "rod")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Sample").GetPrim())
    if shape == "bench":
        _box(stage, "/Sample/Top", (0, 0, -0.035), (0.55, 0.60, 0.035), (0.55, 0.43, 0.32))
        for i, (x, y) in enumerate(((-0.46, -0.50), (-0.46, 0.50), (0.46, -0.50), (0.46, 0.50))):
            _box(stage, f"/Sample/Leg{i}", (x, y, -0.405), (0.03, 0.03, 0.335), (0.28, 0.24, 0.20))
    elif shape == "tray":
        _container(stage, (0.075, 0.060), 0.015, 0.056, (0.25, 0.44, 0.54))
    elif shape == "honey_cup":
        _container(stage, (0.025, 0.025), 0.008, 0.070, (0.85, 0.85, 0.88))
    elif shape == "box":
        UsdPhysics.RigidBodyAPI.Apply(stage.GetDefaultPrim())
        _box(stage, "/Sample/Box", (0, 0, 0), (0.05, 0.06, 0.025), (0.65, 0.53, 0.37))
    elif shape == "label_tab":
        root = stage.GetDefaultPrim()
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.03)
        _box(stage, "/Sample/Tab", (0, 0, 0), LABEL_TAB_HALF, (0.15, 0.40, 0.72))
    elif rod:
        if handle := get(rod, "handle"):
            UsdGeom.Xform.Define(stage, "/Sample/Handle")
            _box(stage, "/Sample/Handle/Box", (0, 0, 0), get(handle, "half"), get(handle, "color"))
        for row, (points, radius) in enumerate(_rod_geometry(rod)):
            for segment, (start, end) in enumerate(zip(points[:-1], points[1:], strict=True)):
                capsule = UsdGeom.Capsule.Define(stage, f"/Sample/Segment_{row}_{segment}")
                capsule.CreateRadiusAttr(radius)
                capsule.CreateHeightAttr(float(np.linalg.norm(end - start)))
                capsule.CreateAxisAttr(UsdGeom.Tokens.z)
                capsule.CreateDisplayColorAttr([Gf.Vec3f(0.30, 0.43, 0.55)])
                capsule.AddTranslateOp().Set(Gf.Vec3d(*((start + end) / 2)))
                rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(end - start))).GetQuat()
                capsule.AddOrientOp().Set(Gf.Quatf(rotation))
    else:
        recipe = get(
            (
                ("sheet", (lambda: sheet_grid((0.297, 0.21), (28, 20)), (0.91, 0.89, 0.78))),
                (
                    "paper_label",
                    (lambda: sheet_grid((0.04, 0.08), (8, 15)), (0.43, 0.68, 0.85)),
                ),
                ("fleece", (fleece_mesh, (0.61, 0.49, 0.67))),
                ("foam", (foam_mesh, (0.91, 0.64, 0.13))),
                ("ring", (ring_mesh, (0.25, 0.48, 0.47))),
            ),
            shape,
        )
        if recipe is None:
            raise ValueError(f"Unknown example geometry {shape!r}")
        mesh, color = recipe
        write_example_geometry(stage, *mesh(), color)
    write_example_stage(stage, path)


def write_example_stage(stage, path):
    """Publish an asset atomically so concurrent readers see a complete USD."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        generated = Path(temporary) / path.name
        if not stage.GetRootLayer().Export(str(generated)):
            raise RuntimeError(f"Failed to generate the example USD at {path}")
        generated.replace(path)


def write_example_geometry(stage, points, cells, color):
    """Write the deformable mesh in the stage's existing asset root."""
    root = stage.GetDefaultPrim().GetPath()
    volume = cells.shape[1] == 4
    points = points.astype(np.float32)
    cells = cells.astype(np.int32)
    geometries = []
    if volume:
        flipped = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]]) < 0
        cells[flipped] = cells[flipped][:, (0, 1, 3, 2)]
        mesh = UsdGeom.TetMesh.Define(stage, root.AppendChild("Volume"))
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh.CreateTetVertexIndicesAttr(Vt.Vec4iArray.FromNumpy(cells))
        geometries.append(mesh)
        cells = newton.TetMesh(points, cells).surface_tri_indices.reshape(-1, 3)
    skin = UsdGeom.Mesh.Define(stage, root.AppendChild("Surface"))
    skin.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    skin.CreateDoubleSidedAttr(True)
    skin.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    skin.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(cells), 3, dtype=np.int32)))
    skin.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(cells.astype(np.int32).ravel()))
    rest = skin.GetPrim().CreateAttribute("omniphysics:restShapePoints", Sdf.ValueTypeNames.Point3fArray)
    node_data = Vt.Vec3fArray.FromNumpy(points)
    if not volume:
        rest.Set(node_data)
        for key, value in (("restOffset", 0.001), ("contactOffset", 0.003)):
            skin.GetPrim().CreateAttribute("physxCollision:" + key, Sdf.ValueTypeNames.Float).Set(value)
    extent = [Gf.Vec3f(*map(float, point)) for point in (points.min(axis=0), points.max(axis=0))]
    for geometry in (*geometries, skin):
        geometry.CreatePointsAttr(node_data)
        geometry.CreateExtentAttr(extent)


def _box(stage, path, center, half, color):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(2.0)
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.AddScaleOp().Set(Gf.Vec3f(*half))
    box.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())


def _container(stage, inner_half, wall, height, color):
    UsdPhysics.RigidBodyAPI.Apply(stage.GetDefaultPrim())
    x, y = inner_half
    half_wall = wall / 2
    _box(stage, "/Sample/Base", (0, 0, half_wall), (x + wall, y + wall, half_wall), color)
    z, hz = wall + height / 2, height / 2
    for sign, label in ((1, "Pos"), (-1, "Neg")):
        _box(stage, "/Sample/WallX" + label, (sign * (x + half_wall), 0, z), (half_wall, y + wall, hz), color)
        _box(stage, "/Sample/WallY" + label, (0, sign * (y + half_wall), z), (x, half_wall, hz), color)


def sheet_grid(size, cells):
    axis_x, axis_y = (
        np.linspace(-extent / 2, extent / 2, n + 1) for extent, n in zip(size, cells, strict=True)
    )
    x, y = np.meshgrid(axis_x, axis_y)
    points = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3)
    rows = np.arange(len(points)).reshape(cells[1] + 1, cells[0] + 1)
    a, b, c, d = (values.ravel() for values in (rows[:-1, :-1], rows[:-1, 1:], rows[1:, 1:], rows[1:, :-1]))
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    return points, faces


def fleece_mesh():
    """Split each triangular prism using its sorted shared corners."""
    mid, faces = sheet_grid((0.24, 0.24), (24, 24))
    count = len(mid)
    a, b, c = np.sort(faces, axis=1).T
    tets = np.concatenate(
        (
            np.column_stack((a, b, c, c + count)),
            np.column_stack((a, b, c + count, b + count)),
            np.column_stack((a, b + count, c + count, a + count)),
        )
    )
    return np.concatenate((mid - (0, 0, 0.0015), mid + (0, 0, 0.0015))), tets


def foam_mesh():
    """RoboSimStudio 02_your_own_soft lattice, with six tets per cell."""
    size = np.array((0.10, 0.07, 0.04))
    cells = np.array((10, 7, 4))
    corners = np.array(
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
    )
    split = np.array(((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)))
    points = np.indices(cells + 1).reshape(3, -1).T * (size / cells) - (0.05, 0.035, 0)
    blocks = np.indices(cells).reshape(3, -1).T[:, None, :] + corners
    return points, np.ravel_multi_index(tuple(blocks.transpose(2, 0, 1)), cells + 1)[:, split].reshape(-1, 4)


def ring_mesh():
    """RoboSimStudio 01_tet_mesh ring with conforming alternating splits."""
    count, major, minor = 28, 0.045, 0.011
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    direction = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)
    points = np.array(
        [
            (major + r * minor) * radial + (0, 0, z * minor)
            for radial in direction
            for r, z in ((-1, -1), (-1, 1), (1, 1), (1, -1))
        ]
    )
    splits = np.array(
        (
            ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)),
            ((0, 1, 2, 5), (0, 2, 3, 7), (0, 5, 7, 4), (2, 7, 5, 6), (0, 2, 7, 5)),
        )
    )
    tets = np.concatenate(
        [
            np.where(splits[i % 2] < 4, splits[i % 2] + 4 * i, splits[i % 2] - 4 + 4 * ((i + 1) % count))
            for i in range(count)
        ]
    )
    return points, tets


def build_example_rods(builder, obj, visible, rod):
    """Build the example cable or brush as real Newton capsule rods."""
    starts = (builder.body_count, builder.joint_count, builder.shape_count)
    handle_settings = get(rod, "handle")
    scale = np.asarray(obj.scale or (1.0, 1.0, 1.0))
    if not np.all(scale == scale[0]):
        raise ValueError("Example rods require uniform scale")
    root = "/" + obj.name
    cfg = replace(
        builder.default_shape_cfg,
        is_visible=visible,
        has_shape_collision=obj.collision,
        has_particle_collision=obj.collision,
        mu=obj.friction[1] if obj.friction else 0.8,
    )
    if handle_settings:
        pose = transform(obj.pose)
        half = get(handle_settings, "half")
        handle = builder.add_body(xform=pose, label=root + "/Handle", is_kinematic=obj.fixed)
        builder.add_shape_box(
            handle,
            hx=half[0] * scale[0],
            hy=half[1] * scale[0],
            hz=half[2] * scale[0],
            cfg=cfg,
            color=get(handle_settings, "color"),
            label=root + "/HandleBox",
        )
    for row, (points, radius) in enumerate(_rod_geometry(rod)):
        segment_rod = newton.Rod(transform_points(obj.pose, points * scale), radius=radius * scale[0])
        if handle_settings:
            bodies, joints = add_rod(
                builder, segment_rod, "nylon_bristle", cfg=cfg, label=f"{root}/Bristle{row}"
            )
            anchor = wp.transform_multiply(wp.transform_inverse(pose), builder.body_q[bodies[0]])
            builder.add_joint_fixed(handle, bodies[0], parent_xform=anchor, label=f"{root}/Weld{row}")
        else:
            twist = get(rod, "twist")
            stretch, stretch_damping, bend, bend_damping, _, _ = get(ROD_PRESETS, "reference_cable_drive")
            bodies, joints = builder.add_rod(
                rod=segment_rod,
                cfg=cfg,
                label=root,
                stretch_stiffness=stretch,
                stretch_damping=stretch_damping,
                bend_stiffness=bend,
                bend_damping=bend_damping,
                twist_stiffness=twist,
                twist_damping=bend_damping,
            )
            if get(rod, "anchored") or obj.fixed:
                builder.body_flags[bodies[0]] = int(newton.BodyFlags.KINEMATIC)
            if get(rod, "memory"):
                for field, value in (("dahl_eps_max", 2.0), ("dahl_tau", 0.1)):
                    attribute = builder.custom_attributes["vbd:" + field]
                    for joint in joints:
                        attribute.values[joint] = value
        for segment, body in enumerate(bodies):
            builder.body_label[body] = f"{root}/Segment_{row}_{segment}"
    ends = (builder.body_count, builder.joint_count, builder.shape_count)
    bodies, joints, shapes = (tuple(range(start, end)) for start, end in zip(starts, ends, strict=True))
    return obj.name, bodies, joints, shapes


def _rod_geometry(rod):
    if bristles := get(rod, "bristles"):
        xs, ys, zs, radius = (get(bristles, key) for key in ("x", "y", "z", "radius"))
        z = np.linspace(*zs)
        return tuple(
            (np.column_stack((np.full(len(z), x), np.full(len(z), y), z)), radius)
            for x in np.linspace(*xs)
            for y in np.linspace(*ys)
        )
    length, radius, segments = (get(rod, key) for key in ("length", "radius", "segments"))
    lo = 0.0 if get(rod, "anchored") else -length / 2
    points = np.zeros((segments + 1, 3))
    points[:, 1] = np.linspace(lo, lo + length, segments + 1)
    return ((points, radius),)


def _example_assets():
    """Find procedural examples by their declarations so new packages join the default regeneration."""
    for entry in catalog_object_entries(json.loads(ASSET_CATALOG.read_bytes())):
        if (member := object_package_path(Path(entry["usd_path"]))) is not None:
            manifest = ASSETS / member / "object.yaml"
            if manifest.is_file() and decode_manifest(manifest.read_bytes()).get("geometry"):
                yield entry["asset_id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate the declared example USD geometry.")
    parser.add_argument("asset_ids", nargs="*")
    for reference in parser.parse_args().asset_ids or _example_assets():
        asset = OBJECTS.describe(reference)
        generate_example_asset(asset.package().geometry, asset.usd_path)
