# SPDX-License-Identifier: Apache-2.0
"""RoboSimStudio cable, bristle, foam and thick-fabric settings for Newton builders.

One set of SI presets for rods and volumetric soft objects, plus the helpers that add them to a
newton.ModelBuilder (rod objects, example cables and brushes, tetrahedral fabric slabs).
"""

from dataclasses import replace

import newton
import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

from sim.utils import get
from sim.utils.geometry import transform_points

ROD_PRESETS = (
    ("reference_cable_drive", (2e5, 1.0, 0.04, 0.06, None, None)),
    ("nylon_bristle", (1e4, 0.1, 0.01, 2e-4, 1150.0, 0.6)),
    ("soft_bristle", (1e4, 0.1, 1e-3, 2e-5, 1300.0, 0.4)),
)
FOAM_PRESETS = (
    ("soft_foam", (2e4, 0.25, 60.0, 5e-3)),
    ("firm_foam", (8e4, 0.3, 110.0, 8e-3)),
)
FABRIC_SLAB_PRESETS = (
    ("terry_towelling", (0.5, 0.005, 1e5, 0.00125)),
    ("shirt_fleece", (0.35, 0.003, 1e6, 0.00075)),
)


def build_usd_rod(builder, obj, visible):
    """Import an authored linear BasisCurves strand as physical capsule segments."""
    stage = Usd.Stage.Open(str(obj.usd_path))
    curve = UsdGeom.BasisCurves(stage.GetDefaultPrim())
    points = np.asarray(curve.GetPointsAttr().Get(), dtype=float)
    widths = curve.GetWidthsAttr().Get()
    scale = np.asarray(obj.scale or (1.0, 1.0, 1.0))
    if (
        curve.GetTypeAttr().Get() != UsdGeom.Tokens.linear
        or tuple(curve.GetCurveVertexCountsAttr().Get()) != (len(points),)
        or len(points) < 2
        or len(widths) != 1
        or widths[0] <= 0
        or not (scale == scale[0]).all()
    ):
        raise ValueError(f"{obj.name}: a rod requires one linear curve, a single width and uniform scale")

    prim = curve.GetPrim()
    color = tuple(curve.GetDisplayColorAttr().Get()[0])
    cfg = replace(
        builder.default_shape_cfg,
        density=prim.GetAttribute("newton:rod:density").Get(),
        ke=prim.GetAttribute("newton:rod:contactStiffness").Get(),
        kd=prim.GetAttribute("newton:rod:contactDamping").Get(),
        mu=obj.friction[1] if obj.friction else prim.GetAttribute("newton:rod:friction").Get(),
        gap=0.0,
        is_visible=visible,
        has_shape_collision=obj.collision,
        has_particle_collision=obj.collision,
    )
    rod = newton.Rod(transform_points(obj.pose, points * scale), radius=widths[0] * scale[0] / 2)
    shape_start = builder.shape_count
    bodies, joints = builder.add_rod(
        rod=rod,
        cfg=cfg,
        stretch_stiffness=prim.GetAttribute("newton:rod:stretchStiffness").Get(),
        stretch_damping=prim.GetAttribute("newton:rod:stretchDamping").Get(),
        bend_stiffness=prim.GetAttribute("newton:rod:bendStiffness").Get(),
        bend_damping=prim.GetAttribute("newton:rod:bendDamping").Get(),
        twist_stiffness=prim.GetAttribute("newton:rod:twistStiffness").Get(),
        twist_damping=prim.GetAttribute("newton:rod:twistDamping").Get(),
        label=f"/{obj.name}",
        color=color,
        body_frame_origin="com",
    )
    anchors = (
        bodies if obj.fixed else (bodies[0],) if prim.GetAttribute("newton:rod:anchorStart").Get() else ()
    )
    for body in anchors:
        builder.body_flags[body] = int(newton.BodyFlags.KINEMATIC)
    return obj.name, tuple(bodies), tuple(joints), tuple(range(shape_start, builder.shape_count))


def add_rod(builder, rod, material="reference_cable_drive", *, cfg=None, **geometry):
    """Build a Newton rod with cable or bristle joint gains for a VBD island."""
    settings = get(ROD_PRESETS, material)
    if settings is None:
        raise ValueError(f"Unknown rod material preset {material!r}")
    stretch, stretch_damping, bend, bend_damping, density, friction = settings
    cfg = builder.default_shape_cfg if cfg is None else cfg
    if density is not None:
        cfg = replace(cfg, density=density, mu=friction)
    return builder.add_rod(
        rod=rod,
        cfg=cfg,
        stretch_stiffness=stretch,
        stretch_damping=stretch_damping,
        shear_stiffness=stretch,
        shear_damping=stretch_damping,
        bend_stiffness=bend,
        bend_damping=bend_damping,
        twist_stiffness=bend,
        twist_damping=bend_damping,
        **geometry,
    )


def add_soft_volume(builder, mesh, material, *, pose=None, label=None, preset=()):
    """Apply a foam or fabric-slab material to a Newton TetMesh."""
    settings = get(preset, "foam", get(FOAM_PRESETS, material))
    slab = get(preset, "fabric_slab", get(FABRIC_SLAB_PRESETS, material))
    pose = wp.transform_identity() if pose is None else pose
    if settings is not None:
        young, poisson, density, damping = settings
        mu = young / (2.0 * (1.0 + poisson))
        lame_lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        builder.add_soft_mesh(
            pos=pose.p,
            rot=pose.q,
            scale=1.0,
            vel=wp.vec3(),
            mesh=mesh,
            density=density,
            k_mu=mu,
            k_lambda=lame_lambda,
            k_damp=damping * mu,
            particle_radius=0.002,
            label=label,
        )
    elif slab is not None:
        areal_density, thickness, mu, radius = slab
        edge_start = len(builder.edge_indices)
        builder.add_soft_mesh(
            pos=pose.p,
            rot=pose.q,
            scale=1.0,
            vel=wp.vec3(),
            mesh=mesh,
            density=areal_density / thickness,
            k_mu=mu,
            k_lambda=0.0,
            k_damp=0.01,
            tri_ke=1e4,
            tri_ka=1e4,
            tri_kd=0.015,
            edge_ke=1e-4,
            edge_kd=1e-4,
            particle_radius=radius,
            label=label,
        )
        builder.edge_rest_angle[edge_start:] = [0.0] * (len(builder.edge_indices) - edge_start)
    else:
        raise ValueError(f"Unknown tetrahedral material preset {material!r}")


def configure_fabric_slab_contact(model, material):
    """Apply shared VBD contact settings and return the rest-shape exclusion radius."""
    slab = get(FABRIC_SLAB_PRESETS, material)
    if slab is None:
        raise ValueError(f"Unknown fabric slab material preset {material!r}")
    model.soft_contact_mu = 0.25
    model.soft_contact_ke = 1e4
    model.soft_contact_kd = 10.0
    return 1.5 * slab[1]


def winding_degrees(first, second, pair_distances, neighborhood_m):
    """Angular sweep of the first strand around the nearby second strand, in degrees."""
    neighbors = pair_distances.min(axis=1) < neighborhood_m
    near_second = np.unique(pair_distances.argmin(axis=1)[neighbors])
    if len(near_second) < 3 or neighbors.sum() < 3:
        return 0.0
    section = second[max(near_second.min() - 2, 0) : near_second.max() + 3]
    center = section.mean(axis=0)
    axis = np.linalg.svd(section - center, full_matrices=False)[2][0]
    transverse = np.cross(axis, [0, 0, 1])
    length = np.linalg.norm(transverse)
    if length < 1e-6:
        return 0.0
    transverse /= length
    offsets = first[neighbors] - center
    angles = np.unwrap(np.arctan2(offsets @ np.cross(axis, transverse), offsets @ transverse))
    return float(abs(np.rad2deg(angles[-1] - angles[0])))
