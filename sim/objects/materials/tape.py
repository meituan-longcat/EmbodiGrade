# SPDX-License-Identifier: Apache-2.0
"""Newton tape backing and peelable adhesive materials adapted from RoboSimStudio.

Tapes and labels are VBD cloth sheets bonded to a rigid face: paper labels use breakable attachments,
pressure-sensitive tapes a cohesive traction-separation law. Paper labels run as a behaviors.py hook.
"""

import numpy as np
import warp as wp

from sim.objects.materials import TAPE_BACKING, cloth_preset
from sim.utils import get

# Peak normal traction [Pa] for pressure-sensitive adhesives.
CONTACT_ADHESIVES = (("label", 4e3), ("masking_tape", 1e4), ("duct_tape", 4e4))
PAPER_LABEL_TACK = 4e6  # Pa/m
PAPER_LABEL_BREAK_OPENING = 1e-3  # m


def _backing(material):
    if material == "tape":
        return cloth_preset("tape")
    if material == "paper_label" or get(CONTACT_ADHESIVES, material) is not None:
        return TAPE_BACKING
    raise ValueError(f"Unknown tape material preset {material!r}")


def add_tape_sheet(builder, vertices, triangles, material, *, pose=None, label=None):
    """Add a Newton cloth backing for packing tape or one of the adhesive presets."""
    settings = _backing(material)
    pose = wp.transform_identity() if pose is None else pose
    edge_start = len(builder.edge_indices)
    builder.add_cloth_mesh(
        pos=pose.p,
        rot=pose.q,
        scale=1.0,
        vel=wp.vec3(),
        vertices=np.asarray(vertices),
        indices=np.asarray(triangles).ravel(),
        density=get(settings, "areal_density"),
        tri_ke=get(settings, "tri_ke"),
        tri_ka=get(settings, "tri_ka"),
        tri_kd=get(settings, "tri_kd"),
        edge_ke=get(settings, "edge_ke"),
        edge_kd=get(settings, "edge_kd"),
        particle_radius=get(settings, "particle_radius"),
        label=label,
    )
    if material == "tape":
        builder.edge_rest_angle[edge_start:] = [0.0] * (len(builder.edge_indices) - edge_start)


def configure_tape_contact(model, material):
    """Apply the shared VBD contact settings before building the solver."""
    settings = _backing(material)
    model.soft_contact_mu = get(settings, "friction")
    model.soft_contact_ke = get(settings, "contact_ke")
    model.soft_contact_kd = get(settings, "contact_kd")


@wp.kernel
def _release_open_bonds(
    indices: wp.array[int],
    particle: wp.array[int],
    body: wp.array[int],
    anchors: wp.array[wp.vec3],
    normal: wp.vec3,
    points: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    enabled: wp.array[bool],
):
    row = indices[wp.tid()]
    pose = poses[body[row]]
    opening = wp.dot(
        points[particle[row]] - wp.transform_point(pose, anchors[row]), wp.transform_vector(pose, normal)
    )
    if opening > PAPER_LABEL_BREAK_OPENING:
        enabled[row] = False


def add_paper_label_bonds(builder, body, bindings):
    """Attach `(particle, body-local anchor, area in m²)` rows for a paper label."""
    return tuple(
        builder.add_attachment_particle_body(
            particle, body, body_point=anchor, stiffness=PAPER_LABEL_TACK * area
        )
        for particle, anchor, area in bindings
    )


def paper_label_hooks(model, indices, normal=(0.0, 0.0, 1.0)):
    """Return reset and post-step functions for opening-triggered VBD attachments."""
    rows = wp.array(indices, dtype=int, device=model.device)
    unit_normal = wp.normalize(wp.vec3(*normal))
    enabled = model.attachment_particle_body_enabled
    initial = wp.clone(enabled)

    def reset():
        enabled.assign(initial)

    def after_step(state):
        wp.launch(
            _release_open_bonds,
            dim=len(rows),
            inputs=[
                rows,
                model.attachment_particle_body_particle,
                model.attachment_particle_body_body,
                model.attachment_particle_body_body_point,
                unit_normal,
                state.particle_q,
                state.body_q,
            ],
            outputs=[enabled],
            device=model.device,
        )

    return reset, after_step


@wp.kernel
def _surface_adhesion(
    indices: wp.array[int],
    anchors: wp.array[wp.vec3],
    areas: wp.array[float],
    pressure: wp.array[float],
    body: int,
    normal: wp.vec3,
    peak_strength: float,
    radius: float,
    body_com: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    body_velocities: wp.array[wp.spatial_vector],
    bonded: wp.array[bool],
    particle_forces: wp.array[wp.vec3],
    body_forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    index = indices[i]
    pose = poses[body]
    anchor = wp.transform_point(pose, anchors[i])
    n = wp.transform_vector(pose, normal)
    offset = points[index] - anchor
    separation = wp.dot(offset, n)
    gap = separation - radius
    if gap >= 0.001:
        bonded[i] = False
        return
    if pressure[i] >= 5e3 and gap <= 0.0:
        bonded[i] = True
    if not bonded[i]:
        return

    # Piecewise linear in squared separation. Differentiating with respect to
    # separation gives the additional distance factor in the normal traction.
    traction = 0.0
    if gap > 0.0:
        squared_gap = separation * separation - radius * radius
        peak = (radius + 0.0005) * (radius + 0.0005) - radius * radius
        reach = (radius + 0.001) * (radius + 0.001) - radius * radius
        weight = squared_gap / peak if squared_gap < peak else (reach - squared_gap) / (reach - peak)
        traction = peak_strength * (separation / (radius + 0.0005)) * weight

    arm = anchor - wp.transform_point(pose, body_com[body])
    body_velocity = body_velocities[body]
    relative = (
        velocities[index] - wp.spatial_top(body_velocity) - wp.cross(wp.spatial_bottom(body_velocity), arm)
    )
    tangent = relative - wp.dot(relative, n) * n
    ratio = wp.length(tangent) / 0.1
    shear = wp.vec3()
    if 0.0 < ratio < 2.0:
        shear = wp.normalize(tangent) * (4.0 * peak_strength * ratio * (2.0 - ratio))
    force = areas[i] * (n * traction + shear)
    wp.atomic_sub(particle_forces, index, force)
    wp.atomic_add(body_forces, body, wp.spatial_vector(force, wp.cross(arm, force)))


def pressure_adhesive_hooks(model, body, bindings, material, normal=(0.0, 0.0, 1.0)):
    """Return reset and force callbacks for a pressure-sensitive tape on a known face.

    Bindings are `(particle, body-local surface point, area in m²)`. The force
    callback receives a Warp float32 array of contact pressures in Pa, one per binding.
    """
    strength = get(CONTACT_ADHESIVES, material)
    if strength is None:
        raise ValueError(f"Unknown pressure-sensitive tape material {material!r}")
    particles, anchors, areas = zip(*bindings, strict=True)
    device = model.device
    particles = wp.array(particles, dtype=int, device=device)
    anchors = wp.array(np.asarray(anchors), dtype=wp.vec3, device=device)
    areas = wp.array(areas, dtype=float, device=device)
    bonded = wp.zeros(len(particles), dtype=bool, device=device)
    unit_normal = wp.normalize(wp.vec3(*normal))

    def apply(state, pressure):
        wp.launch(
            _surface_adhesion,
            dim=len(particles),
            inputs=[
                particles,
                anchors,
                areas,
                pressure,
                body,
                unit_normal,
                strength,
                get(TAPE_BACKING, "particle_radius"),
                model.body_com,
                state.particle_q,
                state.particle_qd,
                state.body_q,
                state.body_qd,
            ],
            outputs=[bonded, state.particle_f, state.body_f],
            device=device,
        )

    return bonded.zero_, apply
