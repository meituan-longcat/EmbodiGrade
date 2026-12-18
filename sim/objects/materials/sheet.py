# SPDX-License-Identifier: Apache-2.0
"""Elastoplastic hinges for thin sheets integrated by Newton VBD."""

import numpy as np
import warp as wp

from sim.utils import get


@wp.kernel
def retain_crease(
    rows: wp.array[int],
    yield_angles: wp.array[float],
    edges: wp.array2d[int],
    points: wp.array[wp.vec3],
    rest_angles: wp.array[float],
):
    index = wp.tid()
    row, yield_angle = rows[index], yield_angles[index]
    a, b = points[edges[row, 0]], points[edges[row, 1]]
    c, d = points[edges[row, 2]], points[edges[row, 3]]
    n0, n1, axis = wp.cross(c - a, d - a), wp.cross(d - b, c - b), d - c
    # Match VBD's degeneracy test. Each cross product measures twice the
    # triangle area in m², while the hinge axis has length in metres.
    eps = 1e-6
    if wp.length(n0) >= eps * eps and wp.length(n1) >= eps * eps and wp.length(axis) >= eps:
        # Use VBD's signed dihedral and wrap the difference across a flat fold.
        n0, n1 = wp.normalize(n0), wp.normalize(n1)
        angle = wp.atan2(wp.dot(wp.cross(n0, n1), wp.normalize(axis)), wp.dot(n0, n1))
        delta = angle - rest_angles[row]
        excess = wp.atan2(wp.sin(delta), wp.cos(delta))
        if wp.abs(excess) > yield_angle:
            rest_angles[row] += excess - wp.sign(excess) * yield_angle


def sheet_material_hooks(model, cloths, task):
    """Update yielding hinges once per accepted substep and restore them on reset."""
    specs = tuple(
        (span, yield_angle)
        for name, (span, _, _) in cloths
        if (yield_angle := get(get(task.object(name).params, "cloth_material", ()), "yield_angle"))
    )
    if not specs:
        return None

    edges = model.edge_indices.numpy()
    groups = tuple(
        np.flatnonzero(np.all((edges >= span.start) & (edges < span.stop), axis=1)) for span, _ in specs
    )
    rows = wp.array(np.concatenate(groups), dtype=int, device=model.device)
    yield_angles = wp.array(
        np.repeat([angle for _, angle in specs], [len(group) for group in groups]),
        dtype=float,
        device=model.device,
    )
    initial = wp.clone(model.edge_rest_angle)

    def reset():
        model.edge_rest_angle.assign(initial)

    def update(state):
        wp.launch(
            retain_crease,
            dim=len(rows),
            inputs=[rows, yield_angles, model.edge_indices, state.particle_q],
            outputs=[model.edge_rest_angle],
            device=model.device,
        )

    return reset, update


def dough_extents(points):
    """Quantile-based floor, height, horizontal radius and extent of the dough, in metres."""
    xy, z = points[:, :2], points[:, 2]
    floor, height = np.quantile(z, (0.002, 0.95))
    radius = np.quantile(np.linalg.norm(xy - xy.mean(axis=0), axis=1), 0.90)
    low, high = np.quantile(xy, (0.005, 0.995), axis=0)
    return floor, height, radius, float((high - low).max())
