"""VBD and NeDO solver construction for deformable bodies.

Used by sim.physics.coupling as the "cloth" coupling entry or the one-way solver of OneWayFabric.
"""

from functools import partial

import newton
import numpy as np
import warp as wp

CLOTH_ITERATIONS = 40  # VBD sweeps per physics step to resolve self-contact in folded membranes.
NEDO_ITERATIONS = 10
# Cubic penalty coefficients for point contacts with lagged rigid feedback.
NEDO_BODY_RADIUS = 0.008  # m, NeDO Franka rigid contact band, separate from cloth self-contact.
NEDO_SELF_KE = 300.0  # N/m, cloth self-contact.
NEDO_BODY_KE = 200.0  # N/m, moving shapes return contact forces one substep later.
NEDO_STATIC_KE = 400.0  # N/m, world supports have no feedback delay.
NEDO_CONTACT_MU = 0.1  # Combined with rigid friction by geometric mean.
ONE_WAY_TET_ITERATIONS = 5  # VBD sweeps for the tetrahedral workbench meshes.
VBD_SELF_CONTACT_CAPACITY = (32, 64)
# Each Newton contact pair stores two int32 indices. Bound the extra storage per solver.
SELF_CONTACT_RESERVE_PAIRS = (64 * 1024 * 1024) // 8


def sync_cloth_shape_contact(model):
    """Align VBD view shape contact stiffness and damping with cloth soft-contact settings."""
    # Rigid shapes carry MuJoCo force-space defaults (1e6 / 2000); VBD averages
    # them arithmetically with soft_contact_ke/kd, swamping cloth compliance.
    if model.shape_count:
        model.shape_material_ke = wp.full(
            model.shape_count, float(model.soft_contact_ke), dtype=wp.float32, device=model.device
        )
        model.shape_material_kd = wp.full(
            model.shape_count, float(model.soft_contact_kd), dtype=wp.float32, device=model.device
        )


def deformable_solver(
    model,
    cloths,
    contact,
    shape_friction,
    contact_capacity,
    *,
    solver="vbd",
    external_rigid=False,
    iterations=None,
    block_initialization=False,
    self_contact_capacity=VBD_SELF_CONTACT_CAPACITY,
):
    """Build a Newton deformable solver with the authored rest shape and contact properties."""
    model.shape_material_mu = shape_friction
    sync_cloth_shape_contact(model)
    # Keep the source FEM rest reference separate from the parent's authored folds.
    rest = model.particle_q.numpy().copy()
    for _, (span, points, _) in cloths:
        rest[span] = points
    model.particle_q = wp.array(rest, dtype=wp.vec3, device=model.device)
    margin, gap, exclusion = contact
    vertex_capacity, edge_capacity = self_contact_capacity
    if solver == "nedo":
        from newton_neural.nedo import SolverNeDO  # noqa: PLC0415 Load the selected backend.

        if model.particle_contact_material_id is not None:
            raise ValueError("NeDO requires shared cloth contact properties")
        vertex_capacity, edge_capacity = _nedo_contact_capacity(model, self_contact_capacity)
        model.soft_contact_ke = NEDO_SELF_KE
        model.soft_contact_mu = NEDO_CONTACT_MU
        # Newton averages shape and particle stiffness. Encode the desired pair stiffness
        # on the fabric view alone, leaving the rigid solver's shape materials untouched.
        model.shape_material_ke = wp.array(
            2 * np.where(model.shape_body.numpy() < 0, NEDO_STATIC_KE, NEDO_BODY_KE) - NEDO_SELF_KE,
            dtype=float,
            device=model.device,
        )
        # Retain the material radius for self-contact and include adjacent folds.
        margin = float(model.particle_radius.numpy()[0])
        model.particle_radius = wp.full_like(model.particle_radius, NEDO_BODY_RADIUS)
        exclusion = 0.0
        solver_type = partial(
            SolverNeDO,
            # Estimate the gravity contribution per particle to reduce sliding on resting contacts.
            initialization="inertia-adaptive",
            friction_epsilon=0.006,  # m/s, narrow the low-speed sliding regime on resting supports.
            particle_topological_contact_filter_threshold=1,
        )
        default_iterations = NEDO_ITERATIONS
    else:
        solver_type = partial(
            newton.solvers.SolverVBD,
            particle_enable_block_initialization=block_initialization,
            rigid_body_contact_buffer_size=contact_capacity,
            rigid_body_particle_contact_buffer_size=len(rest) * 2,
        )
        default_iterations = (
            ONE_WAY_TET_ITERATIONS if external_rigid and model.tet_count else CLOTH_ITERATIONS
        )
    return solver_type(
        model,
        iterations=default_iterations if iterations is None else iterations,
        integrate_with_external_rigid_solver=external_rigid,
        particle_enable_self_contact=True,
        particle_self_contact_margin=margin,
        particle_self_contact_gap=gap,
        particle_rest_shape_contact_exclusion_radius=exclusion,
        particle_vertex_contact_buffer_size=vertex_capacity,
        particle_edge_contact_buffer_size=edge_capacity,
    )


def _nedo_contact_capacity(model, minimum):
    """Reserve vertex-triangle and edge-edge pairs before CUDA graph capture."""
    vertices, edges = minimum
    # Newton drops excess pairs during detection, before the host can observe overflow.
    extra_vertices = max(0, model.tri_count - vertices)
    extra_edges = max(0, model.edge_count - 1 - edges)
    required = model.particle_count * extra_vertices + model.edge_count * extra_edges
    if required <= SELF_CONTACT_RESERVE_PAIRS:
        return vertices + extra_vertices, edges + extra_edges
    # Split the reserve in proportion to unmet demand without quadratic storage on large meshes.
    return (
        vertices + extra_vertices * SELF_CONTACT_RESERVE_PAIRS // required,
        edges + extra_edges * SELF_CONTACT_RESERVE_PAIRS // required,
    )
