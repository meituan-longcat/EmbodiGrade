"""Implicit MPM solver construction for fluids and granular media, MPM colliders and rate division.

Used by coupling.coupled_solver as the "fluid" entry; fluid_colliders is rebuilt after shape pose edits.
"""

import math

import newton
import numpy as np
import warp as wp

from sim.objects.materials.particles import MPM_SPACING, MPM_VOXEL, body_mesh, partition_body_meshes

MPM_CONTACT_MARGIN = MPM_SPACING / 2  # m: one particle half-width for sub-grid wall contact.
MPM_COLLIDER_BASIS = "S2"  # Quadratic wall sampling without a per-cell particle contact cap.
MPM_STRAIN_BASIS = "P0"  # Constant pressure in each occupied cell (also Newton Config default).
MPM_CRITICAL_FRACTION = 1.0  # Permit compression into a cell's unoccupied volume (full-rate/GIMP default).
MPM_PIC_CRITICAL_FRACTION = 0.0  # Newton SolverImplicitMPM.Config default used by scheduled PIC recipes.
MPM_ITERATIONS = 250  # Newton's implicit pressure and contact iteration budget.
MPM_GRID_CAPACITY = 32768  # active cells: bounded sparse allocation permits CUDA capture.
MPM_TRANSFER_SCHEME, MPM_INTEGRATION_SCHEME = "apic", "gimp"  # affine transport / particle-domain quadrature.
MPM_INTEGRATION_SCHEMES = ("pic", "gimp")


class ScheduledMPM(newton.solvers.SolverImplicitMPM):
    """Advance an in-place particle island at a fixed divisor of the rigid rate."""

    def __init__(self, model, config, stride, project_outside):
        super().__init__(model, config=config)
        self.stride = stride
        self.should_project = project_outside
        self.phase = 0
        self.held_wrench = None
        self.model_generation = 0

    def notify_model_changed(self, flags):
        self.model_generation += 1
        super().notify_model_changed(flags)

    def reset(self, state, world_mask=None, flags=None):
        self.phase = 0
        if self.held_wrench is not None:
            self.held_wrench.zero_()
        super().reset(state, world_mask=world_mask, flags=flags)

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        if state_in is not state_out:
            raise ValueError("Scheduled MPM requires an in-place solver entry")
        self.phase = (self.phase + 1) % self.stride
        if self.phase:
            return
        step_dt = dt * self.stride
        super().step(state_in, state_out, control, contacts, step_dt, observables=observables)
        if self.should_project:
            self.project_outside(state_out, state_out, step_dt, gap=0.03)

    def coupling_harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, *, dt, **kwargs):
        if self.held_wrench is None:
            self.held_wrench = wp.zeros_like(out_body_f)
        if self.phase:
            # The coupler clears its output. The MPM impulse buffers are only
            # valid during the step that produced them, including in a CUDA graph.
            wp.copy(out_body_f, self.held_wrench)
            return
        super().coupling_harvest_proxy_wrenches(
            body_local_to_proxy_global, out_body_f, dt=dt * self.stride, **kwargs
        )
        wp.copy(self.held_wrench, out_body_f)


def validate_mpm_config(
    *,
    scheduled: bool,
    integration_scheme: str | None = None,
    strain_basis: str | None = None,
    critical_fraction: float | None = None,
    context: str = "",
) -> tuple[str, float]:
    """Validate and resolve MPM integration and pressure settings under one shared contract.

    ``None`` selects the effective default for the chosen mode:
    ``("P0", 1.0)`` for full-rate or scheduled GIMP MPM, and ``("P0", 0.0)``
    for scheduled PIC MPM (``scheduled=True`` with ``integration_scheme != "gimp"``).
    Scheduled PIC accepts only ``None`` or its actual effective values
    (``strain_basis="P0"``, ``critical_fraction=0.0``) so accepted settings are
    never silently overridden by the solver.
    """
    prefix = f"{context}: " if context else ""
    if isinstance(critical_fraction, (bool, np.bool_)):
        raise ValueError(f"{prefix}mpm_critical_fraction must be between 0 and 1")
    if integration_scheme is not None and (
        not isinstance(integration_scheme, str) or integration_scheme not in MPM_INTEGRATION_SCHEMES
    ):
        raise ValueError(
            f"{prefix}mpm_integration_scheme must be one of {MPM_INTEGRATION_SCHEMES}, "
            f"got {integration_scheme!r}"
        )
    scheduled_pic = scheduled and integration_scheme != "gimp"
    default_strain_basis = MPM_STRAIN_BASIS
    default_critical_fraction = MPM_PIC_CRITICAL_FRACTION if scheduled_pic else MPM_CRITICAL_FRACTION
    resolved_strain_basis = default_strain_basis if strain_basis is None else strain_basis
    resolved_critical_fraction = default_critical_fraction if critical_fraction is None else critical_fraction
    if not isinstance(resolved_strain_basis, str) or not resolved_strain_basis.strip():
        raise ValueError(f"{prefix}mpm_strain_basis must name a Newton strain basis")
    if (
        isinstance(resolved_critical_fraction, (bool, np.bool_))
        or type(resolved_critical_fraction) not in (int, float)
        or not math.isfinite(resolved_critical_fraction)
        or not 0.0 <= resolved_critical_fraction <= 1.0
    ):
        raise ValueError(f"{prefix}mpm_critical_fraction must be between 0 and 1")
    if scheduled_pic and (
        resolved_strain_basis != default_strain_basis
        or resolved_critical_fraction != default_critical_fraction
    ):
        raise ValueError(
            f"{prefix}Scheduled PIC MPM only supports mpm_strain_basis={default_strain_basis!r}"
            f" and mpm_critical_fraction={default_critical_fraction}; configuring other values"
            " requires the full physics rate or mpm_integration_scheme='gimp'"
        )
    return resolved_strain_basis, float(resolved_critical_fraction)


def fluid_colliders(model):
    """Prepare dynamic body meshes and contact margin while keeping static world shapes separate."""
    kinds, flags = model.shape_type.numpy().copy(), model.shape_flags.numpy().copy()
    poses, scales = (getattr(model, "shape_" + key).numpy().copy() for key in ("transform", "scale"))
    sources = list(model.shape_source)
    for body in np.unique(model.shape_body.numpy()[flags & int(newton.ShapeFlags.COLLIDE_PARTICLES) != 0]):
        if body < 0:
            continue
        ids, mesh = body_mesh(model, body)
        sources[ids[0]] = mesh
        poses[ids[0]], scales[ids[0]], kinds[ids[0]] = (0, 0, 0, 0, 0, 0, 1), 1, int(newton.GeoType.MESH)
        flags[ids[1:]] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
    # The grid samples each wall at a finite spacing. Use the largest material point's
    # support radius for the contact shell, including the normal projection distance.
    max_radius = float(model.particle_radius.numpy().max()) if model.particle_count else 0.0
    contact_margin = max(MPM_CONTACT_MARGIN, max_radius)
    model.shape_margin = wp.full_like(model.shape_margin, contact_margin)
    model.shape_source = sources
    for name, values, dtype in (
        ("shape_type", kinds, int),
        ("shape_flags", flags, int),
        ("shape_transform", poses, wp.transform),
        ("shape_scale", scales, wp.vec3),
    ):
        setattr(model, name, wp.array(values, dtype=dtype, device=model.device))
    return flags


def setup_fluid_colliders(solver):
    """Register static volume unions and open surfaces as separate MPM colliders."""
    model = solver.model
    flags = model.shape_flags.numpy()
    bodies = model.shape_body.numpy()
    active = flags & int(newton.ShapeFlags.COLLIDE_PARTICLES) != 0
    static_ids = np.flatnonzero((bodies == -1) & active)
    if not len(static_ids):
        solver.setup_collider()
        return
    dyn_bodies = [int(b) for b in np.unique(bodies[active]) if b >= 0]
    separate_worlds = bool(getattr(getattr(solver, "_mpm_model", None), "_separate_worlds", False))
    shape_world = model.shape_world.numpy() if (separate_worlds and model.shape_world is not None) else None
    world_ids = sorted({int(w) for w in shape_world[static_ids]}) if shape_world is not None else [-1]
    margins = model.shape_margin.numpy()
    frictions = model.shape_material_mu.numpy()
    mpm_attrs = getattr(model, "mpm", None)
    adhesions = getattr(mpm_attrs, "collider_adhesion", None)
    adhesions_np = adhesions.numpy() if adhesions is not None else None
    proj = getattr(mpm_attrs, "collider_projection_threshold", None)
    proj_np = proj.numpy() if proj is not None else None

    meshes, body_ids, c_margins, c_frictions, c_adhesions, c_proj, c_worlds = [], [], [], [], [], [], []
    with wp.ScopedDevice(model.device):
        for world_id in world_ids:
            subset = (
                static_ids[shape_world[static_ids] == world_id] if shape_world is not None else static_ids
            )
            _, volume_entry, surface_entries = partition_body_meshes(model, -1, ids=subset)
            entries = ([volume_entry] if volume_entry is not None else []) + list(surface_entries)
            for sid, mesh in entries:
                faces = np.asarray(mesh.indices, dtype=np.int32).ravel()
                if not len(faces):
                    continue
                meshes.append(
                    wp.Mesh(
                        wp.array(mesh.vertices, dtype=wp.vec3, device=model.device),
                        wp.array(faces, dtype=wp.int32, device=model.device),
                    )
                )
                body_ids.append(None)
                c_margins.append(float(margins[sid]))
                c_frictions.append(float(frictions[sid]))
                c_adhesions.append(float(adhesions_np[sid]) if adhesions_np is not None else None)
                c_proj.append(float(proj_np[sid]) if (proj_np is not None and proj_np[sid] >= 0.0) else None)
                c_worlds.append(world_id)
    for b in dyn_bodies:
        meshes.append(None)
        body_ids.append(b)
        c_margins.append(None)
        c_frictions.append(None)
        c_adhesions.append(None)
        c_proj.append(None)
        c_worlds.append(None)
    if not meshes:
        solver.setup_collider()
        return
    solver.setup_collider(
        collider_meshes=meshes,
        collider_body_ids=body_ids,
        collider_margins=c_margins,
        collider_friction=c_frictions,
        collider_adhesion=c_adhesions,
        collider_projection_threshold=c_proj,
        collider_world_ids=c_worlds,
    )


def fluid_solver(
    model,
    shape_friction,
    mpm_stride=None,
    mpm_project_outside=True,
    mpm_iterations=50,
    *,
    strain_basis=None,
    critical_fraction=None,
    volume_recovery_time=None,
    integration_scheme=None,
    reserve_grid=True,
):
    strain_basis, critical_fraction = validate_mpm_config(
        scheduled=mpm_stride is not None,
        integration_scheme=integration_scheme,
        strain_basis=strain_basis,
        critical_fraction=critical_fraction,
    )
    if mpm_stride is not None:
        if integration_scheme == "gimp":
            voxel_size = max(MPM_VOXEL, 4.0 * float(model.particle_radius.numpy().max()))
            config = newton.solvers.SolverImplicitMPM.Config(
                voxel_size=voxel_size,
                max_iterations=mpm_iterations,
                tolerance=1e-6,
                transfer_scheme=MPM_TRANSFER_SCHEME,
                integration_scheme="gimp",
                collider_basis=MPM_COLLIDER_BASIS,
                strain_basis=strain_basis,
                critical_fraction=critical_fraction,
                volume_recovery_time=volume_recovery_time,
                volume_recovery_measurement="particle",
                collider_velocity_mode="forward",
                max_active_cell_count=MPM_GRID_CAPACITY if reserve_grid else -1,
                warmstart_mode="particles",
                max_lower_node_count=4096,
                max_upper_node_count=512,
            )
        else:
            # RoboSimStudio's tabletop recipes use Newton's fixed PIC defaults
            # (constant P0 stress basis, point quadrature, critical_fraction=0.0)
            # with capacitated sparse topology for graph replay.
            config = newton.solvers.SolverImplicitMPM.Config(
                voxel_size=0.004,
                max_iterations=mpm_iterations,
                tolerance=1e-4,
                collider_basis=MPM_COLLIDER_BASIS,
                strain_basis=strain_basis,
                critical_fraction=critical_fraction,
                volume_recovery_time=volume_recovery_time,
                volume_recovery_measurement="particle",
                collider_velocity_mode="forward",
                max_active_cell_count=MPM_GRID_CAPACITY if reserve_grid else -1,
                warmstart_mode="particles",
                max_lower_node_count=4096,
                max_upper_node_count=512,
            )
    else:
        # Resolve multiple samples per axis for the discontinuous pressure reconstruction.
        # MPM represents each particle by a cube with edge length twice its stored radius.
        voxel_size = max(MPM_VOXEL, 4.0 * float(model.particle_radius.numpy().max()))
        config = newton.solvers.SolverImplicitMPM.Config(
            voxel_size=voxel_size,
            max_iterations=MPM_ITERATIONS,
            transfer_scheme=MPM_TRANSFER_SCHEME,
            integration_scheme=integration_scheme or MPM_INTEGRATION_SCHEME,
            collider_basis=MPM_COLLIDER_BASIS,
            strain_basis=strain_basis,
            critical_fraction=critical_fraction,
            volume_recovery_time=volume_recovery_time,
            volume_recovery_measurement="particle",
            # Assemble occupied cells on their current sparse topology.
            max_active_cell_count=-1,
        )
    model.shape_material_mu = shape_friction
    flags = fluid_colliders(model)
    static_mask = (model.shape_body.numpy() < 0) & (flags & int(newton.ShapeFlags.COLLIDE_PARTICLES) != 0)
    has_static = bool(np.any(static_mask))
    if has_static:
        # Defer static world shapes to setup_fluid_colliders so SolverImplicitMPM.__init__
        # skips unsupported GeoType.CONVEX_MESH shapes and avoids merging volumes with sheets.
        init_flags = flags.copy()
        init_flags[static_mask] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        model.shape_flags = wp.array(init_flags, dtype=int, device=model.device)
    try:
        if mpm_stride is not None:
            solver = ScheduledMPM(model, config, mpm_stride, mpm_project_outside)
        else:
            solver = newton.solvers.SolverImplicitMPM(model, config=config)
    finally:
        if has_static:
            model.shape_flags = wp.array(flags, dtype=int, device=model.device)
    setup_fluid_colliders(solver)
    return solver
