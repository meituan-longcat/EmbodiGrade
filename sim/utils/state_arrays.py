"""Physics state arrays shared by snapshots, recording, and replay."""


def frame_arrays(physics):
    """Names and live arrays outside the cached joint/body state published by Physics."""
    model, control = physics.model, physics.control
    fields = (
        ("joint_target_q", control.joint_target_q),
        ("joint_target_qd", control.joint_target_qd),
        ("joint_f", control.joint_f),
        ("joint_enabled", model.joint_enabled),
        ("shape_flags", model.shape_flags),
    )
    optional = (
        (getattr(physics, "fabric", None), "reaction"),
        (model, "attachment_particle_body_enabled"),
        (model, "tet_flags"),
        (model, "tri_flags"),
        (getattr(model, "mujoco", None), "equality_constraint_enabled"),
        (getattr(model, "mujoco", None), "equality_constraint_relpose"),
        (getattr(model, "mujoco", None), "equality_constraint_anchor"),
    )
    return fields + tuple(
        (name, source) for owner, name in optional if (source := getattr(owner, name, None)) is not None
    )


def particle_frame_arrays(physics):
    """Names and live arrays for particle state, including MPM state when present."""
    model, state = physics.model, physics.state_0
    fields = (
        ("particle_q", state.particle_q),
        ("particle_qd", state.particle_qd),
        ("particle_flags", model.particle_flags),
        ("edge_rest_angle", model.edge_rest_angle),
    )
    fabric = getattr(physics, "fabric", None)
    if fabric is not None and fabric.reaction is not None:
        # NeDO uses the previous step's gravity response to initialize the next step.
        fields += (("nedo.adaptive_scale", fabric.fabric._particle_adaptive_scale),)
    mpm = getattr(state, "mpm", None)
    if mpm is not None:
        fields += tuple(
            (f"mpm.{name}", array) for name, array in vars(mpm).items() if hasattr(array, "numpy")
        )
    return fields
