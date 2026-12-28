"""Build Newton models and advance their physical state.

Turns a Task into a finalized model, wires its solvers and steps it at the control rate. Physics is the
single physics owner of a scene; Env reads poses, joints and contacts through it.
"""

import math
from copy import copy
from dataclasses import replace
from functools import cached_property, partial

import mujoco
import newton
import numpy as np
import warp as wp
from mujoco_warp import DeterminismType, xfrc_accumulate
from newton._src.geometry.kernels import (
    EDGE_COLLISION_BUFFER_OVERFLOW_INDEX,
    VERTEX_COLLISION_BUFFER_OVERFLOW_INDEX,
)
from newton.sensors import SensorContact
from pxr import Usd

from sim.objects.materials.cloth import add_cloth, cloth_mounts, prepare_cloth_support, settle_cloth
from sim.objects.materials.particles import add_particles, configure_fluid_materials
from sim.objects.materials.sheet import sheet_material_hooks
from sim.objects.obj import apply_joint_properties
from sim.physics.contacts import RigidContacts
from sim.physics.coupling import (
    OneWayFabric,
    articulated_vbd_solver,
    configure_cloth_contact,
    coupled_solver,
    project_fluid,
)
from sim.physics.solvers import (
    RIGID_SOLVERS,
    CutSyncBehavior,
    configure_rigid_contact_law,
    fluid_colliders,
    rigid_solver,
    setup_fluid_colliders,
)
from sim.physics.solvers.deformable import (
    VBD_SELF_CONTACT_CAPACITY,
    deformable_solver,
    sync_cloth_shape_contact,
)
from sim.physics.solvers.rigid import ImplicitFrameDrives, _RigidMuJoCo, install_contact_filter
from sim.physics.usd import (
    CONVEX_CACHE,
    append_usd_builder,
    bake_mesh_reflections,
    cached_usd_builder,
    compose_room,
    import_asset,
    import_room,
    is_planar,
    joint_index,
    model_builder,
    reference_stage,
    remove_interior_planar_colliders,
)
from sim.robots.dynamics import PositionReferenceBuffer, WholeBodyController
from sim.utils import HAND_LINKS, get
from sim.utils.geometry import CONTACT_GAP, column_matrices, is_convex_solid, transform

HAND_CONDIM, HAND_TORSION = 4, 0.005  # rows / m: sliding and spin friction, Newton's pad moment arm.
MIN_FRICTION = 1e-5  # MuJoCo's friction format floor.
VEC5 = wp.types.vector(length=5, dtype=wp.float32)
CONTACT_CAPACITY = 8192  # contacts: base budget; dense compounds scale with shape count.
CONTACTS_PER_SHAPE = 2  # contacts per shape: headroom for dense CoACD compounds.
CONTACT_ROWS = 5  # rows per contact: friction constraints and articulation limits.
JOINT_CAPACITY = CONTACT_CAPACITY * CONTACT_ROWS  # rows: base constraint budget.
CLOTH_PULL_RADIUS = 0.055  # m: distribute a point pull over a small patch around the hit.
CLOTH_PULL_RESPONSE = 0.006  # s: spring time scale before discretization.
GRAIN_MESH_IMPACT_SPEED = 2.0  # m/s: free fall through about 20 cm onto a triangle surface.


@wp.kernel
def planar_velocity_target(
    body_q: wp.array[wp.transform],
    chassis: int,
    chassis_to_rig: wp.quat,
    dofs: wp.vec3i,
    command: wp.array[wp.vec3],
    target: wp.array[float],
):
    velocity = command[0]
    rotation = wp.transform_get_rotation(body_q[chassis]) * chassis_to_rig
    world = wp.quat_rotate(rotation, wp.vec3(velocity[0], velocity[1], 0.0))
    target[dofs[0]] = world[0]
    target[dofs[1]] = world[1]
    target[dofs[2]] = velocity[2]


@wp.kernel
def roll_display_wheels(
    body_q: wp.array[wp.transform],
    joint_qd: wp.array[float],
    chassis: int,
    chassis_to_rig: wp.quat,
    dofs: wp.vec3i,
    roll: wp.array[wp.vec3],
    dt: float,
    angles: wp.array[float],
):
    wheel = wp.tid()
    rotation = wp.transform_get_rotation(body_q[chassis]) * chassis_to_rig
    local = wp.quat_rotate_inv(rotation, wp.vec3(joint_qd[dofs[0]], joint_qd[dofs[1]], 0.0))
    angles[wheel] += dt * wp.dot(roll[wheel], wp.vec3(local[0], local[1], joint_qd[dofs[2]]))


@wp.kernel
def merge_joint_observations(
    source_q: wp.array[float],
    source_qd: wp.array[float],
    selected_q: wp.array[bool],
    selected_qd: wp.array[bool],
    observed_q: wp.array[float],
    observed_qd: wp.array[float],
):
    i = wp.tid()
    if i < len(source_q) and not selected_q[i]:
        observed_q[i] = source_q[i]
    if i < len(source_qd) and not selected_qd[i]:
        observed_qd[i] = source_qd[i]


@wp.kernel
def record_normal_force(
    total: wp.array2d[wp.vec3],
    friction: wp.array2d[wp.vec3],
    cursor: wp.array[int],
    history: wp.array3d[wp.vec3],
):
    owner, other = wp.tid()
    history[cursor[0], owner, other] = total[owner, other] - friction[owner, other]


@wp.kernel
def advance_contact_history(cursor: wp.array[int], length: int):
    cursor[0] = (cursor[0] + 1) % length


@wp.kernel
def average_friction(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    source_mu: wp.array[float],
    scale: wp.array[float],
):
    contact = wp.tid()
    if contact < count[0]:
        a, b = source_mu[shape0[contact]], source_mu[shape1[contact]]
        base = wp.max(a, b)
        value = 0.0
        if base > 0.0:
            value = 0.5 * (a + b) / base
        scale[contact] = value


@wp.kernel
def native_materials(
    count: wp.array[int],
    geom: wp.array[wp.vec2i],
    worldid: wp.array[int],
    solimp: wp.array[VEC5],
    geom_body: wp.array[int],
    inverse_weight: wp.array2d[wp.vec2],
    geom_shape: wp.array2d[int],
    source_mu: wp.array[float],
    particles: wp.array2d[bool],
    force_space: bool,
    ke: float,
    kd: float,
    friction: wp.array[VEC5],
    solref: wp.array[wp.vec2],
):
    contact = wp.tid()
    if contact < count[0]:
        pair, world = geom[contact], worldid[contact]
        shape0, shape1 = geom_shape[world, pair[0]], geom_shape[world, pair[1]]
        mu = wp.max(0.5 * (source_mu[shape0] + source_mu[shape1]), MIN_FRICTION)
        values = friction[contact]
        values[0] = mu
        values[1] = mu
        friction[contact] = values
        body0, body1 = geom_body[pair[0]], geom_body[pair[1]]
        if particles.shape[0] > 0 and (particles[world, body0] or particles[world, body1]):
            return
        invw = inverse_weight[world, body0][0] + inverse_weight[world, body1][0]
        factor = invw * (1.0 - solimp[contact][1])
        if force_space and factor > 0.0:
            # The material is authored as force gains. Direct solref preserves
            # them under discrete integration without time-constant conversion.
            solref[contact] = wp.vec2(-ke * factor, -kd * factor)


def native_cpu_materials(task, model, data, *, particles=None):
    # MuJoCo discrete consumes these coefficients after the control callback.
    contact = data.contact
    a, b = contact.geom.T
    geom_mu = model.geom_friction[:, 0]
    mu = np.maximum(MIN_FRICTION, 0.5 * (geom_mu[a] + geom_mu[b]))
    contact.friction[:, :2] = mu[:, None]
    if task.contact_solref is None:
        body_a, body_b = model.geom_bodyid[a], model.geom_bodyid[b]
        weight = model.body_invweight0[body_a, 0] + model.body_invweight0[body_b, 0]
        factor = weight * (1.0 - contact.solimp[:, 1])
        active = factor > 0
        if particles is not None:
            active &= ~(particles[body_a] | particles[body_b])
        contact.solref[active, 0] = -task.contact_stiffness * factor[active]
        contact.solref[active, 1] = -task.contact_damping * factor[active]


@wp.kernel
def copy_robot_contact_forces(bodies: wp.array[int], robot: wp.array2d[wp.vec3], scene: wp.array2d[wp.vec3]):
    a, b = wp.tid()
    scene[bodies[a], bodies[b]] = robot[a, b]


@wp.kernel
def damp_bodies(
    damping: wp.array[wp.vec2],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    pose: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    gravity: wp.array[wp.vec3],
    dt: float,
    force: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    rates = damping[body]
    rotation = wp.transform_get_rotation(pose[body])
    linear = wp.spatial_top(velocity[body]) + gravity[0] * dt
    angular = wp.quat_rotate_inv(rotation, wp.spatial_bottom(velocity[body]))
    torque = wp.quat_rotate(rotation, inertia[body] * angular)
    # PhysX damps COM velocity after gravity; its rates are in 1/s, not joint gains.
    force[body] += wp.spatial_vector(-mass[body] * rates[0] * linear, -rates[1] * torque)


@wp.kernel
def passive_body_damping(
    rates: wp.array2d[wp.vec2],
    mass: wp.array2d[float],
    moments: wp.array2d[wp.vec3],
    axes: wp.array2d[wp.mat33],
    com: wp.array2d[wp.vec3],
    root: wp.array[int],
    subtree_com: wp.array2d[wp.vec3],
    velocity: wp.array2d[wp.spatial_vector],
    gravity: wp.array[wp.vec3],
    dt: wp.array[float],
    wrench: wp.array2d[wp.spatial_vector],
):
    world, body = wp.tid()
    v = velocity[world, body]
    omega = wp.spatial_top(v)
    offset = com[world, body] - subtree_com[world, root[body]]
    linear = wp.spatial_bottom(v) + wp.cross(omega, offset)
    linear += gravity[world % gravity.shape[0]] * dt[world % dt.shape[0]]
    rotation = axes[world, body]
    torque = rotation * wp.cw_mul(moments[world % moments.shape[0], body], wp.transpose(rotation) * omega)
    rate = rates[world, body]
    wrench[world, body] = wp.spatial_vector(
        -rate[0] * mass[world % mass.shape[0], body] * linear, -rate[1] * torque
    )


def install_passive_damping(solver, damping):
    data = solver.mjw_data
    mapping = solver.mjc_body_to_newton.numpy()
    # MuJoCo's world body has no Newton index.
    rates = np.vstack((damping, (0.0, 0.0)))[mapping]
    rates = wp.array(rates, dtype=wp.vec2, device=solver.device)
    # Project only the viscous wrench through the COM Jacobian. External forces
    # keep their own buffer so an impact or user force can still wake the island.
    passive = copy(data)
    passive.xfrc_applied = wp.empty_like(data.xfrc_applied)

    def apply(model, data):
        wp.launch(
            passive_body_damping,
            dim=(data.nworld, model.nbody),
            inputs=[
                rates,
                model.body_mass,
                model.body_inertia,
                data.ximat,
                data.xipos,
                model.body_rootid,
                data.subtree_com,
                data.cvel,
                model.opt.gravity,
                model.opt.timestep,
            ],
            outputs=[passive.xfrc_applied],
            device=solver.device,
        )
        xfrc_accumulate(model, passive, data.qfrc_passive)

    solver.mjw_model.callback.passive = apply


@wp.kernel
def apply_cloth_pull(
    patch: wp.array[wp.vec4],
    target: wp.array[wp.vec3],
    stiffness: float,
    damping: float,
    mass: wp.array[float],
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    forces: wp.array[wp.vec3],
):
    node = wp.tid()
    attachment = patch[node]
    if attachment[3] > 0.0:
        offset = wp.vec3(attachment[0], attachment[1], attachment[2])
        error = target[0] + offset - positions[node]
        forces[node] += mass[node] * attachment[3] * (stiffness * error - damping * velocities[node])


def broad_phase(model):
    return "sap" if CONTACTS_PER_SHAPE * model.shape_count > CONTACT_CAPACITY else "explicit"


def center_free_joint(builder, placed):
    """Put a dynamic free body's integration origin at its COM."""
    _, bodies, joints, _ = placed
    if len(bodies) != 1 or len(joints) != 1:
        return
    body, joint = bodies[0], joints[0]
    if builder.body_flags[body] & newton.BodyFlags.KINEMATIC:
        # MuJoCo drives kinematic bodies through a world-parented root joint.
        return
    if builder.joint_type[joint] != newton.JointType.FREE or not np.any(builder.body_com[body]):
        return
    offset = wp.transform(builder.body_com[body], wp.quat_identity())
    world = wp.transform_multiply(builder.body_q[body], offset)
    # A massless free parent provides coordinates. The fixed child retains all mass,
    # inertia, collider handles and USD frames used by sensing, rendering and scoring.
    name = builder.body_label[body]
    parent = builder.add_link(xform=world, label=f"{name}/__inertial_frame", lock_inertia=True)
    builder.joint_child[joint] = parent
    start = builder.joint_q_start[joint]
    builder.joint_q[start : start + 7] = tuple(world)
    articulation = builder.joint_articulation[joint]
    fixed = builder.add_joint_fixed(
        parent, body, parent_xform=wp.transform_inverse(offset), label=f"{name}/__authored_frame"
    )
    if articulation < 0 or builder.articulation_end[articulation] != fixed:
        raise ValueError(f"Free joint for {name} must end its articulation")
    builder.joint_articulation[fixed] = articulation
    builder.articulation_end[articulation] = fixed + 1


def build_room(builder, task, visuals):
    room = Usd.Stage.CreateInMemory()
    compose_room(room, task.scene_usd, task.scene_prim, task.scene_shared, task.room_variants)
    import_room(builder, room, visuals)


def build_background(builder, background, gravity):
    builder.gravity = gravity
    import_asset(
        builder, "background", reference_stage("background", *background), visuals=True, floating=False
    )


def _configure_contact_materials(builder, task, objects, fingers):
    """Apply hand contact dimensions and the shared rigid material settings."""
    hand = {b for b, label in enumerate(builder.body_label) if label.rsplit("/", 1)[-1] in HAND_LINKS}
    # A single convex jaw against a round surface can collapse to one point. Preserve the
    # pad's spin resistance there. Compound jaws already resolve a distributed contact patch.
    for binding, b in fingers:
        if len(binding.fingers) != 2:
            continue
        colliders = [
            s
            for s in builder.body_shapes[b]
            if builder.shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        ]
        if len(colliders) == 1 and builder.shape_type[colliders[0]] == newton.GeoType.CONVEX_MESH:
            hand.add(b)
    force_shapes = [s for s, b in enumerate(builder.shape_body) if b in hand]
    dimensions = builder.custom_attributes["mujoco:condim"]
    dimensions.values = {
        **(dimensions.values or {}),
        **dict.fromkeys(force_shapes, HAND_CONDIM),
    }
    if task.rigid_groups and task.solver == "mujoco":
        members = {name for _, group in task.rigid_groups for name in group}
        for name, _, _, shapes in objects:
            if name in members:
                for shape in shapes:
                    if builder.shape_type[shape] == newton.GeoType.CAPSULE:
                        dimensions.values.setdefault(shape, 6)
    builder.shape_gap[:] = [CONTACT_GAP] * builder.shape_count
    builder.shape_material_ke[:] = [task.contact_stiffness] * builder.shape_count
    builder.shape_material_kd[:] = [task.contact_damping] * builder.shape_count
    for shape in force_shapes:
        builder.shape_material_mu_torsional[shape] = HAND_TORSION


def build_model(task, device=None, visuals=False):
    """Build the finalized Newton model and authored scene state without constructing a solver."""
    newton.config.cache_dir_meshes = CONVEX_CACHE
    if task.scene_usd:
        builder = cached_usd_builder(
            "room",
            task.scene_usd,
            (task.scene_prim, task.scene_shared, visuals, task.room_variants),
            lambda room: build_room(room, task, visuals),
            files=(__file__,),
        )
    else:
        builder = model_builder()
    objects, behaviors = _bind_room_behaviors(builder, task)
    static_frames = []
    assets = tuple((obj, obj.behavior_type(obj) if obj.behavior_type else None) for obj in task.all_objects)
    behaviors.extend(behavior for _, behavior in assets if behavior is not None)
    retained = {
        name
        for behavior in behaviors
        if behavior.retain_dependency_bodies
        for name in behavior.body_dependencies()
    }
    for obj, behavior in assets:
        placed = obj.build(
            builder,
            behavior,
            visuals,
            static_frames,
            native_contacts=task.solver == "mujoco" and task.use_mujoco_contacts,
            retain_bodies=obj.name in retained,
        )
        if placed is not None:
            if (
                task.center_free_joints
                and (behavior is None or behavior.center_free_joint)
                and obj.kind == "rigid"
                and not (obj.fixed or obj.frozen)
            ):
                center_free_joint(builder, placed)
            objects.append(placed)
    for behavior in behaviors:
        behavior.bind_world(builder, objects, task)
    ground = task.ground
    if ground is not None and ground.collision:
        sx, sy, sz = ground.size
        cfg = newton.ModelBuilder.ShapeConfig(mu=ground.friction[1])
        cfg.is_visible = ground.visible
        builder.add_shape_box(
            -1, xform=transform(ground.pose), hx=sx / 2, hy=sy / 2, hz=sz / 2, cfg=cfg, label="ground"
        )
    bindings = task.robot.build(
        builder, visuals, cloth_contacts=any(o.kind == "deformable" for o in task.all_objects)
    )
    fingers = tuple(
        (binding, b)
        for binding in bindings.values()
        for b in binding.bodies
        if builder.body_label[b].rsplit("/", 1)[-1] in binding.fingers
    )
    builder.shape_collision_filter_pairs.extend(
        (s, t)
        for _, b in fingers
        for s in builder.body_shapes[b]
        for name, _, _, shapes in objects
        if not task.object(name).finger_collision
        for t in shapes
    )
    cloths, cloth_materials = add_cloth(builder, task, visuals=visuals)
    for behavior in behaviors:
        behavior.bind_fabric(builder, objects, cloths)
    if not cloths and newton.JointType.ROD in builder.joint_type:
        builder.color()
    cloth_count = builder.particle_count
    particle_groups = add_particles(builder, task, objects)
    if cloths:
        prepare_cloth_support(builder, task, objects)
    if visuals and task.background is not None:
        # Viewer geometry only: the background never collides in simulation.
        gravity = builder.gravity
        background = cached_usd_builder(
            "background",
            task.background[0],
            (task.background[1:], tuple(gravity)),
            lambda room: build_background(room, task.background, gravity),
            files=(__file__,),
        )
        start = builder.shape_count
        append_usd_builder(builder, background)
        for shape in range(start, builder.shape_count):
            builder.shape_flags[shape] &= ~int(
                newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
            )
    if len(builder.joint_target_q) != builder.joint_coord_count:
        raise RuntimeError("joint_target_q is expected to be indexed by joint coordinate")
    if task.solver not in RIGID_SOLVERS:
        raise ValueError(f"unknown physics solver: {task.solver}")
    _configure_contact_materials(builder, task, objects, fingers)
    if task.solver == "mujoco":
        if not builder.particle_count and not cloths and newton.JointType.ROD not in builder.joint_type:
            _use_solid_contacts(builder, objects)
        bake_mesh_reflections(
            builder, (i for i, kind in enumerate(builder.shape_type) if kind == newton.GeoType.CONVEX_MESH)
        )
        if task.use_mujoco_contacts:
            remove_interior_planar_colliders(builder)
    if any(
        kind == newton.GeoType.MESH and flags & newton.ShapeFlags.COLLIDE_SHAPES
        for kind, flags in zip(builder.shape_type, builder.shape_flags, strict=True)
    ):
        # Warp's tiled triangle queries budget four faces per leaf. LBVH can pack
        # larger leaves at its depth limit; a median split keeps the leaf bound.
        builder.default_bvh_cfg.mesh_constructor = "median"
    # Newton's stock absolute floor can overwrite valid tensors of millimetre-scale parts.
    builder.inertia_absolute_tolerance = 1.0e-12  # kg m²; keep Newton's relative and signed checks.
    model = builder.finalize(device=device)
    return (
        model,
        bindings,
        objects,
        behaviors,
        cloths,
        particle_groups,
        cloth_materials,
        cloth_count,
        static_frames,
    )


def _bind_room_behaviors(builder, task):
    objects, behaviors = [], []
    for obj in task.room_behaviors:
        furniture = obj.name.removeprefix("room/")
        root = f"{task.scene_prim}/furniture/{furniture}"
        bodies = tuple(
            i for i, label in enumerate(builder.body_label) if label == root or label.startswith(root + "/")
        )
        if not bodies:
            raise ValueError(f"{obj.name}: a room behavior requires imported rigid bodies at {root}")
        joints = tuple(index for index, child in enumerate(builder.joint_child) if child in bodies)
        shapes = tuple(index for body in bodies for index in builder.body_shapes[body])
        behavior = obj.behavior_type(obj)
        for joint in behavior.controlled_joints:
            if not any(builder.joint_label[index].rsplit("/", 1)[-1] == joint for index in joints):
                raise ValueError(f"{obj.name}: missing behavior joint {joint!r} in the selected USD variants")
        apply_joint_properties(builder, joints, get(obj.physics, "joint_properties", ()))
        behavior.build(builder, joints)
        objects.append((obj.name, bodies, joints, shapes))
        behaviors.append(behavior)
    return objects, behaviors


def supports_mujoco_contacts(model):
    """Select Newton contacts for triangle surfaces or planar convex colliders."""
    kinds = model.shape_type.numpy()
    colliders = model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0
    if np.any(colliders & (kinds == newton.GeoType.MESH)):
        return False
    scales = model.shape_scale.numpy()
    for index in np.flatnonzero(colliders & (kinds == newton.GeoType.CONVEX_MESH)):
        if is_planar(model.shape_source[index].vertices * scales[index]):
            return False
    return True


def _use_solid_contacts(builder, objects):
    """Use one support surface across triangle seams without remeshing a moving solid."""
    for _, bodies, _, shapes in objects:
        for shape in shapes:
            if (
                builder.shape_type[shape] != newton.GeoType.MESH
                or builder.shape_body[shape] not in bodies
                or not builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES
                or not builder.shape_is_solid[shape]
            ):
                continue
            mesh = builder.shape_source[shape]
            if is_convex_solid(mesh.vertices, mesh.indices):
                builder.shape_type[shape] = newton.GeoType.CONVEX_MESH


def _configure_prismatic_stops(task, model):
    """Match default linear travel stops to the contact stiffness and damping."""
    if task.contact_solref is not None or task.contact_damping <= 0 or task.contact_stiffness <= 0:
        return

    # Prismatic stops compress in metres just like a pad contacting a surface.
    # The generic joint spring yields by millimetres under normal actuator loads.
    # Preserve authored limit gains and angular stops (torque rather than force).
    linear = model.joint_type.numpy() == newton.JointType.PRISMATIC
    if linear.any():
        dofs = model.joint_qd_start.numpy()[: model.joint_count][linear]
        stiffness = model.joint_limit_ke.numpy()
        damping = model.joint_limit_kd.numpy()
        default = newton.ModelBuilder.JointDofConfig()
        stops = dofs[(stiffness[dofs] == default.limit_ke) & (damping[dofs] == default.limit_kd)]
        if len(stops):
            stiffness[stops] = task.contact_stiffness
            damping[stops] = task.contact_damping
            model.joint_limit_ke.assign(stiffness)
            model.joint_limit_kd.assign(damping)


def _grain_substeps(task, model, bodies):
    """Resolve one grain radius of travel without changing the control period."""
    if not bodies or task.solver != "mujoco":
        return 1
    kinds = model.shape_type.numpy()
    active = model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0
    round_shapes = (kinds == newton.GeoType.SPHERE) | (kinds == newton.GeoType.CAPSULE)
    grains = active & round_shapes & np.isin(model.shape_body.numpy(), bodies)
    if not grains.any():
        return 1
    radius = model.shape_scale.numpy()[grains, 0].min()
    # Resolve release from rest within a control interval. A triangle has
    # no solid interior, so also resolve the impact speed of a falling pour.
    speed = np.linalg.norm(model.gravity.numpy(), axis=-1).max() / task.control_hz
    if np.any(active & (kinds == newton.GeoType.MESH)):
        speed = max(speed, GRAIN_MESH_IMPACT_SPEED)
    samples = int(np.ceil(speed / (task.physics_hz * radius)))
    return 1 << (max(1, samples) - 1).bit_length()


class Physics:
    def __init__(self, task, device=None, nconmax=CONTACT_CAPACITY, njmax=JOINT_CAPACITY, visuals=False):
        self.task = task
        self.model_task = task  # Layout used to author model.body_q, even after Studio edits.
        (
            self.model,
            self.bindings,
            self.objects,
            self.behaviors,
            self.cloths,
            self.particle_groups,
            cloth_materials,
            cloth_count,
            self.static_frames,
        ) = build_model(task, device=device, visuals=visuals)
        self.rigid_labels = (*self.model.body_label, *(frame.label for frame in self.static_frames))
        self.shape_frames = self.model.shape_body.numpy().copy()
        for index, frame in enumerate(self.static_frames, self.model.body_count):
            self.shape_frames[list(frame.shapes)] = index
        # Initialize immutable object/frame lookup tables and cache state before solver/contact setup.
        self._bodies_by_name = {name: bodies for name, bodies, _, _ in self.objects}
        static_links = {}
        for index, frame in enumerate(self.static_frames, self.model.body_count):
            static_links.setdefault(frame.owner, []).append(index)
        self._static_links_by_owner = {owner: tuple(indices) for owner, indices in static_links.items()}
        self._fingers_by_arm = {}
        self._link_body_cache = {}
        self._rigid_observables = None
        self._host_state_buffers = None
        self._forces = None
        self._cloth_forces = None
        self._substep_body_q = None
        self._substep_body_qd = None
        self._substep_joint_q = None
        self._substep_joint_qd = None
        self._shape_contact_rows = None
        self._substep_pair_forces = None
        self._fixed_contact_cache = None
        self._substep_contact_count_host = None
        self._substep_contact_buffers = None
        self._cpu_contacts_pending = False
        self._cpu_substep_live = False
        self._cpu_base_joint_q = None
        self._cpu_base_joint_qd = None
        self._cpu_qd_map = None
        self._cpu_geom_to_body = None
        self._mpm_graphs = None
        self._mpm_graph_generation = -1
        # Keep authored mechanism order for scenes containing any host-side hook.
        self._object_forces = tuple(b.apply_forces for b in self.behaviors if hasattr(b, "apply_forces"))
        self._after_solve = tuple(b.after_solve for b in self.behaviors if hasattr(b, "after_solve"))
        self._before_control = tuple(b.before_control for b in self.behaviors if hasattr(b, "before_control"))
        self._after_control = tuple(b.after_control for b in self.behaviors if hasattr(b, "after_control"))
        device_hooks = all(behavior.capture_substep for behavior in self.behaviors)
        self._device_behaviors = self.behaviors if device_hooks else ()
        self._host_behaviors = () if device_hooks else self.behaviors
        self.cut_solvers = tuple(
            b.solver for b in self.behaviors if isinstance(b, CutSyncBehavior) and b.solver is not None
        )
        self._has_host_step_hook = any(
            (hasattr(b, "apply_forces") or hasattr(b, "after_solve")) and not b.capture_substep
            for b in self.behaviors
        )
        has_model_updater = any(b.updates_model for b in self.behaviors)
        self._model_allows_capture = not (self._has_host_step_hook or has_model_updater)
        self.shape_friction, self.cloth_contact = configure_cloth_contact(
            self.model, self.cloths, cloth_materials
        )
        damping = self._object_body_damping()
        nconmax = max(nconmax, CONTACTS_PER_SHAPE * self.model.shape_count)
        njmax = max(njmax, CONTACT_ROWS * nconmax)
        members = {name for _, group in task.rigid_groups for name in group}
        self.grain_bodies = tuple(body for name, ids, _, _ in self.objects if name in members for body in ids)
        substeps = _grain_substeps(task, self.model, self.grain_bodies)
        self.vbd_rods = bool((self.model.joint_type.numpy() == int(newton.JointType.ROD)).any())
        self.material_vbd = self.vbd_rods or bool(self.model.attachment_particle_body_count)
        if (
            task.solver == "mujoco"
            and not self.material_vbd
            and not self.model.particle_count
            and not self.cloths
        ):
            _configure_prismatic_stops(task, self.model)
        self.physics_dt = 1.0 / (task.physics_hz * substeps)
        self.decimation = round(task.physics_hz / task.control_hz) * substeps
        self.control_dt = self.physics_dt * self.decimation
        self.mpm_stride = None
        if self.particle_groups and task.mpm_hz is not None:
            if self.cloths or self.material_vbd:
                raise ValueError("Scheduled MPM requires the rigid and MPM solver islands")
            self.mpm_stride = int(task.physics_hz / task.mpm_hz) * substeps
        self.robot_bodies = sorted({b for binding in self.bindings.values() for b in binding.bodies})
        self.proxy_vbd = self.material_vbd and bool(self.robot_bodies)
        arms = task.robot.arms
        timed_arms = arms and all(arm.acceleration > 0 and arm.jerk > 0 for arm in arms)
        self.whole_body = (
            WholeBodyController(self.model, task.robot, self.bindings, self.physics_dt, self.control_dt)
            if task.robot.controller or timed_arms
            else None
        )
        self._arm_reference = (
            PositionReferenceBuffer(self.whole_body, self.decimation, self.model.device)
            if self.whole_body is not None and self.whole_body.arm_reference and self.model.device.is_cuda
            else None
        )
        self._fixed_reference = (
            PositionReferenceBuffer(self.whole_body, self.decimation, self.model.device)
            if self.whole_body is not None
            and not self.whole_body.arm_reference
            and not task.robot.planar_base
            and self.model.device.is_cuda
            and self.decimation > 1
            else None
        )
        self._build_solver(nconmax, njmax, cloth_count)
        if (
            has_model_updater
            and not self._has_host_step_hook
            and not self.cloths
            and not self.material_vbd
            and self.fabric is None
            and isinstance(self.rigid_solver, newton.solvers.SolverMuJoCo)
            and not self.rigid_solver.use_mujoco_cpu
            and (not self.coupled or self.mpm_stride is not None)
        ):
            self._model_allows_capture = True
        if self.particle_groups and self.solver.solver("fluid").max_active_cell_count < 0:
            self._model_allows_capture = False  # The sparse topology is allocated anew at each MPM step.
        self.material_hooks = None
        self._cloth_contact_overflow = None
        if self.cloths:
            fabric_solver = self.rigid_solver if self.rigid_solver is not None else self.solver
            if self.fabric is not None:
                fabric_solver = self.fabric.fabric
            elif self.coupled and not self.material_vbd:
                fabric_solver = self.solver.solver("cloth")
            if (
                isinstance(fabric_solver, newton.solvers.SolverVBD)
                and fabric_solver.particle_enable_self_contact
            ):
                cache = self.fabric.contact_cache if self.fabric is not None else None
                detector = cache.native if cache is not None else fabric_solver.trimesh_collision_detector
                self._cloth_contact_overflow = detector.resize_flags
            self.material_hooks = sheet_material_hooks(fabric_solver.model, self.cloths, task)
        self._rigid_contacts(damping)
        self.body_com = self.model.body_com.numpy()
        self._buffers = self.model.state(), self.model.state()
        self.state_0, self.state_1 = self._buffers
        self.control = self.model.control()
        # The model defines zero-length coordinate arrays even when state and control
        # do not allocate those domains. Keep the shared Physics interface shape-stable.
        if not self.model.body_count:
            for state in self._buffers:
                state.body_q, state.body_qd = self.model.body_q, self.model.body_qd
        if not self.model.joint_count:
            for state in self._buffers:
                state.joint_q, state.joint_qd = self.model.joint_q, self.model.joint_qd
            self.control.joint_target_q = self.model.joint_target_q
            self.control.joint_target_qd = self.model.joint_target_qd
        # The coupler transfers coordinates only; share MPM's persistent material history.
        if self.particle_groups:
            self.state_0.mpm = self.state_1.mpm = self.solver.entry_state("fluid", "input").mpm
        published, advanced = self._buffers
        if self.particle_groups:
            # Newton State.assign traverses namespaces even when both refer to the same MPM history.
            published, advanced = copy(published), copy(advanced)
            published.mpm = advanced.mpm = None
        self._publish_state = partial(published.assign, advanced)
        self.update_collision_pairs = None
        self._switchable_attachments = tuple(b for b in self.behaviors if b.filters_attachment_contacts)
        self._frame_drives = tuple(drive for b in self.behaviors for drive in getattr(b, "frame_drives", ()))
        self._install_rigid_hooks()
        self._liquid_reset_flags = {}
        self._vbd_joint_observations = self._prepare_vbd_joint_observations()
        self.recording_readback = None
        self._target = self.control.joint_target_q.numpy().copy()
        self._velocity_target = self.control.joint_target_qd.numpy().copy()
        base = task.robot.planar_base
        self.base_binding = self.bindings[base.name] if base else None
        self.base_body = self.base_binding.bodies[0] if self.base_binding else None
        self.chassis_body = self.bindings["chassis"].bodies[0] if task.robot.assembly_usd else None
        if self.chassis_body is not None:
            chassis = transform(self.model.body_q.numpy()[self.chassis_body])
            self.chassis_to_rig = wp.transform_multiply(
                wp.transform_inverse(chassis), transform(task.robot.base)
            )
        if self.base_binding:
            body = self.base_body if self.chassis_body is None else self.chassis_body
            rotation = wp.quat_identity() if self.chassis_body is None else self.chassis_to_rig.q
            self._planar_frame = (body, rotation, wp.vec3i(*self.base_binding.dofs))
        # The direct velocity drive can update its targets from the current device pose inside capture.
        self._planar_command = (
            wp.zeros(1, dtype=wp.vec3, device=self.model.device)
            if self.chassis_body is not None
            and self.base_binding
            and (self.whole_body is None or self._arm_reference is not None)
            else None
        )
        self.q_start = self.model.joint_q_start.numpy()
        self.qd_start = self.model.joint_qd_start.numpy()
        self.joint_child = self.model.joint_child.numpy()
        robot_joints = np.flatnonzero(np.isin(self.model.joint_child.numpy(), self.robot_bodies))
        self.wheel_joints = tuple(
            tuple(joint_index(self.model, robot_joints, n) for n in names) for names in task.robot.wheels
        )
        self.wheel_coords = tuple(tuple(int(self.q_start[j]) for j in joints) for joints in self.wheel_joints)
        self.drive_dofs = (
            self.model.joint_qd_start.numpy()[list(self.wheel_joints[1])] if task.robot.drive_wheels else ()
        )
        display_wheels = self.wheel_coords[0] or (self.wheel_coords[1] if self.base_binding else ())
        fixed_axles = bool(display_wheels and not self.wheel_coords[0])
        self.wheel_angles = (
            wp.zeros(len(display_wheels), dtype=float, device=self.model.device)
            if fixed_axles
            else np.zeros(len(display_wheels))
        )
        self.display_state = self.model.state() if display_wheels else None
        # Optional callable(state) adding body forces each substep, e.g. interactive picking springs.
        self._external_forces = None
        self._host_external_forces = False
        self._cloth_index = {name: i for i, (name, _) in enumerate(self.cloths)}
        self._particle_cloth = np.full(self.model.particle_count, -1, dtype=np.int32)
        for index, (_, (span, _, _)) in enumerate(self.cloths):
            self._particle_cloth[span] = index
        self._shape_body = self.model.shape_body.numpy()
        self.playback_cloth_forces = None
        self._cloth_grab = None
        self.graph = None
        self._graph_steps = 0
        self.reset()
        self.wheel_geometry = self.measure_wheels()
        self._wheel_roll = None
        if fixed_axles:
            roll = []
            for (x, y), heading, _, radius in self.wheel_geometry:
                c, s = np.cos(heading), np.sin(heading)
                roll.append((c / radius, s / radius, (x * s - y * c) / radius))
            self._wheel_roll = wp.array(roll, dtype=wp.vec3, device=self.model.device)

    def _install_rigid_hooks(self):
        self._retention_constraints = ()
        if self._switchable_attachments:
            mapping = self.rigid_solver.mjc_eq_to_newton_eq.numpy()[0]
            native_rows = {int(row): i for i, row in enumerate(mapping) if row >= 0}
            self._retention_constraints = tuple(
                (
                    joint.cargo,
                    joint.base,
                    tuple(native_rows[row] for row in getattr(joint, "rows", (joint.row,))),
                )
                for joint in self._switchable_attachments
            )
            if self.update_collision_pairs is None:
                install_contact_filter(self, self._switchable_attachments)
            else:
                for joint in self._switchable_attachments:
                    joint.native_row = native_rows[joint.row]
        if self._frame_drives:
            drive = ImplicitFrameDrives(self, self._frame_drives)
            if self.rigid_solver.use_mujoco_cpu:
                self.rigid_solver.native_control = drive
            else:
                self.rigid_solver.mjw_model.callback.control = drive
            self._model_allows_capture = False

    def _select_active_solver(self, solver, *, graph=None, observables=None):
        self.graph = graph
        self._graph_steps = 1 if self._host_behaviors else self.decimation
        self.solver = self.rigid_solver = solver
        self.observables = self.rigid_observables = observables or solver.observables(
            self._rigid_observables.kinds, contacts=self.contacts
        )
        if solver.mjw_model.opt.run_collision_detection and not solver.use_mujoco_cpu:
            solver.mjw_model.callback.contactfilter = partial(self._contact_materials, solver)
        self._install_rigid_hooks()

    def _build_solver(self, nconmax, njmax, cloth_count):
        rigid = partial(self._rigid_solver, nconmax=nconmax, njmax=njmax)
        bodies = self.model.body_count
        use_nedo = self.task.deformable_solver == "nedo"
        self_contact_capacity = self.task.deformable_self_contact_capacity or VBD_SELF_CONTACT_CAPACITY
        if use_nedo and (not bodies or not cloth_count or self.material_vbd or self.task.cutting is not None):
            raise ValueError("nedo requires elastic membrane cloth and a separate MuJoCo rigid solve")
        self.one_way_fabric = bool(
            bodies and cloth_count and (use_nedo or self.task.deformable_one_way) and not self.material_vbd
        )
        self.fabric = None
        self._cloth_before_q = None
        coupled_cloths = () if self.one_way_fabric else self.cloths
        self.coupled = bool((bodies and coupled_cloths) or self.particle_groups)
        if not bodies and not self.model.particle_count:
            # World-attached geometry has no degrees of freedom for MuJoCo to solve.
            self.solver = newton.solvers.SolverSemiImplicit(self.model)
            self.rigid_solver = None
            return
        if self.material_vbd:
            if self.particle_groups:
                raise ValueError("VBD material workbenches do not support MPM particles")
            self.coupled = self.proxy_vbd
            if self.proxy_vbd:
                self.solver = articulated_vbd_solver(
                    self.model, self.robot_bodies, rigid, self._material_solver
                )
                self.rigid_solver = self.solver.solver("rigid")
            else:
                self.solver = self.rigid_solver = self._material_solver(self.model)
            return
        if coupled_cloths and not self.coupled:
            # An isolated sheet still collides with world-attached shapes.
            self._cloth_before_q = wp.empty_like(self.model.particle_q)
            self.solver = deformable_solver(
                copy(self.model),
                self.cloths,
                self.cloth_contact,
                self.shape_friction,
                CONTACT_CAPACITY,
                iterations=self.task.deformable_iterations,
                block_initialization=self.task.deformable_block_initialization,
                self_contact_capacity=self_contact_capacity,
            )
            self.rigid_solver = None
            return
        if self.one_way_fabric:
            self.fabric = OneWayFabric(
                self.model,
                self.cloths,
                self.cloth_contact,
                self.shape_friction,
                CONTACT_CAPACITY,
                solver=self.task.deformable_solver,
                mounts=cloth_mounts(self.model, self.task, self.objects, self.cloths),
                cache_contacts=self.task.deformable_contact_cache,
                iterations=self.task.deformable_iterations,
                block_initialization=self.task.deformable_block_initialization,
                self_contact_capacity=self_contact_capacity,
                soft_contact_max=self.task.soft_contact_max,
            )
            if self.task.deformable_self_contact_passes == 1:
                fabric = self.fabric.fabric
                fabric.set_collision_frequency(
                    collision_frequency_type={
                        fabric.CollisionSlot.SOFT_SELF_CONTACT: fabric.CollisionFrequencyType.PRE_INIT
                    }
                )
        if self.coupled:
            if self.particle_groups:
                configure_fluid_materials(self.model, self.task, self.particle_groups)
            self.solver = coupled_solver(
                self.model,
                rigid,
                coupled_cloths,
                cloth_count,
                has_fluid=bool(self.particle_groups),
                reserve_mpm_grid=not self._has_host_step_hook,
                cloth_contact=self.cloth_contact,
                deformable_iterations=self.task.deformable_iterations,
                deformable_block_initialization=self.task.deformable_block_initialization,
                deformable_self_contact_capacity=self_contact_capacity,
                soft_contact_max=self.task.soft_contact_max,
                physics_dt=self.physics_dt,
                shape_friction=self.shape_friction,
                contact_capacity=CONTACT_CAPACITY,
                mpm_stride=self.mpm_stride,
                mpm_project_outside=self.task.mpm_project_outside,
                mpm_iterations=self.task.mpm_iterations,
                mpm_strain_basis=self.task.mpm_strain_basis,
                mpm_critical_fraction=self.task.mpm_critical_fraction,
                mpm_volume_recovery_time=self.task.mpm_volume_recovery_time,
                mpm_integration_scheme=self.task.mpm_integration_scheme,
            )
            self.rigid_solver = self.solver.solver("rigid") if bodies else None
        else:
            rigid_model = self.model
            if self.one_way_fabric:
                # The fabric solver owns these particles instead of MuJoCo flexes.
                rigid_model = copy(self.model)
                rigid_model.particle_count = 0
            self.solver = self.rigid_solver = rigid(rigid_model)

    def _material_solver(self, model):
        model.shape_material_mu = self.shape_friction
        if self.cloths and not self.vbd_rods:
            sync_cloth_shape_contact(model)
        # All material particles and attachments belong to this view, in authored order.
        if model.attachment_particle_body_count != self.model.attachment_particle_body_count:
            raise ValueError("Particle-body attachments must have both endpoints in the VBD solver")
        model.attachment_particle_body_enabled = self.model.attachment_particle_body_enabled
        margin, gap, exclusion = self.cloth_contact or (0.0, 0.0, 0.0)
        vertex_capacity, edge_capacity = (
            self.task.deformable_self_contact_capacity or VBD_SELF_CONTACT_CAPACITY
        )
        return newton.solvers.SolverVBD(
            model,
            iterations=self.task.deformable_iterations or 5,
            particle_enable_block_initialization=self.task.deformable_block_initialization,
            rigid_body_contact_buffer_size=256,
            rigid_contact_history=True,
            rigid_compliant_alm=True,
            particle_enable_self_contact=bool(self.cloths),
            particle_self_contact_margin=margin,
            particle_self_contact_gap=gap,
            particle_rest_shape_contact_exclusion_radius=exclusion,
            particle_vertex_contact_buffer_size=vertex_capacity,
            particle_edge_contact_buffer_size=edge_capacity,
        )

    def _rigid_solver(self, model, nconmax, njmax):
        model.shape_material_mu = self.shape_friction
        # Use one Newton manifold for ADMM contact routing and rigid support.
        # It also preserves the support patch on a surface with prescribed velocity.
        native = (
            self.task.solver == "mujoco"
            and not self.material_vbd
            and self.task.use_mujoco_contacts
            and (not self.cloths or self.one_way_fabric)
            and supports_mujoco_contacts(model)
            and not any(b.prescribed_motion for b in self.behaviors)
        )
        if model is not self.model:
            self.model.shape_material_mu = self.shape_friction
            if self.task.solver != "steel":
                configure_rigid_contact_law(
                    self.model, native_contacts=native, contact_solref=self.task.contact_solref
                )
        # Rigid particle groups use Newton's time-constant law. A single force
        # stiffness per grain scales the acceleration gain by inverse mass and
        # can destabilize a dense pile even without manipulation.
        particle_bodies = self.grain_bodies if self.task.contact_solref is None else ()
        solver = rigid_solver(
            model,
            self.task.solver,
            self.task.iterations,
            nconmax=nconmax,
            njmax=njmax,
            native_contacts=native,
            prefer_native_cpu=self.task.prefer_native_mujoco_cpu,
            mujoco_solver=self.task.mujoco_solver,
            contact_solref=self.task.contact_solref,
            contact_mass=self.physics_dt
            * (self.task.contact_damping + self.physics_dt * self.task.contact_stiffness),
            particle_bodies=particle_bodies,
            ccd_tolerance=self.task.ccd_tolerance,
            enable_sleeping=self.task.enable_sleeping,
            coupled=self.coupled or self.fabric is not None,
            # Newton's native discrete integrator cannot publish joint reactions.
            requires_warp=any("body_parent_f" in b.solver_observable_kinds for b in self.behaviors),
            host_substeps=bool(self._host_behaviors or self._object_forces or self._after_solve),
        )
        if native:
            particles = None
            if particle_bodies:
                particles = np.isin(solver.mjc_body_to_newton.numpy(), particle_bodies)
            if solver.use_mujoco_cpu:
                self._model_allows_capture = False
                solver.native_materials = partial(
                    native_cpu_materials, self.task, particles=None if particles is None else particles[0]
                )
            else:
                if particles is not None:
                    solver.particle_mask = wp.array(particles, dtype=wp.bool, device=model.device)
                solver.mjw_model.callback.contactfilter = partial(self._contact_materials, solver)
        return solver

    def _object_body_damping(self):
        model = self.model
        damping = np.zeros((model.body_count, 2))
        if not model.body_count:
            # Particle-only models have no attributes at the BODY frequency.
            return damping
        linear = model.steel.rigid_body_linear_damping
        angular = model.steel.rigid_body_angular_damping
        source = np.column_stack((linear.numpy(), angular.numpy()))
        for name, bodies, _, _ in self.objects:
            obj = self.task.object(name)
            if obj.fixed and obj.kind != "articulation":
                continue
            for body in bodies:
                damping[body] = (
                    get(obj.physics, "linear_damping", source[body, 0]),
                    get(obj.physics, "angular_damping", source[body, 1]),
                )
            source[list(bodies)] = damping[list(bodies)]
        linear.assign(source[:, 0])
        angular.assign(source[:, 1])
        return damping

    def _rigid_contacts(self, damping):
        """Map common materials to each rigid backend's contact and damping formats."""
        self.damping = self._cpu_damping = self.history_sensor = None
        if self.rigid_solver is None:
            self.resize_room_pipeline = False
            self._room_pair_host = None
            self.pipeline = newton.CollisionPipeline(self.model, broad_phase=broad_phase(self.model))
            self.contacts = self.pipeline.contacts()
            self.contact_sensor = self.rigid_observables = self.observables = None
            return
        model = self.rigid_solver.model
        native = (
            not self.material_vbd
            and self.task.solver == "mujoco"
            and self.rigid_solver.mjw_model.opt.run_collision_detection
        )
        # Native MuJoCo detects its own rigid contacts and exports them into ``contacts``; Newton's pipeline
        # is needed only for particle contacts there (its all-pairs buffers alone exceed a GPU at 21k shapes).
        # The compact rigid view owns zero cloth particles. Detect their support in the parent model.
        collision_model = self.model if self.cloths and not self.one_way_fabric else model
        self.resize_room_pipeline = bool(self.task.scene_usd and not native and not self.coupled)
        self._room_pair_host = None
        self.pipeline = None
        if self.resize_room_pipeline:
            self.pipeline = self._room_pipeline(max(CONTACT_CAPACITY, CONTACTS_PER_SHAPE * model.shape_count))
            if model.device.is_cuda:
                self._room_pair_host = wp.empty(1, dtype=int, device="cpu", pinned=True)
        elif not native or (self.model.particle_count and not self.one_way_fabric):
            self.pipeline = newton.CollisionPipeline(
                collision_model,
                broad_phase=broad_phase(collision_model),
                soft_contact_max=self.task.soft_contact_max,
                reduce_contacts=True,
                contact_matching="sticky" if self.material_vbd else "disabled",
            )
        if damping.any() and self.task.solver != "steel":
            if native and self.rigid_solver.enable_sleeping:
                install_passive_damping(self.rigid_solver, damping)
            else:
                self.damping = wp.array(damping, dtype=wp.vec2, device=model.device)
                if isinstance(self.rigid_solver, _RigidMuJoCo) and self.rigid_solver.use_mujoco_cpu:
                    self._cpu_damping = self.rigid_solver.make_cpu_damping(damping, self.physics_dt)
        if self.material_vbd or self.task.solver != "mujoco":
            self.contacts = self.pipeline.contacts()
        elif native:
            pipeline_rigid, pipeline_soft = (
                (self.pipeline.rigid_contact_max, self.pipeline.soft_contact_max) if self.pipeline else (0, 0)
            )
            self.contacts = newton.Contacts(
                max(pipeline_rigid, self.rigid_solver.get_max_contact_count()),
                pipeline_soft,
                device=model.device,
                per_contact_shape_properties=False,
            )
        else:
            self.contacts = newton.Contacts(
                self.pipeline.rigid_contact_max,
                self.pipeline.soft_contact_max,
                device=model.device,
                per_contact_shape_properties=True,
            )
        bodies = range(self.model.body_count)
        self.contact_sensor = SensorContact(
            model, sensing_bodies=list(bodies), counterpart_bodies=list(bodies)
        )
        if self.task.contact_history_links:
            labels = self.model.body_label
            owners = []
            for owner, link in self.task.contact_history_links:
                candidates = self.bindings[owner].bodies if owner in self.bindings else self.bodies(owner)
                matches = [i for i in candidates if labels[i].endswith("/" + link)]
                if len(matches) != 1:
                    raise ValueError(f"Contact history requires one physical link for {owner}/{link}")
                owners.append(matches[0])
            flags = model.shape_flags.numpy()
            shapes = np.flatnonzero(
                (flags & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0) & (self.shape_frames >= 0)
            )
            self.history_sensor = SensorContact(
                model, sensing_bodies=owners, counterpart_shapes=shapes.tolist()
            )
            shape = self.history_sensor.force_matrix.shape
            self.contact_history = wp.zeros((self.decimation, *shape), dtype=wp.vec3, device=model.device)
            self.history_cursor = wp.zeros(1, dtype=int, device=model.device)
        kinds = self.contact_sensor.solver_observable_kinds.union(
            *(behavior.solver_observable_kinds for behavior in self.behaviors)
        )
        self.rigid_observables = self.rigid_solver.observables(contacts=self.contacts, kinds=kinds)
        self.observables = self.solver.observables(()) if self.coupled else self.rigid_observables
        if self.coupled:
            self.observables.entry_observables["rigid"] = self.rigid_observables
        if self.proxy_vbd:
            robot = self.solver.solver("robot")
            local_bodies = list(range(robot.model.body_count))
            self.robot_contact_sensor = SensorContact(
                robot.model, sensing_bodies=local_bodies, counterpart_bodies=local_bodies
            )
            self.robot_contact_ids = wp.array(self.robot_bodies, dtype=int, device=model.device)
            self.observables.entry_observables["robot"] = robot.observables(
                kinds=self.robot_contact_sensor.solver_observable_kinds, contacts=self.contacts
            )

    def _room_pipeline(self, pairs):
        # SAP emits spatial overlaps. Allocating every possible pair for a room
        # with 20k hulls would reserve 200M candidate slots before the first step.
        model = self.rigid_solver.model if self.one_way_fabric else self.model
        return newton.CollisionPipeline(
            model,
            broad_phase="sap",
            shape_pairs_max=pairs,
            rigid_contact_max=max(CONTACT_CAPACITY, CONTACTS_PER_SHAPE * model.shape_count),
            reduce_contacts=True,
        )

    def _invalidate_substep_cache(self):
        self._forces = None
        self._substep_body_q = None
        self._substep_body_qd = None
        self._substep_joint_q = None
        self._substep_joint_qd = None
        self._shape_contact_rows = None
        self._substep_pair_forces = None
        self._fixed_contact_cache = None

    def _contact_materials(self, solver, model, data):
        # The public callback runs after native narrow phase and before constraint construction.
        wp.launch(
            native_materials,
            dim=data.naconmax,
            inputs=[
                data.nacon,
                data.contact.geom,
                data.contact.worldid,
                data.contact.solimp,
                model.geom_bodyid,
                model.body_invweight0,
                solver.mjc_geom_to_newton_shape,
                solver.model.shape_material_mu,
                solver.particle_mask,
                self.task.contact_solref is None,
                self.task.contact_stiffness,
                self.task.contact_damping,
            ],
            outputs=[data.contact.friction, data.contact.solref],
            device=self.model.device,
        )

    @property
    def rigid_observables(self):
        if self._cpu_substep_live:
            self.rigid_solver.export_cpu_contacts(self._rigid_observables)
        elif self._cpu_contacts_pending:
            self._flush_cpu_contacts()
        return self._rigid_observables

    @rigid_observables.setter
    def rigid_observables(self, value):
        self._rigid_observables = value

    @property
    def joint_position_targets(self):
        """Host joint position commands. Assign modified values to control.joint_target_q."""
        return self._target

    @property
    def joint_velocity_targets(self):
        """Host joint velocity commands. Assign modified values to control.joint_target_qd."""
        return self._velocity_target

    def scene_reset_roots(self, task, *, reuse_rigid_poses=False):
        """Return the world-root poses needed by a reusable model, or None for a rebuild."""
        original = self.model_task
        key = original.scene_key()
        if task.scene_key() == key:
            return ()
        if (
            not reuse_rigid_poses
            or self.behaviors
            or self.model.particle_count
            or self.vbd_rods
            or len(task.objects) != len(original.objects)
            or replace(task, objects=original.objects).scene_key() != key
        ):
            return None

        changes = []
        for base, target in zip(original.objects, task.objects, strict=True):
            if base == target:
                continue
            root = self._resettable_rigid_roots.get(base.name)
            if root is None or base != replace(target, pose=base.pose):
                return None
            changes.append((*root, base.pose, target.pose))
        body_poses = self.model.body_q.numpy()
        return tuple(
            (
                joint,
                tuple(
                    transform(target) * (wp.transform_inverse(transform(base)) * transform(body_poses[body]))
                ),
            )
            for body, joint, base, target in changes
        )

    def reset(self, *, root_poses=()) -> None:
        self.state_0, self.state_1 = self._buffers
        if self._cloth_contact_overflow is not None:
            self._cloth_contact_overflow.zero_()
        self._cpu_contacts_pending = False
        self._invalidate_substep_cache()
        if isinstance(self.rigid_solver, _RigidMuJoCo):
            self.rigid_solver.invalidate_cpu_cache()
        self.playback_forces = None
        self.playback_cloth_forces = None
        self._cloth_forces = None
        self.release_cloth()
        # A plain rigid MuJoCo reset restores the same device buffers in place.
        # Hooks and coupling can replace captured inputs.
        if (
            self.behaviors
            or self.coupled
            or self.fabric is not None
            or self.external_forces is not None
            or not isinstance(self.rigid_solver, newton.solvers.SolverMuJoCo)
        ):
            self.graph = None
            self._mpm_graphs = None
        self._capture_after_frame = 1
        if self.material_hooks is not None:
            self.material_hooks[0]()
        if self.model.particle_count:
            self.state_0.particle_q.assign(self.model.particle_q)
            self.state_0.particle_qd.zero_()
        self.state_0.body_q.assign(self.model.body_q)
        self.state_0.body_qd.assign(self.model.body_qd)
        self.state_0.joint_q.assign(self.model.joint_q)
        self.state_0.joint_qd.assign(self.model.joint_qd)
        attached = tuple(
            (name, pose)
            for name, pose in self.task.attached_link_poses
            if name in self.free_components or name in self.rod_components
        )
        placements = self.task.component_poses + attached
        rod_poses = self._restore_component_poses(placements, root_poses) if placements or root_poses else ()
        newton.eval_mimic(self.model, self.state_0)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        if rod_poses:
            body_q = self.state_0.body_q.numpy()
            body_qd = self.state_0.body_qd.numpy()
            for body, pose in rod_poses:
                body_q[body] = pose
                body_qd[body] = 0
            self.state_0.body_q.assign(body_q)
            self.state_0.body_qd.assign(body_qd)
        # All solvers receive the projected rigid and rod poses when clearing their history.
        initialized = (
            newton.StateFlags.JOINT_Q
            | newton.StateFlags.JOINT_QD
            | newton.StateFlags.BODY_Q
            | newton.StateFlags.BODY_QD
            | newton.StateFlags.PARTICLE_Q
        )
        flags = newton.StateFlags.ALL & ~initialized
        self.solver.reset(self.state_0, flags=flags)
        if self.fabric is not None:
            self.fabric.reset(self.state_0, flags=flags)
        self.apply_qpos(self.initial_qpos)
        if self.history_sensor is not None:
            self.contact_history.zero_()
            self.history_cursor.zero_()
        self.sim_time, self.frame = 0.0, 0
        self._sensed = None
        self._cloth_forces = None
        self._invalidate_substep_cache()
        if len(self.drive_dofs):
            self.set_wheel_speeds(np.zeros(len(self.drive_dofs)))
        if isinstance(self.wheel_angles, wp.array):
            self.wheel_angles.zero_()
        else:
            self.wheel_angles.fill(0.0)
        self._wheel_frame = 0
        for name, flags in self._liquid_reset_flags.items():
            span, _ = get(self.particle_groups, name)
            self._set_liquid_flags(span, flags)
        self._liquid_reset_flags.clear()
        for behavior in self.behaviors:
            behavior.reset(self)

    @cached_property
    def free_components(self):
        """Map independently movable parts of multi-root assets to free Newton joints."""
        model = self.model
        parents = model.joint_parent.numpy()
        children = model.joint_child.numpy()
        enabled = model.joint_enabled.numpy()
        kinds = model.joint_type.numpy()
        world_roots = set(map(int, children[enabled & (parents == -1)]))
        free = {
            int(children[index]): int(index)
            for index in np.flatnonzero(enabled & (kinds == newton.JointType.FREE))
        }
        components = {}
        for name, bodies, _, _ in self.objects:
            if name.startswith("room/"):
                continue
            roots = tuple((body, free[body]) for body in bodies if body in free)
            if len(roots) < 2:
                if len(world_roots.intersection(bodies)) < 2:
                    continue
                roots = tuple((body, index) for body, index in roots if parents[index] == -1)
            for body, index in roots:
                if parents[index] in bodies:
                    raise ValueError(f"{name}: independent free components cannot share a joint chain")
                node = f"{name}/{model.body_label[body].rsplit('/', 1)[-1]}"
                if node in components:
                    raise ValueError(f"Duplicate free rigid component: {node}")
                components[node] = (body, index)
        return components

    @cached_property
    def rod_components(self):
        """Identify the bodies whose maximal coordinates are owned by native VBD rods."""
        model = self.model
        joints = model.joint_type.numpy() == newton.JointType.ROD
        bodies = set(model.joint_parent.numpy()[joints]) | set(model.joint_child.numpy()[joints])
        return {
            f"{name}/{model.body_label[body].rsplit('/', 1)[-1]}": body
            for name, owned, _, _ in self.objects
            for body in owned
            if body in bodies
        }

    def inactive_components(self):
        """Component node names currently parked and inactive in runtime solvers."""
        return frozenset(name for solver in self.cut_solvers for name in solver.inactive_targets())

    def inactive_bodies(self):
        """Body indices belonging to currently parked, inactive components."""
        inactive = self.inactive_components()
        if not inactive:
            return frozenset()
        return frozenset(body for node, (body, _) in self.free_components.items() if node in inactive)

    def restore_behavior_states(self, states):
        """Write decoded recordings, then synchronize behaviors with the restored scene."""
        behaviors = {behavior.obj.name: behavior for behavior in self.behaviors}
        for name, values in states.items():
            behaviors[name].restore_recording(values)
        for behavior in self.behaviors:
            behavior.after_state_restore(self)
        self._sensed = None
        self._cloth_forces = None
        self._cpu_contacts_pending = False
        self._invalidate_substep_cache()
        if isinstance(self.rigid_solver, _RigidMuJoCo):
            self.rigid_solver.invalidate_cpu_cache()
        self.graph = None
        self._mpm_graphs = None
        self.__dict__.pop("_relation_scene", None)

    @cached_property
    def _resettable_rigid_roots(self):
        model = self.model
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        enabled, kinds = model.joint_enabled.numpy(), model.joint_type.numpy()
        roots = {}
        for name, bodies, joints, shapes in self.objects:
            if len(bodies) != 1 or len(joints) != 1:
                continue
            (body,), (joint,) = bodies, joints
            if (
                parents[joint] == -1
                and children[joint] == body
                and enabled[joint]
                and kinds[joint] == newton.JointType.FREE
                and np.all(self.shape_frames[list(shapes)] == body)
            ):
                obj = self.model_task.object(name)
                if obj.kind == "rigid" and not obj.fixed and not obj.frozen and not obj.joints:
                    roots[name] = (body, joint)
        return roots

    def _restore_component_poses(self, placements, root_poses=()):
        model = self.model
        q, qd = self.state_0.joint_q.numpy(), self.state_0.joint_qd.numpy()
        parents = model.joint_parent.numpy()
        anchors, frames = model.joint_X_p.numpy(), model.joint_X_c.numpy()
        starts, dofs = self.q_start, model.joint_qd_start.numpy()
        rod_poses = []
        rigid_poses = list(root_poses)
        for name, pose in placements:
            if name in self.rod_components:
                rod_poses.append((self.rod_components[name], pose))
                if name not in self.free_components:
                    continue
            if name not in self.free_components:
                raise ValueError(f"{name}: layout placement requires a free rigid component or rod segment")
            _, index = self.free_components[name]
            if parents[index] != -1:
                raise ValueError(f"{name}: a free rigid component must have a world-rooted joint")
            rigid_poses.append((index, pose))
        for index, pose in rigid_poses:
            # Newton stores the pose between the joint frames, not the body's world pose.
            local = (
                wp.transform_inverse(transform(anchors[index])) * transform(pose) * transform(frames[index])
            )
            q[starts[index] : starts[index] + 7] = (*local.p, *local.q)
            qd[dofs[index] : dofs[index] + 6] = 0
        self.state_0.joint_q.assign(q)
        self.state_0.joint_qd.assign(qd)

        return tuple(rod_poses)

    def restore(self, state):
        """Restore recorded object, joint and particle states through their physical owners."""
        self.graph = None
        self._mpm_graphs = None
        self._cpu_contacts_pending = False
        self._invalidate_substep_cache()
        if isinstance(self.rigid_solver, _RigidMuJoCo):
            self.rigid_solver.invalidate_cpu_cache()
        state, command = state
        model = self.model
        q, qd = self.state_0.joint_q.numpy(), self.state_0.joint_qd.numpy()
        children, kinds, starts, dofs = (
            model.joint_child.numpy(),
            model.joint_type.numpy(),
            model.joint_q_start.numpy(),
            model.joint_qd_start.numpy(),
        )
        for name, pose, velocity, joints in state:
            cloth = get(self.cloths, name)
            if cloth is not None:
                span, _, _ = cloth
                self.state_0.particle_q[span].assign(np.asarray_chkfinite(pose))
                self.state_0.particle_qd[span].assign(np.asarray_chkfinite(velocity))
                continue
            placed = next((row for row in self.objects if row[0] == name), None)
            bodies = placed[1] if placed is not None else ()
            bodies = bodies or (self.bindings[name].bodies if name in self.bindings else ())
            bodies = bodies or tuple(i for i, label in enumerate(model.body_label) if label == name)
            indices = [j for j, b in enumerate(children) if b in bodies]
            centered_joint = None
            if placed is not None and len(bodies) == len(placed[2]) == 1:
                (free_root,) = placed[2]
                if kinds[free_root] == newton.JointType.FREE and children[free_root] != bodies[0]:
                    # The free coordinate belongs to the inertial parent, while recordings
                    # store the authored child's pose and its world COM velocity.
                    centered_joint = free_root
                    indices.append(free_root)
                    if pose is not None:
                        offset = wp.transform(wp.vec3(*self.body_com[bodies[0]]), wp.quat_identity())
                        pose = tuple(wp.transform_multiply(transform(pose), offset))
            for j in indices:
                if kinds[j] == newton.JointType.FIXED:
                    continue
                root = pose is not None and (children[j] == bodies[0] or j == centered_joint)
                if root and kinds[j] == newton.JointType.FREE:
                    q[starts[j] : starts[j] + 7], qd[dofs[j] : dofs[j] + 6] = pose, velocity
                for joint, position, speed in joints:
                    if model.joint_label[j].rsplit("/", 1)[-1] == joint:
                        q[starts[j]], qd[dofs[j]] = position, speed
        self.state_0.joint_q.assign(np.asarray_chkfinite(q))
        self.state_0.joint_qd.assign(np.asarray_chkfinite(qd))
        newton.eval_fk(model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        if self.task.deformable_solver == "nedo":
            self.fabric.reset(self.state_0, flags=0)
        self.apply_qpos(command)
        for behavior in self.behaviors:
            behavior.reset(self)

    def step(self, qpos=None, *, observe_substep=None) -> None:
        if qpos is None and self.whole_body is not None:
            qpos = self.applied_qpos
        if qpos is not None:
            self.apply_qpos(qpos, track=True)
        for before_control in self._before_control:
            before_control(self)
        if self._planar_command is not None:
            self._planar_command.assign(self.base_command.astype(np.float32).reshape(1, 3))
        cpu_fast = (
            isinstance(self.rigid_solver, _RigidMuJoCo)
            and self.rigid_solver.can_cpu_fast_step
            and not self.coupled
            and self.fabric is None
            and not self.behaviors
            and self.external_forces is None
            and self.state_1.body_qdd is None
            and self.state_1.body_parent_f is None
            and (self.control.joint_f is None or not self.control.joint_f.numpy().any())
            and self.history_sensor is None
            and (
                self._rigid_observables is None
                or (
                    not self._rigid_observables.is_requested(
                        newton.solvers.SolverBase.ObservableKind.BODY_QDD
                    )
                    and not self._rigid_observables.is_requested(
                        newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F
                    )
                )
            )
        )
        if cpu_fast:
            self._step_cpu_rigid(observe_substep=observe_substep)
            self._finish_control_step()
            return
        if self._arm_reference is not None:
            self._arm_reference.prepare(self._target, self._velocity_target)
        host_substeps = bool(self._host_behaviors) or observe_substep is not None
        whole_body = self.whole_body is not None and not self.whole_body.arm_reference
        capture_allowed = (
            self.model.device.is_cuda
            and not self._host_external_forces
            and (not self.base_binding or self._planar_command is not None or whole_body)
            and self._model_allows_capture
        )
        if capture_allowed and isinstance(self.rigid_solver, newton.solvers.SolverMuJoCo):
            # During capture, deterministic reductions must sort the full constraint capacity.
            # Outside capture Warp can size the sort from the records actually emitted.
            capture_allowed = not (self.rigid_solver.mjw_model.opt.deterministic & DeterminismType.ATOMICS)
        reference = (
            self._fixed_reference
            if self._fixed_reference is not None
            and capture_allowed
            and not host_substeps
            and not self.behaviors
            and self.external_forces is None
            and self.whole_body.initialized
            else None
        )
        # A mobile whole-body controller needs the newly solved base pose for each Ruckig update.
        host_controller = whole_body and reference is None
        graph_steps = 1 if host_substeps or host_controller or self.resize_room_pipeline else self.decimation
        split_mpm_graph = self.mpm_stride is not None and self.mpm_stride > 1 and graph_steps == 1
        # A replay must contain a complete cycle of the host-scheduled MPM solver,
        # or split into a rigid-only and an MPM-step 1-substep graph pair.
        if self.mpm_stride is not None and not split_mpm_graph and graph_steps % self.mpm_stride:
            capture_allowed = False
        fluid = self.solver.solver("fluid") if self.mpm_stride is not None else None
        if fluid is not None and self._mpm_graph_generation != fluid.model_generation:
            self.graph = None
            self._mpm_graphs = None
            if self._mpm_graph_generation >= 0:
                self._capture_after_frame = max(self._capture_after_frame, self.frame + 1)
            self._mpm_graph_generation = fluid.model_generation
        # Return to the published buffers at the control boundary (renderers can hold their views).
        swap_steps = (
            self.decimation - self.decimation % 2 if not host_substeps and self.external_forces is None else 0
        )
        # Use the ordinary first step after reset, even when its graph is still valid.
        graph_ready = self.frame >= self._capture_after_frame
        completed, error = self.decimation, None
        if reference is not None and graph_ready:
            completed, error = reference.prepare(self._target, self._velocity_target)
            if completed:
                self.control.joint_target_qd.assign(self._velocity_target)
        else:
            reference = None
        if self.graph is not None and (
            self._graph_steps != graph_steps
            or (self._mpm_graphs is not None) != split_mpm_graph
            or not capture_allowed
        ):
            self.graph = None
        if self.graph is None:
            self._mpm_graphs = None
        use_graph = graph_ready and capture_allowed and error is None
        if use_graph and self.graph is None and not self.resize_room_pipeline:
            if split_mpm_graph:
                saved_phase = fluid.phase
                try:
                    fluid.phase = 0
                    with wp.ScopedCapture(device=self.model.device) as capture_rigid:
                        self._substep(
                            observe=True,
                            swap=False,
                            reference=reference,
                            update_targets=not host_controller,
                        )
                    fluid.phase = self.mpm_stride - 1
                    with wp.ScopedCapture(device=self.model.device) as capture_mpm:
                        self._substep(
                            observe=True,
                            swap=False,
                            reference=reference,
                            update_targets=not host_controller,
                        )
                finally:
                    fluid.phase = saved_phase
                self._mpm_graphs = (capture_rigid.graph, capture_mpm.graph)
                self.graph = capture_mpm.graph
                self._graph_steps = 1
                self._mpm_graph_generation = fluid.model_generation
            else:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    # No substep consumer reads rigid contact forces in a behavior-free fabric frame.
                    for index in range(graph_steps):
                        observe = (
                            self.history_sensor is not None
                            or not self.one_way_fabric
                            or bool(self.behaviors)
                            or index == graph_steps - 1
                        )
                        self._substep(
                            observe=observe,
                            swap=graph_steps > 1 and index < swap_steps,
                            reference=reference,
                            update_targets=not host_controller,
                        )
                self.graph = capture.graph
                self._mpm_graphs = None
                self._graph_steps = graph_steps
                if fluid is not None:
                    self._mpm_graph_generation = fluid.model_generation
        steps = self.decimation // graph_steps if use_graph else completed
        # MuJoCo CPU converts contact geometry and wrenches on the host. Defer export
        # on intermediate substeps until a substep consumer actually queries contacts.
        lazy_cpu_contacts = (
            getattr(self.rigid_solver, "use_mujoco_cpu", False)
            and self.rigid_solver.mj_model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4
            and not self.coupled
            and self.history_sensor is None
            and not self.behaviors
            and self.external_forces is None
        )
        observe_substeps = not lazy_cpu_contacts
        for index in range(steps):
            self._cpu_contacts_pending = False
            if (
                use_graph
                and (self.resize_room_pipeline or self.graph is not None)
                and (fluid is None or fluid.model_generation == self._mpm_graph_generation)
            ):
                if host_controller:
                    self._substep_targets()
                if self.resize_room_pipeline:
                    self._room_graph_substep(reference, update_targets=not host_controller)
                elif self._mpm_graphs is not None:
                    fluid.phase = (fluid.phase + 1) % self.mpm_stride
                    wp.capture_launch(self._mpm_graphs[int(fluid.phase == 0)])
                else:
                    wp.capture_launch(self.graph)
            else:
                if fluid is not None and fluid.model_generation != self._mpm_graph_generation:
                    self.graph = None
                    self._mpm_graphs = None
                    self._capture_after_frame = max(self._capture_after_frame, self.frame + 1)
                    self._mpm_graph_generation = fluid.model_generation
                export_now = observe_substeps or index == steps - 1
                self._substep(
                    observe=export_now,
                    swap=index < swap_steps,
                    reference=reference,
                )
                self._cpu_contacts_pending = lazy_cpu_contacts and not export_now
            self._sensed = False
            self._cloth_forces = None
            self._invalidate_substep_cache()
            for behavior in self._host_behaviors:
                behavior.substep(self)
            if self._host_behaviors:
                self._invalidate_substep_cache()
            if observe_substep is not None:
                observe_substep(index + 1)
        self._cpu_contacts_pending = False
        if error is not None:
            raise error
        if self.fabric is not None:
            self.fabric.check_contacts()
        if self._cloth_contact_overflow is not None:
            overflow = self._cloth_contact_overflow.numpy()
            vertex = overflow[VERTEX_COLLISION_BUFFER_OVERFLOW_INDEX]
            edge = overflow[EDGE_COLLISION_BUFFER_OVERFLOW_INDEX]
            if vertex or edge:
                kind = "vertex and edge" if vertex and edge else "vertex" if vertex else "edge"
                raise RuntimeError(
                    f"VBD cloth {kind} self-contact capacity exceeded. "
                    "Set deformable_self_contact_capacity to the required vertex and edge capacities."
                )
        if self.particle_groups:
            self.solver.solver("fluid").check_sparse_grid_rebuild_status()
        self._finish_control_step()

    def _finish_control_step(self):
        self.sim_time += self.control_dt
        self._sensed = False
        self._cloth_forces = None
        self._invalidate_substep_cache()
        self.frame += 1
        for after_control in self._after_control:
            after_control(self)
        if self._wheel_roll is not None:
            wp.launch(
                roll_display_wheels,
                len(self.wheel_geometry),
                (
                    self.state_0.body_q,
                    self.state_0.joint_qd,
                    *self._planar_frame,
                    self._wheel_roll,
                    self.control_dt,
                    self.wheel_angles,
                ),
                device=self.model.device,
            )
        elif self.display_state is not None:
            self.render_body_transforms()

    def _substep_targets_cpu(self):
        base_velocity = None
        if self.base_binding:
            _, _, _, qx, qy, qz, qw = self.base_pose()
            vx, vy, wz = self.base_command
            base_velocity = np.array(
                (
                    (1.0 - 2.0 * (qy * qy + qz * qz)) * vx + 2.0 * (qx * qy - qw * qz) * vy,
                    2.0 * (qx * qy + qw * qz) * vx + (1.0 - 2.0 * (qx * qx + qz * qz)) * vy,
                    wz,
                ),
                dtype=np.float64,
            )
            if self.whole_body is None or self.whole_body.arm_reference or not self.whole_body.initialized:
                self._velocity_target[list(self.base_binding.dofs)] = base_velocity
                base_velocity = None
        if self.whole_body is not None and self.whole_body.initialized:
            self.whole_body.advance(self._target, self._velocity_target, base_velocity)

    def _step_cpu_rigid(self, *, observe_substep=None):
        def before_substep(mujoco_ctrl):
            self._substep_targets_cpu()
            self.rigid_solver.apply_cpu_targets(self._target, self._velocity_target, mujoco_ctrl=mujoco_ctrl)

        def after_substep(substep):
            self._sensed = False
            self._cloth_forces = None
            self._invalidate_substep_cache()
            observe_substep(substep)

        self._cpu_substep_live = True
        self._cpu_base_joint_q = None
        self._cpu_base_joint_qd = None
        try:
            self.rigid_solver.step_cpu_substeps(
                self.decimation,
                dt=self.physics_dt,
                state_in=self.state_0,
                state_out=self.state_1,
                control=self.control,
                observables=self.observables,
                before_substep=before_substep,
                after_substep=after_substep if observe_substep is not None else None,
                damping_fn=self._cpu_damping,
            )
        finally:
            self._cpu_substep_live = False
            self._cpu_base_joint_q = None
            self._cpu_base_joint_qd = None
        self._publish_state()
        self.control.joint_target_q.assign(self._target)
        self.control.joint_target_qd.assign(self._velocity_target)

    def _substep_targets(self):
        base_velocity = None
        if self._planar_command is not None:
            wp.launch(
                planar_velocity_target,
                1,
                (
                    self.state_0.body_q,
                    *self._planar_frame,
                    self._planar_command,
                    self.control.joint_target_qd,
                ),
                device=self.model.device,
            )
        elif self.base_binding:
            rotation = column_matrices([self.base_pose()])[0][:2, :2]
            base_velocity = np.r_[rotation @ self.base_command[:2], self.base_command[2]]
            if self.whole_body is None or self.whole_body.arm_reference or not self.whole_body.initialized:
                self._velocity_target[list(self.base_binding.dofs)] = base_velocity
                self.control.joint_target_qd.assign(self._velocity_target)
                base_velocity = None
        if self._arm_reference is not None:
            self._arm_reference.apply(self.control.joint_target_q)
        elif self.whole_body is not None and self.whole_body.initialized:
            self.whole_body.advance(self._target, self._velocity_target, base_velocity)
            self.control.joint_target_q.assign(self._target)
            self.control.joint_target_qd.assign(self._velocity_target)

    def _room_graph_substep(self, reference, *, update_targets):
        # SAP counts pairs beyond capacity but cannot store them. Check before solving,
        # so a resize can repeat collision detection on the same unadvanced state.
        # The same one-substep graph size can use either a buffered or a live controller.
        if self.graph is None or self.graph[0] is not self.pipeline or self.graph[1] is not reference:
            with wp.ScopedCapture(device=self.model.device) as collision:
                self._prepare_substep(reference, update_targets)
            with wp.ScopedCapture(device=self.model.device) as solve:
                self._solve_substep(observe=True, swap=False)
            self.graph = (self.pipeline, reference, collision.graph, solve.graph)
            self._graph_steps = 1
        _, _, collision_graph, solve_graph = self.graph
        wp.capture_launch(collision_graph)
        self._check_room_pairs()
        wp.capture_launch(solve_graph)

    def _substep(self, *, observe=True, swap=False, reference=None, update_targets=True):
        self._prepare_substep(reference, update_targets)
        if self.resize_room_pipeline:
            self._check_room_pairs()
        self._solve_substep(observe=observe, swap=swap)

    def _prepare_substep(self, reference, update_targets):
        if reference is not None:
            reference.apply(self.control.joint_target_q)
        elif update_targets:
            self._substep_targets()
        state = self.state_0
        state.clear_forces()
        if self.fabric is not None and self.fabric.reaction is not None:
            wp.copy(state.body_f, self.fabric.reaction)
        if self.damping is not None:
            wp.launch(
                damp_bodies,
                dim=self.model.body_count,
                inputs=[
                    self.damping,
                    self.model.body_mass,
                    self.model.body_inertia,
                    state.body_q,
                    state.body_qd,
                    self.model.gravity,
                    self.physics_dt,
                ],
                outputs=[state.body_f],
                device=self.model.device,
            )
        for apply_forces in self._object_forces:
            apply_forces(self, state)
        if self.external_forces is not None:
            self.external_forces(state)
        if self._cloth_grab is not None:
            # Keep grab inputs live in the CUDA graph, including between grabs.
            patch, target, stiffness, damping = self._cloth_grab
            wp.launch(
                apply_cloth_pull,
                dim=len(patch),
                inputs=[
                    patch,
                    target,
                    stiffness,
                    damping,
                    self.model.particle_mass,
                    state.particle_q,
                    state.particle_qd,
                ],
                outputs=[state.particle_f],
                device=self.model.device,
            )
        if self.pipeline is not None:
            self.pipeline.collide(state, self.contacts)

    def _check_room_pairs(self):
        if self._room_pair_host is not None:
            stream = wp.get_stream(self.model.device)
            wp.copy(self._room_pair_host, self.pipeline.broad_phase_pair_count, stream=stream)
            wp.synchronize_stream(stream)
            pairs = int(self._room_pair_host.numpy()[0])
        else:
            pairs = int(self.pipeline.broad_phase_pair_count.numpy()[0])
        if pairs > self.pipeline.shape_pairs_max:
            self.graph = None
            self.pipeline = self._room_pipeline(pairs * 2)
            if self.update_collision_pairs is not None:
                self.update_collision_pairs()
            self.pipeline.collide(self.state_0, self.contacts)

    def _solve_substep(self, *, observe, swap):
        state, out = self.state_0, self.state_1
        if self.pipeline is not None and self.contacts.rigid_contact_friction is not None:
            wp.launch(
                average_friction,
                dim=self.contacts.rigid_contact_max,
                inputs=[
                    self.contacts.rigid_contact_count,
                    self.contacts.rigid_contact_shape0,
                    self.contacts.rigid_contact_shape1,
                    self.shape_friction,
                ],
                outputs=[self.contacts.rigid_contact_friction],
                device=self.model.device,
            )
        if self._cloth_before_q is not None:
            # SolverVBD updates state.particle_q in place; save pre-step positions for settle_cloth.
            wp.copy(self._cloth_before_q, state.particle_q)
        self.solver.step(
            state,
            out,
            self.control,
            self.contacts,
            self.physics_dt,
            observables=self.observables if observe else None,
        )
        if self.history_sensor is not None:
            contacts = self.solver.entry_contacts("rigid", self.contacts) if self.coupled else self.contacts
            self.history_sensor.update(None, contacts, observables=self.rigid_observables)
            total = self.history_sensor.force_matrix
            wp.launch(
                record_normal_force,
                dim=total.shape,
                inputs=[
                    total,
                    self.history_sensor.force_matrix_friction,
                    self.history_cursor,
                    self.contact_history,
                ],
                device=self.model.device,
            )
            wp.launch(
                advance_contact_history,
                dim=1,
                inputs=[self.history_cursor, self.decimation],
                device=self.model.device,
            )
        if self.particle_groups and self.mpm_stride is None and self.task.mpm_project_outside:
            project_fluid(self.solver, out, self.physics_dt)
        if self.fabric is not None:
            self.fabric.step(state, out, self.control, self.physics_dt)
        elif self.cloths:
            before = state
            if self._cloth_before_q is not None:
                before = copy(state)
                before.particle_q = self._cloth_before_q
            settle_cloth(self.model, self.cloths, before, out, self.physics_dt)
        if self.material_hooks is not None:
            self.material_hooks[1](out)
        for update in self._after_solve:
            update(self, state, out)
        if swap:
            # The old input will next be used as output. Do not publish its applied forces.
            state.clear_forces()
            self.state_0, self.state_1 = out, state
        else:
            self._publish_state()
        for behavior in self._device_behaviors:
            behavior.substep(self)

    def _prepare_vbd_joint_observations(self):
        if not self.material_vbd or not self.model.articulation_count:
            return None
        model = self.model
        children = model.joint_child.numpy()
        # Slider displacement is unique. Rotary joints require a winding reference
        # that cannot be recovered from a single pair of body poses.
        sliders = model.joint_type.numpy() == newton.JointType.PRISMATIC
        if self.proxy_vbd:
            sliders &= ~np.isin(children, self.robot_bodies)
        joint_articulation = model.joint_articulation.numpy()
        readable = (model.body_flags.numpy()[children] & newton.BodyFlags.ALL) != 0
        joints = np.flatnonzero(sliders & (joint_articulation >= 0) & readable)
        if not joints.size:
            return None
        selected_q = np.zeros(model.joint_coord_count, dtype=bool)
        selected_qd = np.zeros(model.joint_dof_count, dtype=bool)
        selected_q[model.joint_q_start.numpy()[joints]] = True
        selected_qd[model.joint_qd_start.numpy()[joints]] = True
        device = model.device
        return (
            wp.array(np.unique(joint_articulation[joints]), dtype=int, device=device),
            wp.array(selected_q, dtype=bool, device=device),
            wp.array(selected_qd, dtype=bool, device=device),
            wp.empty_like(model.joint_q),
            wp.empty_like(model.joint_qd),
        )

    def read_host_state(self, *, recording=True):
        """Read poses, velocities and contact forces with one CUDA stream synchronization."""
        if self._cpu_substep_live:
            values = (
                self.substep_body_q(),
                self.substep_body_qd(),
                self.substep_joint_q(),
                self.substep_joint_qd(),
            )
            if self.contact_sensor is not None and self._sensed is not None:
                self._contact_force_buffer()
            self._publish_host_state(values, self.contact_forces())
            if recording and self.recording_readback is not None:
                stream = wp.get_stream(self.model.device) if self.model.device.is_cuda else None
                self.recording_readback(self.host_state[-1] is not None, stream)
                if stream is not None:
                    wp.synchronize_stream(stream)
            return self.host_state
        state = self.state_0
        joint_q, joint_qd = (
            self._vbd_projected_joints()
            if self._vbd_joint_observations is not None
            else (state.joint_q, state.joint_qd)
        )
        arrays = (state.body_q, state.body_qd, joint_q, joint_qd)
        if not self.model.device.is_cuda:
            if self.contact_sensor is not None and self._sensed is not None:
                self._contact_force_buffer()
            self._publish_host_state(tuple(array.numpy() for array in arrays), self.contact_forces())
            if recording and self.recording_readback is not None:
                self.recording_readback(self.host_state[-1] is not None, None)
            return self.host_state
        has_playback_forces = self.playback_forces is not None
        sensor_buffer = self._contact_force_buffer()
        force_buffer = None if has_playback_forces else sensor_buffer
        if self._host_state_buffers is None:
            buffers = (
                (*arrays, self.contact_sensor.force_matrix)
                if self.contact_sensor is not None and self.proxy_vbd
                else arrays
            )
            self._host_state_buffers = tuple(
                wp.empty(array.shape, dtype=array.dtype, device="cpu", pinned=True) for array in buffers
            )
        copy_force_matrix = force_buffer is not None and self.proxy_vbd
        sources = (*arrays, force_buffer) if copy_force_matrix else arrays
        stream = wp.get_stream(self.model.device)
        buffers = self._host_state_buffers[: len(sources)]
        for host, device in zip(buffers, sources, strict=True):
            wp.copy(host, device, stream=stream)
        obs = self.rigid_observables
        batched_contacts = (
            force_buffer is not None
            and not self.proxy_vbd
            and self._shape_contact_rows is None
            and obs is not None
            and isinstance(obs.contacts.rigid_contact_count, wp.array)
        )
        if batched_contacts:
            buf = obs.contacts
            if self._substep_contact_count_host is None:
                self._substep_contact_count_host = wp.empty(
                    1, dtype=buf.rigid_contact_count.dtype, device="cpu", pinned=True
                )
            full_cap = len(buf.rigid_contact_shape0)
            if self._substep_contact_buffers is None or self._substep_contact_buffers[0] < full_cap:
                self._substep_contact_buffers = (
                    full_cap,
                    wp.empty(full_cap, dtype=buf.rigid_contact_shape0.dtype, device="cpu", pinned=True),
                    wp.empty(full_cap, dtype=buf.rigid_contact_shape1.dtype, device="cpu", pinned=True),
                    wp.empty(full_cap, dtype=obs.contact_f.dtype, device="cpu", pinned=True),
                    wp.empty(full_cap, dtype=buf.rigid_contact_normal.dtype, device="cpu", pinned=True),
                )
            _, h_s0, h_s1, h_f, h_n = self._substep_contact_buffers
            wp.copy(self._substep_contact_count_host, buf.rigid_contact_count, stream=stream)
            if full_cap:
                wp.copy(h_s0, buf.rigid_contact_shape0, count=full_cap, stream=stream)
                wp.copy(h_s1, buf.rigid_contact_shape1, count=full_cap, stream=stream)
                wp.copy(h_f, obs.contact_f, count=full_cap, stream=stream)
                wp.copy(h_n, buf.rigid_contact_normal, count=full_cap, stream=stream)
        if recording and self.recording_readback is not None:
            self.recording_readback(has_playback_forces or force_buffer is not None, stream)
        wp.synchronize_stream(stream)
        values = tuple(host.numpy().copy() for host in buffers)
        if batched_contacts:
            count = int(self._substep_contact_count_host.numpy()[0])
            if count > full_cap:
                raise RuntimeError(
                    f"Rigid contact count ({count}) exceeds contact buffer capacity ({full_cap})"
                )
            if count <= 0:
                shapes = np.empty(0, dtype=np.int32)
                vectors = np.empty((0, 3), dtype=np.float32)
                self._shape_contact_rows = (shapes, shapes, vectors, vectors)
            else:
                self._shape_contact_rows = (
                    h_s0.numpy()[:count].copy(),
                    h_s1.numpy()[:count].copy(),
                    h_f.numpy()[:count, :3].copy(),
                    h_n.numpy()[:count].copy(),
                )
        forces = None
        if force_buffer is not None:
            if self.proxy_vbd:
                forces = self._forces = values[-1].reshape(self.model.body_count, -1, 3)
            else:
                forces = self._forces = self._deterministic_contact_forces()
        if self.playback_forces is not None:
            forces = self.playback_forces
        return self._publish_host_state(values[:4], forces)

    def _vbd_projected_joints(self):
        """Project VBD-owned prismatic sliders into readback buffers without mutating state_0."""
        state = self.state_0
        articulations, selected_q, selected_qd, observed_q, observed_qd = self._vbd_joint_observations
        newton.eval_ik(self.model, state, observed_q, observed_qd, indices=articulations)
        wp.launch(
            merge_joint_observations,
            max(len(state.joint_q), len(state.joint_qd)),
            inputs=[state.joint_q, state.joint_qd, selected_q, selected_qd, observed_q, observed_qd],
            device=self.model.device,
        )
        return observed_q, observed_qd

    def _publish_host_state(self, values, forces):
        for name, value in zip(("body_q", "body_qd", "joint_q", "joint_qd"), values, strict=True):
            if not np.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite physics state in {name} at frame {self.frame}")
        self.host_state = (*values, forces)
        self._substep_body_q, self._substep_body_qd, self._substep_joint_q, self._substep_joint_qd = values
        return self.host_state

    def _read_state_array(self, slot, device_array):
        if not self.model.device.is_cuda:
            return device_array.numpy()
        if self._host_state_buffers is None:
            arrays = (self.state_0.body_q, self.state_0.body_qd, self.state_0.joint_q, self.state_0.joint_qd)
            buffers = (
                (*arrays, self.contact_sensor.force_matrix)
                if self.contact_sensor is not None and self.proxy_vbd
                else arrays
            )
            self._host_state_buffers = tuple(
                wp.empty(array.shape, dtype=array.dtype, device="cpu", pinned=True) for array in buffers
            )
        host = self._host_state_buffers[slot]
        stream = wp.get_stream(self.model.device)
        wp.copy(host, device_array, stream=stream)
        wp.synchronize_stream(stream)
        return host.numpy().copy()

    def substep_body_q(self) -> np.ndarray:
        """Read current substep body poses, cached until the next physics substep."""
        if self._substep_body_q is None:
            self._substep_body_q = (
                self.rigid_solver.cpu_body_poses()
                if self._cpu_substep_live
                else self._read_state_array(0, self.state_0.body_q)
            )
        return self._substep_body_q

    def substep_body_qd(self) -> np.ndarray:
        """Read current substep body velocities, cached until the next physics substep."""
        if self._substep_body_qd is None:
            self._substep_body_qd = (
                self.rigid_solver.cpu_body_velocities()
                if self._cpu_substep_live
                else self._read_state_array(1, self.state_0.body_qd)
            )
        return self._substep_body_qd

    def substep_joint_q(self) -> np.ndarray:
        """Read current substep joint coordinates, cached until the next physics substep."""
        if self._substep_joint_q is None:
            if self._cpu_substep_live:
                if self._cpu_base_joint_q is None:
                    self._cpu_base_joint_q = self._read_state_array(2, self.state_0.joint_q)
                self._substep_joint_q = self.rigid_solver.cpu_joint_q(self._cpu_base_joint_q)
            elif self._vbd_joint_observations is not None:
                observed_q, _ = self._vbd_projected_joints()
                self._substep_joint_q = self._read_state_array(2, observed_q)
            else:
                self._substep_joint_q = self._read_state_array(2, self.state_0.joint_q)
        return self._substep_joint_q

    def substep_joint_qd(self) -> np.ndarray:
        """Read current substep joint velocities, cached until the next physics substep."""
        if self._substep_joint_qd is None:
            if self._cpu_substep_live:
                if self._cpu_base_joint_qd is None:
                    self._cpu_base_joint_qd = self._read_state_array(3, self.state_0.joint_qd)
                self._substep_joint_qd = self._cpu_joint_qd(self._cpu_base_joint_qd)
            elif self._vbd_joint_observations is not None:
                _, observed_qd = self._vbd_projected_joints()
                self._substep_joint_qd = self._read_state_array(3, observed_qd)
            else:
                self._substep_joint_qd = self._read_state_array(3, self.state_0.joint_qd)
        return self._substep_joint_qd

    def _cpu_joint_qd(self, base_joint_qd: np.ndarray) -> np.ndarray:
        """Convert live CPU MjData.qvel into Newton joint_qd layout (float32)."""
        solver = self.rigid_solver
        solver._ensure_cpu_bridge()
        if self._cpu_qd_map is None:
            mj_qd_start = solver.mj_qd_start.numpy().copy()
            kinematic = int(newton.BodyFlags.KINEMATIC)
            free_kind, ball_kind = int(newton.JointType.FREE), int(newton.JointType.BALL)
            scalar_nw, scalar_mj = [], []
            for j in range(self.model.joint_count):
                if (solver._cpu_body_flags[solver._cpu_joint_child[j]] & kinematic) != 0:
                    continue
                if int(solver._cpu_mj_q_start[j]) < 0:
                    continue
                kind = int(solver._cpu_joint_type[j])
                if kind in (free_kind, ball_kind):
                    continue
                axes = int(solver._cpu_joint_dof_dim[j, 0] + solver._cpu_joint_dof_dim[j, 1])
                nw_qd = int(solver._cpu_joint_qd_start[j])
                mj_qd = int(mj_qd_start[j])
                for axis in range(axes):
                    scalar_nw.append(nw_qd + axis)
                    scalar_mj.append(mj_qd + axis)
            self._cpu_qd_map = (
                mj_qd_start,
                np.asarray(scalar_nw, dtype=np.intp),
                np.asarray(scalar_mj, dtype=np.intp),
            )
        mj_qd_start, scalar_nw, scalar_mj = self._cpu_qd_map
        qd = np.array(base_joint_qd, dtype=np.float32, copy=True)
        qpos = solver.mj_data.qpos
        qvel = solver.mj_data.qvel
        if scalar_nw.size:
            qd[scalar_nw] = qvel[scalar_mj].astype(np.float32)
        for j in solver._cpu_free_jids.tolist():
            mj_q = int(solver._cpu_mj_q_start[j])
            mj_qd = int(mj_qd_start[j])
            nw_qd = int(solver._cpu_joint_qd_start[j])
            child = int(solver._cpu_joint_child[j])
            raw_q = qpos[mj_q + 3 : mj_q + 7].astype(np.float32)
            raw_qd = qvel[mj_qd : mj_qd + 6].astype(np.float32)
            world_rot = wp.quat(raw_q[1], raw_q[2], raw_q[3], raw_q[0])
            xp = solver._cpu_joint_X_p[j]
            q_p = wp.quat(xp[3], xp[4], xp[5], xp[6])
            w_body = wp.vec3(raw_qd[3], raw_qd[4], raw_qd[5])
            w_world = wp.quat_rotate(world_rot, w_body)
            com = self.body_com[child]
            com_world = wp.quat_rotate(world_rot, wp.vec3(float(com[0]), float(com[1]), float(com[2])))
            v_origin_world = wp.vec3(raw_qd[0], raw_qd[1], raw_qd[2])
            v_com_world = v_origin_world + wp.cross(w_world, com_world)
            v_com_parent = wp.quat_rotate_inv(q_p, v_com_world)
            w_parent = wp.quat_rotate_inv(q_p, w_world)
            qd[nw_qd : nw_qd + 6] = (*v_com_parent, *w_parent)
        for j in solver._cpu_ball_jids.tolist():
            mj_q = int(solver._cpu_mj_q_start[j])
            mj_qd = int(mj_qd_start[j])
            nw_qd = int(solver._cpu_joint_qd_start[j])
            raw_q = qpos[mj_q : mj_q + 4].astype(np.float32)
            raw_qd = qvel[mj_qd : mj_qd + 3].astype(np.float32)
            q_mj = wp.quat(raw_q[1], raw_q[2], raw_q[3], raw_q[0])
            xc = solver._cpu_joint_X_c[j]
            q_cj = wp.quat(xc[3], xc[4], xc[5], xc[6])
            mj_to_anchor = wp.quat_inverse(q_cj) * q_mj
            w_newton = wp.quat_rotate(mj_to_anchor, wp.vec3(raw_qd[0], raw_qd[1], raw_qd[2]))
            qd[nw_qd : nw_qd + 3] = (*w_newton,)
        return qd

    @property
    def initial_qpos(self) -> np.ndarray:
        return np.concatenate([p.initial_qpos for p in self.task.robot.parts]).astype(np.float32)

    def read_qpos(self, *, host_state=None) -> np.ndarray:
        q = self.substep_joint_q() if host_state is None else host_state[2]
        values = []
        for part in self.task.robot.parts:
            value = q[list(self.bindings[part.name].coordinates)]
            if part.kind == "gripper":
                value = [np.clip((value[0] - part.closed[0]) / (part.open[0] - part.closed[0]), 0, 1)]
            elif part.kind == "base":
                value = self.base_velocity(host_state=host_state)
            values.append(value)
        return np.concatenate(values).astype(np.float32)

    def apply_qpos(self, qpos, *, track=False) -> None:
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if qpos.size != self.task.robot.action_dim or not np.isfinite(qpos).all():
            raise ValueError(f"expected {self.task.robot.action_dim} finite action values, got {qpos}")
        offset = 0
        for part in self.task.robot.parts:
            values = qpos[offset : offset + part.action_dim]
            if part.kind == "base":
                self.base_command = np.clip(
                    values, -np.asarray(self.task.robot.max_vel), self.task.robot.max_vel
                )
            else:
                self._target[list(self.bindings[part.name].coordinates)] = (
                    part.target(values[0]) if part.kind == "gripper" else values
                )
            offset += part.action_dim
        if self.whole_body is not None:
            if track:
                self.whole_body.set_goal(self._target, self.state_0)
            else:
                self.whole_body.restart(self._target)
        self.control.joint_target_q.assign(self._target)
        self.applied_qpos = qpos.astype(np.float32)

    def set_wheel_speeds(self, speeds):
        """Set persistent angular-velocity targets for the rig's physical wheel motors, in rad/s."""
        values = np.asarray_chkfinite(speeds, dtype=float)
        if not len(self.drive_dofs) or values.shape != (len(self.drive_dofs),):
            raise ValueError("Expected one speed per physical wheel motor in the robot preset's drive order")
        self._velocity_target[self.drive_dofs] = values
        self.control.joint_target_qd.assign(self._velocity_target)

    def measure_wheels(self):
        """Rest-frame wheel centres, rolling headings and radii from imported joint/shape geometry."""
        if self.display_state is None:
            return ()
        model = self.model
        poses = column_matrices(self.body_q())
        base_inv = np.linalg.inv(column_matrices([self.base_pose()])[0])
        children, parents = model.joint_child.numpy(), model.joint_parent.numpy()
        starts, axes = model.joint_qd_start.numpy(), model.joint_axis.numpy()
        anchors = column_matrices(model.joint_X_p.numpy())
        shapes, types, scales = model.shape_body.numpy(), model.shape_type.numpy(), model.shape_scale.numpy()

        def axis(j):
            return base_inv[:3, :3] @ poses[parents[j], :3, :3] @ anchors[j, :3, :3] @ axes[starts[j]]

        result = []
        steers, drives = self.wheel_joints
        for steer, drive in zip(steers or (None,) * len(drives), drives, strict=True):
            centre = (base_inv @ poses[children[drive if steer is None else steer]])[:2, 3]
            tangent = np.cross(axis(drive), (0, 0, 1))
            radii = []
            for i in np.flatnonzero(shapes == children[drive]):
                mesh = model.shape_source[i]
                if mesh is not None:
                    radii.append(np.max(np.ptp(np.asarray(mesh.vertices) * scales[i], axis=0)) / 2)
                elif types[i] in (newton.GeoType.CYLINDER, newton.GeoType.SPHERE):
                    radii.append(scales[i, 0])
            if not radii:
                raise ValueError(f"wheel radius unavailable: {model.body_label[children[drive]]}")
            sign = None if steer is None else np.sign(axis(steer)[2])
            result.append((centre, np.arctan2(tangent[1], tangent[0]), sign, max(radii)))
        return tuple(result)

    def base_pose(self, body_q=None):
        if self.chassis_body is None and not self.base_binding:
            return np.array(self.task.robot.base)
        body = self.base_body if self.chassis_body is None else self.chassis_body
        if body_q is not None:
            pose = body_q[body]
        elif isinstance(self, Physics) and self._cpu_substep_live:
            pose = self.rigid_solver.cpu_body_pose(body)
        elif isinstance(self, Physics) and self._substep_body_q is not None:
            pose = self._substep_body_q[body]
        else:
            pose = self.state_0.body_q[body : body + 1].numpy()[0]
        if self.chassis_body is not None:
            pose = wp.transform_multiply(transform(pose), self.chassis_to_rig)
            return np.asarray((*pose.p, *pose.q))
        return pose

    def base_velocity(self, *, host_state=None):
        body_q = None if host_state is None else host_state[0]
        if self.chassis_body is not None:
            poses = self.body_q() if body_q is None else body_q
            speeds = self.body_qd() if host_state is None else host_state[1]
            # The free body's twist is at its COM. Report the velocity of the rig origin in rig axes.
            chassis = column_matrices(poses[self.chassis_body : self.chassis_body + 1])[0]
            rig = chassis @ column_matrices([[*self.chassis_to_rig.p, *self.chassis_to_rig.q]])[0]
            com = chassis[:3, :3] @ self.body_com[self.chassis_body] + chassis[:3, 3]
            linear, angular = np.split(speeds[self.chassis_body], 2)
            local_linear = rig[:3, :3].T @ (linear + np.cross(angular, rig[:3, 3] - com))
            return np.array([*local_linear[:2], rig[:3, 2] @ angular])
        if not self.base_binding:
            return np.zeros(3)
        joint_qd = (
            (self.substep_joint_qd() if isinstance(self, Physics) else self.state_0.joint_qd.numpy())
            if host_state is None
            else host_state[3]
        )
        velocity = joint_qd[list(self.base_binding.dofs)]
        return np.array(
            [*(column_matrices([self.base_pose(body_q)])[0][:2, :2].T @ velocity[:2]), velocity[2]]
        )

    def notify_pose_edits(self, flags):
        if flags & (newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES):
            self.__dict__.pop("_relation_scene", None)
        if flags:
            self.graph = None
            self._mpm_graphs = None
            if flags & ~newton.ModelFlags.CONSTRAINT_PROPERTIES:
                self._capture_after_frame = max(self._capture_after_frame, self.frame + 1)
            self.solver.notify_model_changed(flags)
            if self.fabric is not None:
                self.fabric.notify_model_changed(flags)
                if self.task.deformable_solver == "nedo":
                    # NeDO replaces its optimizer buffers and needs one warmup step before capture.
                    self.graph = None
                    self._capture_after_frame = self.frame + 1
            if self.particle_groups and flags & newton.ModelFlags.SHAPE_PROPERTIES:
                # The coupled view now has the new shape poses. Rebuild its merged
                # colliders because world-attached shapes have no moving body frame.
                fluid = self.solver.solver("fluid")
                fluid_colliders(fluid.model)
                setup_fluid_colliders(fluid)

    @property
    def external_forces(self):
        return self._external_forces

    @external_forces.setter
    def external_forces(self, callback):
        self.set_external_forces(callback)

    def set_external_forces(self, callback, *, graph_safe=False):
        """Register a substep force. Graph-safe callbacks read changing inputs from device arrays."""
        self._external_forces = callback
        self._host_external_forces = callback is not None and not graph_safe
        self.graph = None

    def normal_contact_force(self, bodies):
        """Sum the normal contact forces on the selected bodies in world coordinates."""
        if self._contact_force_buffer() is None and (
            self.playback_forces is None or self.contact_sensor is None
        ):
            return np.zeros(3, dtype=np.float32)
        sensor = self.contact_sensor
        return (sensor.total_force.numpy()[bodies] - sensor.total_force_friction.numpy()[bodies]).sum(axis=0)

    def total_contact_force(self, bodies):
        """Sum normal and friction forces, including contacts with world-owned shapes."""
        if self._contact_force_buffer() is None and (
            self.playback_forces is None or self.contact_sensor is None
        ):
            return np.zeros(3, dtype=np.float32)
        return self.contact_sensor.total_force.numpy()[list(bodies)].sum(axis=0)

    def contact_forces(self) -> np.ndarray | None:
        """``[body, counterpart, xyz]`` forces from the last physics step."""
        if self.playback_forces is not None:
            return self.playback_forces
        if self.contact_sensor is None or self._sensed is None:
            return None
        if self._forces is None:
            if self.proxy_vbd:
                force_buffer = self._contact_force_buffer()
                if force_buffer is None:
                    return None
                self._forces = force_buffer.numpy().reshape(self.model.body_count, -1, 3)
            else:
                self._forces = self._deterministic_contact_forces()
        return self._forces

    def contact_force(self, a, b):
        if not len(a) or not len(b):
            return 0.0
        body_count = self.model.body_count
        if (
            len(a) == 1
            and len(b) == 1
            and a[0] < body_count
            and b[0] < body_count
            and isinstance(self, Physics)
            and self.playback_forces is None
            and not self.proxy_vbd
            and self._forces is None
        ):
            if self.contact_sensor is None or self._sensed is None:
                return 0.0
            if self._cpu_contacts_pending or (
                self._cpu_substep_live and self.rigid_solver._cpu_contact_cache is None
            ):
                return self._cpu_pair_contact_force(a, b)
            unique_keys, magnitudes = self._substep_body_pair_norms()
            return _query_pair_norms(unique_keys, magnitudes, body_count, a, b)
        dynamic_a, dynamic_b = ([i for i in frames if i < body_count] for frames in (a, b))
        magnitudes = [0.0]
        if dynamic_a and dynamic_b:
            if (
                isinstance(self, Physics)
                and self.playback_forces is None
                and not self.proxy_vbd
                and self._forces is None
            ):
                if self.contact_sensor is not None and self._sensed is not None:
                    if self._cpu_contacts_pending or (
                        self._cpu_substep_live and self.rigid_solver._cpu_contact_cache is None
                    ):
                        magnitudes.append(self._cpu_pair_contact_force(dynamic_a, dynamic_b))
                    else:
                        unique_keys, pair_mags = self._substep_body_pair_norms()
                        magnitudes.append(
                            _query_pair_norms(unique_keys, pair_mags, body_count, dynamic_a, dynamic_b)
                        )
            elif (forces := self.contact_forces()) is not None:
                magnitudes.append(
                    float(
                        max(
                            np.linalg.norm(forces[np.ix_(x, y)], axis=-1).max()
                            for x, y in ((dynamic_a, dynamic_b), (dynamic_b, dynamic_a))
                        )
                    )
                )
        if (dynamic_a or dynamic_b) and (len(dynamic_a) != len(a) or len(dynamic_b) != len(b)):
            magnitudes.append(float(np.linalg.norm(self.fixed_contact_pairs(a, b), axis=-1).max()))
        return max(magnitudes)

    def _flush_cpu_contacts(self):
        if self._cpu_contacts_pending:
            obs = self._rigid_observables
            if obs is not None and obs.is_requested(newton.solvers.SolverBase.ObservableKind.CONTACT_F):
                self.rigid_solver._populate_contact_observables(
                    obs.contacts, obs.contact_f, warning_stacklevel=5
                )
            self._cpu_contacts_pending = False

    def _cpu_pair_contact_force(self, dynamic_a, dynamic_b):
        solver = self.rigid_solver
        data = solver.mj_data
        ncon = int(data.ncon)
        capacity = min(int(solver.get_max_contact_count()), int(self.contacts.rigid_contact_max))
        if ncon > capacity:
            raise RuntimeError(
                f"CPU MuJoCo contact count ({ncon}) exceeds contact export capacity ({capacity})"
            )
        count = ncon
        if count <= 0:
            return 0.0
        if self._cpu_geom_to_body is None or len(self._cpu_geom_to_body) != solver.mj_model.ngeom:
            geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()[0]
            self._cpu_geom_to_body = np.where(
                geom_to_shape >= 0, self._shape_body[np.maximum(geom_to_shape, 0)], -1
            )
        geoms = data.contact.geom[:count]
        b0 = self._cpu_geom_to_body[geoms[:, 0]]
        b1 = self._cpu_geom_to_body[geoms[:, 1]]
        a_arr = np.asarray(dynamic_a, dtype=np.int32)
        b_arr = np.asarray(dynamic_b, dtype=np.int32)
        in_a0 = b0 == a_arr[0] if len(a_arr) == 1 else np.isin(b0, a_arr)
        in_a1 = b1 == a_arr[0] if len(a_arr) == 1 else np.isin(b1, a_arr)
        in_b0 = b0 == b_arr[0] if len(b_arr) == 1 else np.isin(b0, b_arr)
        in_b1 = b1 == b_arr[0] if len(b_arr) == 1 else np.isin(b1, b_arr)
        rows = np.flatnonzero((in_a0 & in_b1) | (in_b0 & in_a1))
        if not len(rows):
            return 0.0
        wrenches = np.empty((len(rows), 6), dtype=np.float64)
        for out_idx, idx in enumerate(rows.tolist()):
            mujoco.mj_contactForce(solver.mj_model, data, idx, wrenches[out_idx])
        row_frames = data.contact.frame[rows].reshape(len(rows), 3, 3)
        forces = -np.einsum("ni,nij->nj", wrenches[:, :3], row_frames).astype(np.float32)
        body_count = self.model.body_count
        unique_keys, pair_forces = _reduce_body_pair_forces(b0[rows], b1[rows], forces, body_count)
        return _query_pair_norms(
            unique_keys, np.linalg.norm(pair_forces, axis=-1), body_count, dynamic_a, dynamic_b
        )

    def _contact_force_buffer(self):
        if self.contact_sensor is None or self._sensed is None:
            return None
        if not self._sensed:
            contacts = self.solver.entry_contacts("rigid", self.contacts) if self.coupled else self.contacts
            self.contact_sensor.update(None, contacts, observables=self.rigid_observables)
            if self.proxy_vbd:
                # Robot-robot forces belong to the articulation solver. The VBD view
                # contains all bodies and supplies the material and cross-solver pairs.
                robot = self.observables.entry_observables["robot"]
                self.robot_contact_sensor.update(None, robot.contacts, observables=robot)
                wp.launch(
                    copy_robot_contact_forces,
                    dim=self.robot_contact_sensor.force_matrix.shape,
                    inputs=[self.robot_contact_ids, self.robot_contact_sensor.force_matrix],
                    outputs=[self.contact_sensor.force_matrix],
                    device=self.model.device,
                )
                self._forces = None
            self._sensed = True
        return self.contact_sensor.force_matrix

    def _substep_body_pair_forces(self):
        if self._substep_pair_forces is not None:
            return self._substep_pair_forces
        first, second, force, _ = self.rigid_shape_contact_rows()
        if len(first):
            b0 = np.where(first >= 0, self._shape_body[np.maximum(first, 0)], -1)
            b1 = np.where(second >= 0, self._shape_body[np.maximum(second, 0)], -1)
            unique_keys, pair_forces = _reduce_body_pair_forces(b0, b1, force, self.model.body_count)
            magnitudes = np.linalg.norm(pair_forces, axis=-1)
            self._substep_pair_forces = (unique_keys, pair_forces, magnitudes)
        else:
            self._substep_pair_forces = (
                np.empty(0, dtype=np.int64),
                np.empty((0, 3), dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )
        return self._substep_pair_forces

    def _substep_body_pair_norms(self):
        unique_keys, _, magnitudes = self._substep_body_pair_forces()
        return unique_keys, magnitudes

    def _deterministic_contact_forces(self):
        unique_keys, pair_forces, _ = self._substep_body_pair_forces()
        return _materialize_pair_forces(unique_keys, pair_forces, self.model.body_count)

    def has_cloth(self, name) -> bool:
        return name in self._cloth_index

    def cloth_contact_forces(self) -> np.ndarray | None:
        """``[body, cloth]`` positive normal contact loads (N) from the last physics substep."""
        if self.playback_cloth_forces is not None:
            return self.playback_cloth_forces
        if not self.cloths or not self.model.body_count:
            return None
        if self._cloth_forces is not None:
            return self._cloth_forces
        forces = np.zeros((self.model.body_count, len(self.cloths)), dtype=np.float32)
        if self._sensed is None:
            self._cloth_forces = forces
            return forces
        if hasattr(self.solver, "_admm_dynamic_rp_contact_groups"):
            for group in self.solver._admm_dynamic_rp_contact_groups:
                count = int(group.active_count.numpy()[0])
                if count <= 0:
                    continue
                shapes = group.shape_ids[:count].numpy()
                particles = group.particle_ids[:count].numpy()
                normals = group.normal[:count].numpy()
                force = group.W[:count].numpy()[:, None] * group.lambda_[:count].numpy()
                loads = np.einsum("ij,ij->i", force, normals)
                bodies = self._shape_body[shapes]
                cloths = self._particle_cloth[particles]
                active = (bodies >= 0) & (cloths >= 0) & (loads > 0.0)
                if active.any():
                    np.add.at(forces, (bodies[active], cloths[active]), loads[active])
        else:
            contacts = obs = None
            if isinstance(self.fabric, OneWayFabric):
                contacts, obs = self.fabric.contacts, self.fabric.observables
            elif self.material_vbd and self.rigid_observables is not None:
                contacts = (
                    self.solver.entry_contacts("rigid", self.contacts) if self.coupled else self.contacts
                )
                obs = self.rigid_observables
            if contacts is not None and obs is not None and hasattr(obs, "contact_f"):
                count = int(contacts.soft_contact_count.numpy()[0])
                if count > 0:
                    shapes = contacts.soft_contact_shape.numpy()[:count]
                    particles = contacts.soft_contact_indices.numpy()[:count, 0]
                    normals = contacts.soft_contact_normal.numpy()[:count]
                    contact_f = obs.contact_f.numpy()[:count, :3]
                    loads = -np.einsum("ij,ij->i", contact_f, normals)
                    bodies = self._shape_body[shapes]
                    cloths = self._particle_cloth[particles]
                    active = (bodies >= 0) & (cloths >= 0) & (loads > 0.0)
                    if active.any():
                        np.add.at(forces, (bodies[active], cloths[active]), loads[active])
        self._cloth_forces = forces
        return forces

    def cloth_contact_force(self, bodies, name) -> float:
        """Sum positive normal contact load (N) between dynamic rigid bodies and a cloth."""
        if not len(bodies) or name not in self._cloth_index:
            return 0.0
        forces = self.cloth_contact_forces()
        if forces is None:
            return 0.0
        cloth = self._cloth_index[name]
        dynamic = [b for b in bodies if 0 <= b < len(forces)]
        return float(forces[dynamic, cloth].sum()) if dynamic else 0.0

    def object_contact(self, a, b):
        if self.has_cloth(a) and not self.has_cloth(b):
            return self.cloth_contact_force(self.rigid_links(b), a)
        if self.has_cloth(b) and not self.has_cloth(a):
            return self.cloth_contact_force(self.rigid_links(a), b)
        return self.contact_force(self.rigid_links(a), self.rigid_links(b))

    def active_attachment_pairs(self):
        """Return (cargo, base) pairs whose native attachment equalities are all enabled."""
        if not self._retention_constraints:
            return ()
        solver = self.rigid_solver
        active = solver.mj_data.eq_active if solver.use_mujoco_cpu else solver.mjw_data.eq_active.numpy()[0]
        return tuple(
            (cargo, base)
            for cargo, base, rows in self._retention_constraints
            if all(active[row] for row in rows)
        )

    def retained_body_pairs(self):
        """Return body pairs connected by active, full-frame site drives."""
        if not self._frame_drives:
            return ()
        actuator = self.model.mujoco
        control = self.control.mujoco.ctrl.numpy()
        targets = actuator.actuator_trnid.numpy()
        kinds = actuator.actuator_trntype.numpy()
        gear = actuator.actuator_gear.numpy()
        site_kind = int(self.rigid_solver.TrnType.SITE)
        bodies = self.model.shape_body.numpy()
        by_site = {}
        for drive in self._frame_drives:
            row = drive.row
            if kinds[row] != site_kind or control[row] == 0 or drive.stiffness <= 0 or drive.limit <= 0:
                continue
            site, reference = targets[row]
            if reference >= 0 and bodies[site] != bodies[reference]:
                by_site.setdefault((site, reference), []).append(gear[row])
        return tuple(
            (int(bodies[site]), int(bodies[reference]))
            for (site, reference), directions in by_site.items()
            if np.linalg.matrix_rank(directions) == 6
        )

    def bodies(self, name):
        if "/" in name and name in self.free_components:
            body, _ = self.free_components[name]
            return (body,)
        if isinstance(self, Physics):
            return self._bodies_by_name.get(name, ())
        return next((b for n, b, _, _ in self.objects if n == name), ())

    def rigid_links(self, name):
        if name in self.bindings:
            return self.bindings[name].bodies
        if isinstance(self, Physics):
            return self.bodies(name) or self._static_links_by_owner.get(name, ())
        return self.bodies(name) or tuple(
            i for i, frame in enumerate(self.static_frames, self.model.body_count) if frame.owner == name
        )

    def rigid_pose(self, frame, poses):
        if frame < self.model.body_count:
            return poses[frame]
        return np.asarray(self.static_frames[frame - self.model.body_count].pose)

    def move_static_frames(self, name, delta):
        self.static_frames = [
            replace(frame, pose=tuple(wp.transform_multiply(delta, transform(frame.pose))))
            if frame.owner == name
            else frame
            for frame in self.static_frames
        ]

    def rigid_velocity(self, frame, velocities):
        return velocities[frame] if frame < self.model.body_count else np.zeros(6)

    def rigid_masses(self, frames):
        masses = self.model.body_mass.numpy()
        return np.array(
            [
                masses[frame] if frame < len(masses) else self.static_frames[frame - len(masses)].mass
                for frame in frames
            ]
        )

    def rigid_contact_rows(self):
        first, second, force, normal = self.rigid_shape_contact_rows()
        return self.shape_frames[first], self.shape_frames[second], force, normal

    def rigid_shape_contact_rows(self):
        """Read solver contact shapes, forces and normals from one substep."""
        live = isinstance(self, Physics)
        if live and self._cpu_substep_live:
            solver = self.rigid_solver
            ncon = int(solver.mj_data.ncon)
            capacity = min(int(solver.get_max_contact_count()), int(self.contacts.rigid_contact_max))
            if ncon > capacity:
                raise RuntimeError(
                    f"CPU MuJoCo contact count ({ncon}) exceeds contact export capacity ({capacity})"
                )
            first, second, force, normal = solver.cpu_contact_rows()
            limit = int(self.contacts.rigid_contact_max)
            if len(first) > limit:
                raise RuntimeError(
                    f"CPU MuJoCo returned {len(first)} contact rows exceeding rigid_contact_max ({limit})"
                )
            return first, second, force, normal
        if live and self._shape_contact_rows is not None:
            return self._shape_contact_rows
        obs = self.rigid_observables
        if obs is None:
            # Static and particle-only models have no rigid solver contacts.
            shapes = np.empty(0, dtype=np.int32)
            vectors = np.empty((0, 3), dtype=np.float32)
            rows = (shapes, shapes, vectors, vectors)
            if live:
                self._shape_contact_rows = rows
            return rows
        if live and self.model.device.is_cuda and isinstance(obs.contacts.rigid_contact_count, wp.array):
            buf = obs.contacts
            if self._substep_contact_count_host is None:
                self._substep_contact_count_host = wp.empty(
                    1, dtype=buf.rigid_contact_count.dtype, device="cpu", pinned=True
                )
            stream = wp.get_stream(self.model.device)
            wp.copy(self._substep_contact_count_host, buf.rigid_contact_count, stream=stream)
            wp.synchronize_stream(stream)
            count = int(self._substep_contact_count_host.numpy()[0])
            max_rows = len(buf.rigid_contact_shape0)
            if count > max_rows:
                raise RuntimeError(
                    f"Rigid contact count ({count}) exceeds contact buffer capacity ({max_rows})"
                )
            if count <= 0:
                shapes = np.empty(0, dtype=np.int32)
                vectors = np.empty((0, 3), dtype=np.float32)
                rows = (shapes, shapes, vectors, vectors)
                self._shape_contact_rows = rows
                return rows
            if self._substep_contact_buffers is None or self._substep_contact_buffers[0] < count:
                cap = max(256, 1 << (count - 1).bit_length())
                self._substep_contact_buffers = (
                    cap,
                    wp.empty(cap, dtype=buf.rigid_contact_shape0.dtype, device="cpu", pinned=True),
                    wp.empty(cap, dtype=buf.rigid_contact_shape1.dtype, device="cpu", pinned=True),
                    wp.empty(cap, dtype=obs.contact_f.dtype, device="cpu", pinned=True),
                    wp.empty(cap, dtype=buf.rigid_contact_normal.dtype, device="cpu", pinned=True),
                )
            _, h_s0, h_s1, h_f, h_n = self._substep_contact_buffers
            wp.copy(h_s0, buf.rigid_contact_shape0, count=count, stream=stream)
            wp.copy(h_s1, buf.rigid_contact_shape1, count=count, stream=stream)
            wp.copy(h_f, obs.contact_f, count=count, stream=stream)
            wp.copy(h_n, buf.rigid_contact_normal, count=count, stream=stream)
            wp.synchronize_stream(stream)
            rows = (
                h_s0.numpy()[:count].copy(),
                h_s1.numpy()[:count].copy(),
                h_f.numpy()[:count, :3].copy(),
                h_n.numpy()[:count].copy(),
            )
            self._shape_contact_rows = rows
            return rows
        contacts = RigidContacts(obs.contacts)
        first, second = contacts.pair.T
        rows = (first, second, contacts.forces(obs), contacts.normal)
        if live:
            self._shape_contact_rows = rows
        return rows

    def fixed_contact_pairs(self, bodies, others, *, normal=False):
        """Aggregate shape contacts involving a named world frame."""
        result = np.zeros((len(bodies), len(others), 3), dtype=np.float32)
        if min((*bodies, *others), default=self.model.body_count) >= self.model.body_count:
            return result
        if (
            isinstance(self, Physics)
            and self.playback_forces is None
            and not self.proxy_vbd
            and self._forces is None
        ):
            if self.contact_sensor is None or self._sensed is None:
                return result
            sentinel = self._sensed
        else:
            forces = self.contact_forces()
            if forces is None:
                return result
            sentinel = forces
        frame_count = len(self.rigid_labels)
        cached = getattr(self, "_fixed_contact_cache", None)
        if cached is None or cached[0] is not sentinel:
            first, second, values, normals = self.rigid_contact_rows()
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths != 0)
            projected = np.sum(values * normals, axis=1)[:, None] * normals
            reduced = _reduce_fixed_contact_pairs(
                first, second, values, projected, self.model.body_count, frame_count
            )
            cached = self._fixed_contact_cache = (sentinel, reduced)
        unique_keys, pair_totals = cached[1]
        if len(unique_keys):
            for i, a in enumerate(bodies):
                for j, b in enumerate(others):
                    lo, hi = (a, b) if a < b else (b, a)
                    key = lo * frame_count + hi
                    pos = int(np.searchsorted(unique_keys, key))
                    if pos < len(unique_keys) and int(unique_keys[pos]) == key:
                        result[i, j] = (1 if a < b else -1) * pair_totals[pos, int(normal)]
        return result

    def fingers(self, arm):
        """Contact links declared on the arm or its attached parallel gripper."""
        if isinstance(self, Physics):
            cached = self._fingers_by_arm.get(arm)
            if cached is not None:
                return cached
        if fingers := self.bindings[arm].fingers:
            result = fingers
        else:
            gripper = next(p for p in self.task.robot.parts if p.kind == "gripper" and p.parent == arm)
            result = self.bindings[gripper.name].fingers
        if isinstance(self, Physics):
            self._fingers_by_arm[arm] = result
        return result

    def body_q(self) -> np.ndarray:
        if isinstance(self, Physics):
            return self.substep_body_q()
        return self.state_0.body_q.numpy()

    def body_qd(self) -> np.ndarray:
        if isinstance(self, Physics):
            return self.substep_body_qd()
        return self.state_0.body_qd.numpy()

    def root_pose(self, name):
        links = self.rigid_links(name)
        return self.rigid_pose(links[0], self.body_q()) if links else np.asarray(self.task.object(name).pose)

    def joint(self, name, joint):
        locked = get(self.task.object(name).locked_joint_positions, joint)
        if locked is not None:
            return locked
        placed = next(p for p in self.objects if p[0] == name)
        index = joint_index(self.model, placed[2], joint)
        if isinstance(self, Physics):
            if self._cpu_substep_live and self._substep_joint_q is None:
                return self.rigid_solver.cpu_scalar_joint(index, fallback=self.state_0.joint_q)
            return float(self.substep_joint_q()[int(self.q_start[index])])
        return float(self.state_0.joint_q.numpy()[int(self.q_start[index])])

    def joint_target(self, name, joint):
        """Read a scalar joint's applied drive position target at the current substep."""
        locked = get(self.task.object(name).locked_joint_positions, joint)
        if locked is not None:
            return float(locked)
        joints = next(joints for subject, _, joints, _ in self.objects if subject == name)
        index = joint_index(self.model, joints, joint)
        coordinate = int(self.q_start[index])
        if int(self.q_start[index + 1]) - coordinate != 1:
            raise ValueError(f"{name}/{joint} is not a scalar joint")
        if isinstance(self, Physics) and self._cpu_substep_live:
            return float(self._target[coordinate])
        return float(self.control.joint_target_q[coordinate : coordinate + 1].numpy()[0])

    def object_joints(self, name):
        """Limits and coordinate indices of an object's independent, bounded scalar joints."""
        joints = next((joints for key, _, joints, _ in self.objects if key == name), ())
        if not joints:
            return ()
        model = self.model
        kinds, dofs = model.joint_type.numpy(), model.joint_qd_start.numpy()
        articulations, mimics = model.joint_articulation.numpy(), model.joint_mimic_joint.numpy()
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        return tuple(
            (model.joint_label[j].rsplit("/", 1)[-1], int(self.q_start[j]), kinds[j], lo, hi)
            for j in joints
            if articulations[j] >= 0
            and mimics[j] < 0
            and kinds[j] in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)
            for lo, hi in [(float(lower[dofs[j]]), float(upper[dofs[j]]))]
            if -newton.MAXVAL < lo < hi < newton.MAXVAL
        )

    def set_object_joint(self, name, joint, position):
        """Place one bounded joint and its descendants at a new position."""
        limit = next((row for row in self.object_joints(name) if row[0] == joint), None)
        if limit is None:
            raise ValueError(f"{name}/{joint} has no movable joint with finite limits")
        _, q, _, lower, upper = limit
        if not lower <= position <= upper:
            raise ValueError(f"{name}/{joint} position must be within [{lower:g}, {upper:g}]")
        model, state = self.model, self.state_0
        joints = next(joints for key, _, joints, _ in self.objects if key == name)
        index = joint_index(model, joints, joint)
        dof = int(model.joint_qd_start.numpy()[index])
        state.joint_q[q : q + 1].fill_(position)
        state.joint_qd[dof : dof + 1].zero_()
        affected = np.zeros(model.joint_count, dtype=bool)
        affected[index] = True
        for child, parent in enumerate(model.joint_ancestor.numpy()[index + 1 :], start=index + 1):
            if parent >= 0:
                affected[child] = affected[parent]
        newton.eval_fk(
            model, state.joint_q, state.joint_qd, state, joint_mask=wp.array(affected, device=model.device)
        )
        self._sensed = None
        self._cloth_forces = None
        self._invalidate_substep_cache()

    def particles(self, name):
        span, volume = get(self.particle_groups, name)
        return self.state_0.particle_q[span], self.state_0.particle_qd[span], volume

    def fluid_collider_reactions(self):
        """Return body labels, contact points (m), vertical forces (N), and voxel size (m)."""
        if not self.particle_groups or not self.solver.entry_output_state_valid():
            return None
        fluid = self.solver.solver("fluid")
        impulses, points, colliders = (
            array.numpy() for array in fluid.collect_collider_impulses(self.solver.entry_state("fluid"))
        )
        body_for = fluid.collider_body_index.numpy()
        valid = (colliders >= 0) & (colliders < len(body_for)) & (impulses[:, 2] != 0)
        bodies = body_for[colliders[valid]]
        on_body = bodies >= 0
        points = points[valid][on_body]
        if not len(points):
            return None
        labels = self.solver.view("fluid").body_label
        dt = self.physics_dt * (self.mpm_stride or 1)
        return (
            tuple(labels[body] for body in bodies[on_body]),
            points,
            impulses[valid][on_body, 2] / dt,
            float(fluid.voxel_size),
        )

    def liquid_activity(self, name):
        """Return the active mask in the liquid's authored particle order."""
        span, _ = get(self.particle_groups, name)
        flag = int(newton.ParticleFlags.ACTIVE)
        return (self.model.particle_flags[span].numpy() & flag) != 0

    def restore_liquid(self, name, *, positions=None, active=None):
        """Restore world-space positions and activity before continuing a scene from reset."""
        span, _ = get(self.particle_groups, name)
        position, velocity, _ = self.particles(name)
        if positions is not None:
            points = np.asarray(positions)
            if points.shape != (len(position), 3) or points.dtype.kind not in "iuf":
                raise ValueError(f"{name}: expected {len(position)} XYZ positions.")
            with np.errstate(over="ignore"):
                points = points.astype(np.float32)
            if not np.isfinite(points).all():
                raise ValueError(f"{name}: particle positions must be finite float32 values.")
        if active is not None:
            mask = np.asarray(active)
            if mask.shape != (len(position),) or mask.dtype.kind != "b":
                raise ValueError(f"{name}: expected {len(position)} boolean activity values.")
        if positions is not None:
            position.assign(points)
            velocity.zero_()
        if active is not None:
            flags = self.model.particle_flags[span].numpy()
            self._liquid_reset_flags.setdefault(name, flags.copy())
            flag = np.asarray(int(newton.ParticleFlags.ACTIVE), dtype=flags.dtype)
            values = np.where(mask, flags | flag, flags & ~flag)
            self._set_liquid_flags(span, values)
        self._sensed = None
        self._cloth_forces = None
        self._invalidate_substep_cache()

    def _set_liquid_flags(self, span, values):
        self.model.particle_flags[span].assign(values)
        fluid = self.solver.solver("fluid")
        offset = self.model.particle_count - fluid.model.particle_count
        fluid.model.particle_flags[span.start - offset : span.stop - offset].assign(values)
        fluid.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)

    def cloth(self, name):
        """Read only this cloth's live nodes, in authored order, when a consumer asks."""
        span, rest, triangles = get(self.cloths, name)
        return self.state_0.particle_q[span], self.state_0.particle_qd[span], rest, triangles

    def enable_cloth_grab(self):
        """Allocate the interactive grab inputs and include them in the next capture."""
        if self.cloths and self._cloth_grab is None:
            device = self.model.device
            # Backward Euler coefficients for a critically damped spring per unit mass.
            stiffness = 1.0 / (CLOTH_PULL_RESPONSE + self.physics_dt) ** 2
            self._cloth_grab = (
                wp.zeros(self.cloths[-1][1][0].stop, dtype=wp.vec4, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                stiffness,
                (2.0 * CLOTH_PULL_RESPONSE + self.physics_dt) * stiffness,
            )
            self.graph = None
            self._capture_after_frame = self.frame + 1

    def grab_cloth(self, name, face, barycentric, position):
        """Attach a spring to the cloth around the selected surface point."""
        self.release_cloth()
        span, rest, triangles = get(self.cloths, name)
        local = triangles[face]
        # Rest distances keep folded layers outside the grabbed patch.
        delta = rest - barycentric @ rest[local]
        weights = np.maximum(0.0, 1.0 - np.sum(delta * delta, axis=1) / CLOTH_PULL_RADIUS**2)
        weights[local] = np.maximum(weights[local], barycentric)
        weights *= (self.model.particle_inv_mass[span].numpy() > 0) & (
            (self.model.particle_flags[span].numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
        )
        if not weights.any():
            return False
        points = self.state_0.particle_q[span].numpy()
        self._cloth_grab[0][span].assign(np.column_stack((points - position, weights)).astype(np.float32))
        self.move_cloth_grab(position)
        return True

    def move_cloth_grab(self, position):
        self._cloth_grab[1].fill_(wp.vec3(*position))

    def release_cloth(self):
        if self._cloth_grab is not None:
            self._cloth_grab[0].zero_()

    def render_body_q(self):
        return self.render_body_transforms().numpy()

    def render_body_transforms(self):
        """Wheel display FK uses separate coordinates; wheel animation never enters physics."""
        if self.display_state is None:
            return self.state_0.body_q
        # Warp's numpy() aliases CPU storage. Never edit the solver's joint coordinates for display.
        q = self.state_0.joint_q.numpy().copy()
        if self._wheel_roll is not None:
            q[list(self.wheel_coords[1])] = self.wheel_angles.numpy()
        else:
            velocity = self.base_velocity()
            for i, (centre, heading, sign, radius) in enumerate(self.wheel_geometry):
                x, y = centre
                vx, vy = velocity[:2] + velocity[2] * np.array([-y, x])
                speed = np.hypot(vx, vy)
                if self.frame != self._wheel_frame:
                    self.wheel_angles[i] += (
                        speed * (self.frame - self._wheel_frame) * self.control_dt / radius
                    )
                angle = np.arctan2(vy, vx) - heading
                q[self.wheel_coords[0][i]] = (
                    np.arctan2(np.sin(angle), np.cos(angle)) / sign if speed > 1e-6 else 0.0
                )
                q[self.wheel_coords[1][i]] = self.wheel_angles[i]
            self._wheel_frame = self.frame
        self.display_state.joint_q.assign(q)
        newton.eval_fk(self.model, self.display_state.joint_q, self.state_0.joint_qd, self.display_state)
        return self.display_state.body_q


def _sum_vectors_by_key(keys, vec):
    """Sum float64 row vectors per unique integer key via exact Shewchuk summation."""
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_vec = vec[order]
    starts = np.empty(len(sorted_keys), dtype=bool)
    starts[0] = True
    starts[1:] = sorted_keys[1:] != sorted_keys[:-1]
    idx = np.flatnonzero(starts)
    unique_keys = sorted_keys[idx]
    ends = np.empty_like(idx)
    ends[:-1] = idx[1:]
    ends[-1] = len(sorted_keys)
    cols = sorted_vec.shape[1]
    summed = np.empty((len(unique_keys), cols), dtype=np.float64)
    single = (ends - idx) == 1
    if single.any():
        summed[single] = sorted_vec[idx[single]]
    multi = np.flatnonzero(~single)
    if multi.size:
        columns = [sorted_vec[:, c].tolist() for c in range(cols)]
        fsum = math.fsum
        for g in multi.tolist():
            start = int(idx[g])
            end = int(ends[g])
            for c in range(cols):
                summed[g, c] = fsum(columns[c][start:end])
    return unique_keys, summed


def _reduce_body_pair_forces(b0, b1, force, body_count):
    """Sum directed body-pair contact forces with order-independent exact Shewchuk summation.

    Computes the exact sum of each pair's x/y/z float64 contributions via ``math.fsum``
    before casting to float32, guaranteeing bit-identical results under any permutation
    of incoming contact rows across direct queries, materialized matrices, recording,
    and replay.
    """
    valid = (b0 >= 0) & (b1 >= 0)
    if not valid.any():
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float32)
    b0, b1, force = b0[valid], b1[valid], force[valid]
    count = len(b0)
    src = np.empty(2 * count, dtype=np.int64)
    dst = np.empty(2 * count, dtype=np.int64)
    vec = np.empty((2 * count, 3), dtype=np.float64)
    force64 = np.asarray(force, dtype=np.float64)
    src[0::2], dst[0::2], vec[0::2] = b0, b1, force64
    src[1::2], dst[1::2], vec[1::2] = b1, b0, -force64
    keys = src * body_count + dst
    unique_keys, summed = _sum_vectors_by_key(keys, vec)
    return unique_keys, summed.astype(np.float32)


def _reduce_fixed_contact_pairs(first, second, values, projected, body_count, frame_count):
    """Sum total and normal contact forces for named static-frame pairs via exact summation."""
    if not len(first):
        return np.empty(0, dtype=np.int64), np.empty((0, 2, 3), dtype=np.float32)
    valid = (np.minimum(first, second) >= 0) & (np.maximum(first, second) >= body_count)
    if not valid.any():
        return np.empty(0, dtype=np.int64), np.empty((0, 2, 3), dtype=np.float32)
    a = np.asarray(first[valid], dtype=np.int64)
    b = np.asarray(second[valid], dtype=np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    signs = np.where(a < b, 1.0, -1.0)[:, None]
    vec = np.empty((len(a), 6), dtype=np.float64)
    vec[:, :3] = signs * np.asarray(values[valid], dtype=np.float64)
    vec[:, 3:] = signs * np.asarray(projected[valid], dtype=np.float64)
    unique_keys, summed = _sum_vectors_by_key(lo * frame_count + hi, vec)
    return unique_keys, summed.reshape(-1, 2, 3).astype(np.float32)


def _materialize_pair_forces(unique_keys, pair_forces, body_count):
    """Expand reduced directed body-pair sums into a ``[body, counterpart, xyz]`` matrix."""
    forces = np.zeros((body_count, body_count, 3), dtype=np.float32)
    if len(unique_keys):
        rows, cols = divmod(unique_keys, body_count)
        forces[rows, cols] = pair_forces
    return forces


def _query_pair_norms(unique_keys, magnitudes, body_count, dynamic_a, dynamic_b):
    """Match ``max([0.0, np.linalg.norm(forces[np.ix_(x, y)], axis=-1).max()])`` over both directions.

    Compatibility note: the outer ``max(0.0, ...)`` mirrors the historical materialized
    matrix path in ``Physics.contact_force``, which converts a NaN pair norm (an invalid
    measurement) into ``0.0`` rather than propagating NaN.
    """
    if not len(unique_keys):
        return 0.0
    a_arr = np.asarray(dynamic_a, dtype=np.int64)
    b_arr = np.asarray(dynamic_b, dtype=np.int64)
    ab_keys = (a_arr[:, None] * body_count + b_arr[None, :]).ravel()
    ba_keys = (b_arr[:, None] * body_count + a_arr[None, :]).ravel()
    peaks = []
    for query in (ab_keys, ba_keys):
        pos = np.searchsorted(unique_keys, query)
        in_bounds = pos < len(unique_keys)
        matched = np.zeros(len(query), dtype=bool)
        matched[in_bounds] = unique_keys[pos[in_bounds]] == query[in_bounds]
        peaks.append(magnitudes[pos[matched]].max() if matched.any() else np.float32(0.0))
    return max(0.0, float(max(peaks[0], peaks[1])))
