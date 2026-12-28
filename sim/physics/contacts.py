"""Read rigid contact records in Newton shape order or native MuJoCo geom order."""

from dataclasses import dataclass
from functools import cached_property

import mujoco
import newton
import numpy as np
import warp as wp

from sim.utils.geometry import transform_points


@dataclass(frozen=True)
class Link:
    entity: str
    link: str


class RigidContacts:
    """Read Newton contact buffers, including solver buffers converted to Newton rows."""

    def __init__(self, buffer):
        self.buffer = buffer
        self.count = int(buffer.rigid_contact_count.numpy()[0])

    @cached_property
    def pair(self):
        if self.count <= 0:
            return np.empty((0, 2), dtype=np.int32)
        return np.column_stack(
            (
                _read_prefix(self.buffer.rigid_contact_shape0, self.count),
                _read_prefix(self.buffer.rigid_contact_shape1, self.count),
            )
        )

    @cached_property
    def normal(self):
        if self.count <= 0:
            return np.empty((0, 3), dtype=np.float32)
        return _read_prefix(self.buffer.rigid_contact_normal, self.count)

    def forces(self, observables):
        if self.count <= 0:
            return np.empty((0, 3), dtype=np.float32)
        return _read_prefix(observables.contact_f, self.count)[:, :3]

    def points(self, poses, bodies, rows, *, dtype=None):
        """Return the two world-space contact points in each selected row."""
        if self.count <= 0:
            empty = np.empty((0, 3), dtype=dtype or np.float32)
            return empty, empty.copy()
        return tuple(
            _world_points(_read_prefix(field, self.count)[rows], poses, owners, dtype)
            for field, owners in zip(
                (self.buffer.rigid_contact_point0, self.buffer.rigid_contact_point1),
                bodies.T,
                strict=True,
            )
        )

    def distances(self, poses, bodies, rows, *, margins=False, shape_margins=None):
        """Project separation on the normal, with the requested collision skin policy."""
        first, second = self.points(poses, bodies, rows)
        delta = second - first
        normal = self.normal[rows]
        if margins:
            skin = (
                _read_prefix(self.buffer.rigid_contact_margin0, self.count)[rows]
                + _read_prefix(self.buffer.rigid_contact_margin1, self.count)[rows]
            )
            return np.einsum("ij,ij->i", delta, normal) - skin
        gaps = np.sum(delta * normal, axis=1)
        if shape_margins is not None:
            a, b = self.pair[rows].T
            gaps -= _read_prefix(self.buffer.rigid_contact_margin0, self.count)[rows] - shape_margins[a]
            gaps -= _read_prefix(self.buffer.rigid_contact_margin1, self.count)[rows] - shape_margins[b]
        return gaps

    @property
    def distinct(self):
        """Mask empty slots and equal-shape rows for a pairwise collision query."""
        return np.all(self.pair >= 0, axis=1) & (self.pair[:, 0] != self.pair[:, 1])


class NativeContacts:
    """Read native solver contacts before Newton's force-observable conversion."""

    def __init__(self, solver):
        self.solver = solver
        self.cpu = solver.use_mujoco_cpu
        self.data = solver.mj_data if self.cpu else solver.mjw_data
        self.count = int(self.data.ncon if self.cpu else self.data.nacon.numpy()[0])

    @property
    def geoms(self):
        return self._rows("geom")

    @property
    def normal(self):
        frame = self._rows("frame")
        return frame[:, :3] if self.cpu else frame[:, 0]

    @property
    def distance(self):
        return self._rows("dist")

    @property
    def points(self):
        return self._rows("pos")

    @property
    def active(self):
        addresses = self._rows("efc_address")
        return (addresses if self.cpu else addresses[:, 0]) >= 0

    def shape_rows(self):
        """Map native geoms to Newton shapes, excluding invalid geom indices."""
        mapping = geom_shapes(self.solver)
        geoms = self.geoms
        valid = np.all((geoms >= 0) & (geoms < len(mapping)), axis=1)
        return mapping[geoms[valid]], valid

    def _rows(self, field):
        data = getattr(self.data.contact, field)
        return (np.asarray(data) if self.cpu else data.numpy())[: self.count]


def active_weld_pairs(model, *, bodies_only=False):
    """Read enabled equality weld endpoints from the runtime or recorded model."""
    if model.equality_constraint_enabled is None:
        return np.empty((0, 2), dtype=int)
    mask = model.equality_constraint_enabled.numpy().astype(bool) & (
        model.equality_constraint_type.numpy() == mujoco.mjtEq.mjEQ_WELD
    )
    if bodies_only:
        mask &= model.equality_constraint_objtype.numpy() == mujoco.mjtObj.mjOBJ_BODY
    return np.column_stack(
        (model.equality_constraint_body1.numpy()[mask], model.equality_constraint_body2.numpy()[mask])
    )


def object_collision_shapes(env, owner, paths=()):
    """Resolve an instance's collision shape IDs, optionally by exact paths relative to its root."""
    physics = env.physics
    owned = next((shapes for name, _, _, shapes in physics.objects if name == owner), ())
    flags = physics.model.shape_flags.numpy()
    collidable = tuple(shape for shape in owned if flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES)
    if not collidable:
        raise ValueError(f"{owner!r} has no collision shapes")
    if not paths:
        return collidable
    prefix = f"/{owner}/"
    labels = physics.model.shape_label
    by_path = {
        labels[shape].removeprefix(prefix): shape for shape in collidable if labels[shape].startswith(prefix)
    }
    if missing := set(paths).difference(by_path):
        raise ValueError(f"Unknown collision shapes for {owner!r}: {', '.join(sorted(missing))}")
    return tuple(by_path[path] for path in paths)


def contact_records(env):
    """Complete contact records with first/second body IDs, normal force and friction."""
    return _contact_records(env.rigid_contact_arrays())


def shape_contact_records(env):
    """Read current-substep shape IDs and signed normal and friction forces in newtons."""
    return _contact_records(env.physics.rigid_shape_contact_rows())


def robot_collision_shapes(env):
    """Return collision shape IDs for all robot links, including the chassis."""
    physics = env.physics
    collidable = (physics.model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    return np.flatnonzero(collidable & np.isin(physics.shape_frames, physics.robot_bodies))


def finger_collision_shapes(env, arm):
    """Return the enabled collision shape IDs for each declared finger in gripper order."""
    model = env.physics.model
    owners, flags = model.shape_body.numpy(), model.shape_flags.numpy()
    collidable = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    return tuple(
        np.flatnonzero(collidable & (owners == env.link_body(arm, finger))) for finger in env.fingers(arm)
    )


def geom_shapes(solver):
    """Map native MuJoCo geom indices in the first world to Newton shape indices."""
    return solver.mjc_geom_to_newton_shape.numpy()[0]


def live_contacts(physics, *, rigid_entry=False):
    """Select the active rigid solver's contact source."""
    solver = physics.rigid_solver
    if getattr(solver, "_use_mujoco_contacts", False):
        return NativeContacts(solver)
    contacts = (
        physics.solver.entry_contacts("rigid", physics.contacts)
        if rigid_entry and physics.coupled
        else physics.contacts
    )
    return RigidContacts(contacts) if contacts is not None else None


def contact_edges(solver, geom_groups, device_groups, edges, device_edges, up):
    """Read active native contacts as touch and support bits without downloading GPU rows."""
    if solver.use_mujoco_cpu:
        contacts = NativeContacts(solver)
        active = contacts.active
        pairs = geom_groups[contacts.geoms[active]]
        vertical = contacts.normal[active] @ up
        result = np.zeros_like(edges)
        np.bitwise_or.at(result, (pairs[:, 0], pairs[:, 1]), 1 + 2 * (vertical > 0.1))
        np.bitwise_or.at(result, (pairs[:, 1], pairs[:, 0]), 1 + 2 * (vertical < -0.1))
    else:
        data = solver.mjw_data
        device_edges.zero_()
        wp.launch(
            _contact_edges,
            data.naconmax,
            [
                data.nacon,
                data.contact.geom,
                data.contact.frame,
                data.contact.efc_address,
                device_groups,
                wp.vec3(*up),
                device_edges,
            ],
            device=solver.model.device,
        )
        result = device_edges.numpy()
    np.fill_diagonal(result, 0)
    return result


def entity_bodies(env, subject):
    """Newton body indices for an object or an individual articulated link."""
    if isinstance(subject, Link):
        return [env.link_body(subject.entity, subject.link)]
    return list(env.rigid_links(subject))


def rigid_contact_midpoints(env, rows):
    """World midpoints for the selected contact records, in row order."""
    if not len(rows):
        return np.empty((0, 3), dtype=np.float32)
    first, second, _, _ = env.rigid_contact_arrays()
    frames = np.column_stack((first[rows], second[rows]))
    frames[frames >= env.physics.model.body_count] = -1
    contacts = RigidContacts(env.physics.rigid_observables.contacts)
    a, b = contacts.points(env.body_q, frames, rows, dtype=np.float64)
    return ((a + b) * 0.5).astype(np.float32)


def normal_contact_force(env, subject, support):
    """Net normal contact force in newtons for a rigid link or static collision shape."""
    if isinstance(support, str) and not entity_bodies(env, support):
        return static_shape_normal_force(env, subject, support)
    return normal_contact_vectors(env, subject, support).reshape(-1, 3).sum(axis=0)


def static_shape_normal_force(env, subject, support):
    """Measure normal loads against named collision shapes that belong directly to the world."""
    physics = env.physics
    owned = next(shapes for name, _, _, shapes in physics.objects if name == support)
    bodies = entity_bodies(env, subject)
    if not bodies or not owned:
        raise ValueError(f"Contact force for {subject} and {support} requires physical shapes")
    observables = physics.rigid_observables
    contacts = RigidContacts(observables.contacts)
    first, second = contacts.pair.T
    front = np.isin(physics.shape_frames[first], bodies) & np.isin(second, owned)
    back = np.isin(physics.shape_frames[second], bodies) & np.isin(first, owned)
    selected = front | back
    normals = contacts.normal[selected]
    forces = contacts.forces(observables)[selected]
    units = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    components = (forces * units).sum(axis=1)[:, None] * units
    return (components * np.where(front[selected], 1, -1)[:, None]).sum(axis=0)


def normal_contact_vectors(env, subject, others):
    """Signed normal-only force in newtons for each subject/counterpart body pair."""
    bodies = entity_bodies(env, subject)
    filters = others if isinstance(others, (list, tuple)) else (others,)
    counterparts = sorted({body for entity in filters for body in entity_bodies(env, entity)})
    if not bodies or not counterparts:
        raise ValueError(f"Contact force for {subject} and {others} requires physical bodies")
    return env.normal_contact_pairs(bodies, counterparts)


def supported_by_upward_load(env, subject, support, minimum_force, through=()):
    """Trace upward normal loads to the named support, directly or through placed objects."""
    candidates = (support, *through)
    pending, visited = [subject], {subject}
    for item in pending:
        for candidate in candidates:
            if candidate in visited or normal_contact_force(env, item, candidate)[2] <= minimum_force:
                continue
            if candidate == support:
                return True
            visited.add(candidate)
            pending.append(candidate)
    return False


def has_substep_upward_load(env, subject, support, minimum_n):
    """Check upward support force above the specified newton threshold at this substep."""
    bodies = entity_bodies(env, subject)
    supports = entity_bodies(env, support)
    if isinstance(support, str) and not supports:
        # World-attached shapes have no separate body ID. Preserve the support's identity.
        shapes = next((ids for name, _, _, ids in env.physics.objects if name == support), ())
        if not shapes or not bodies:
            raise ValueError(f"Contact force for {subject} and {support} requires physical shapes")
        subject_shapes = np.flatnonzero(np.isin(env.physics.shape_frames, bodies))
        forces = substep_shape_upward_normal_forces(env, (subject_shapes,), (shapes,))
    else:
        forces = substep_upward_normal_forces(env, (bodies,), (supports,))
    return forces[0, 0] > minimum_n


def substep_upward_normal_forces(env, subjects, supports):
    """Signed vertical normal load for each subject/support pair in the current physics substep."""
    return _upward_normal_forces(env.physics.rigid_contact_rows(), subjects, supports)


def substep_shape_upward_normal_forces(env, subjects, supports):
    """Signed vertical normal load in newtons for each pair of collision shape groups."""
    first, second, force, normal = env.physics.rigid_shape_contact_rows()
    valid = (first >= 0) & (second >= 0) & (first != second)
    return _upward_normal_forces(
        (first[valid], second[valid], force[valid], normal[valid]), subjects, supports
    )


def contact_points(env, subject, counterpart):
    """Per-contact normal-force magnitudes and world positions for an object pair."""
    first, second, normal, _ = contact_records(env)
    subject_bodies = entity_bodies(env, subject)
    counterpart_bodies = entity_bodies(env, counterpart)
    selected = (np.isin(first, subject_bodies) & np.isin(second, counterpart_bodies)) | (
        np.isin(first, counterpart_bodies) & np.isin(second, subject_bodies)
    )
    rows = np.flatnonzero(selected)
    return np.linalg.norm(normal[rows], axis=1), rigid_contact_midpoints(env, rows)


def object_contact_force(env, subject, target):
    return env.object_contact(subject, target)


def total_normal_contact_force(env, subject):
    """Net normal contact force including unfiltered counterparts."""
    return env.total_normal_contact_force(entity_bodies(env, subject))


def gripper_clamped(env, arm, subject, finger_forces, threshold_n):
    """Check whether two fingers or one finger and the tool body exceed the force threshold in N."""
    loaded = sum(force > threshold_n for force in finger_forces)
    if loaded != 1:
        return loaded >= 2
    tool = env.link_body(arm, env.part(arm).eef)
    return env.contact_force((tool,), entity_bodies(env, subject)) > threshold_n


def joint_finger_forces(env, arm, child):
    """Yield each finger's contact force (N) on the joint's child body."""
    return (env.contact_force((env.link_body(arm, finger),), (child,)) for finger in env.fingers(arm))


def _contact_records(rows):
    first, second, force, normal = rows
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length != 0)
    normal_force = (force * normal).sum(axis=1)[:, None] * normal
    return first, second, normal_force, force - normal_force


def _upward_normal_forces(rows, subjects, supports):
    first, second, force, normal = rows
    n_subj, n_supp = len(subjects), len(supports)
    result = np.zeros((n_subj, n_supp), dtype=force.dtype)
    if not len(first) or not n_subj or not n_supp:
        return result
    subj_ids, subj_grps, subj_disjoint = _compile_groups(subjects)
    supp_ids, supp_grps, supp_disjoint = _compile_groups(supports)
    if not len(subj_ids) or not len(supp_ids):
        return result
    if subj_disjoint and supp_disjoint:
        f_s = _lookup_disjoint(first, subj_ids, subj_grps)
        s_s = _lookup_disjoint(second, subj_ids, subj_grps)
        f_t = _lookup_disjoint(first, supp_ids, supp_grps)
        s_t = _lookup_disjoint(second, supp_ids, supp_grps)
        fwd = (f_s >= 0) & (s_t >= 0)
        rev = (s_s >= 0) & (f_t >= 0)
        active = fwd | rev
        if not active.any():
            return result
        f_act, n_act = force[active], normal[active]
        length_squared = np.square(n_act).sum(axis=1)
        projection = (f_act * n_act).sum(axis=1) * n_act[:, 2]
        vertical = np.divide(
            projection, length_squared, out=np.zeros_like(projection), where=length_squared != 0
        )
        fwd_sub = fwd[active]
        rev_sub = rev[active]
        if fwd_sub.any():
            keys = f_s[active][fwd_sub].astype(np.int64) * n_supp + s_t[active][fwd_sub]
            _reduce_pair_sums(keys, vertical[fwd_sub], result, n_supp, +1)
        if rev_sub.any():
            keys = s_s[active][rev_sub].astype(np.int64) * n_supp + f_t[active][rev_sub]
            _reduce_pair_sums(keys, vertical[rev_sub], result, n_supp, -1)
        return result
    # Overlapping groups: filter to active contacts first, then run exact ordered reductions.
    u_subj = np.unique(subj_ids)
    u_supp = np.unique(supp_ids)
    active = (np.isin(first, u_subj) & np.isin(second, u_supp)) | (
        np.isin(second, u_subj) & np.isin(first, u_supp)
    )
    if not active.any():
        return result
    f_a, s_a = first[active], second[active]
    f_act, n_act = force[active], normal[active]
    length_squared = np.square(n_act).sum(axis=1)
    projection = (f_act * n_act).sum(axis=1) * n_act[:, 2]
    vertical = np.divide(projection, length_squared, out=np.zeros_like(projection), where=length_squared != 0)
    owners = tuple((np.isin(f_a, bodies), np.isin(s_a, bodies)) for bodies in subjects)
    targets = tuple((np.isin(f_a, bodies), np.isin(s_a, bodies)) for bodies in supports)
    for i, (front, back) in enumerate(owners):
        for j, (t_front, t_back) in enumerate(targets):
            result[i, j] = vertical[front & t_back].sum() - vertical[back & t_front].sum()
    return result


def _compile_groups(groups):
    ids_list, grp_list = [], []
    for idx, group in enumerate(groups):
        if len(group):
            uniq = np.unique(np.asarray(group, dtype=np.int64))
            ids_list.append(uniq)
            grp_list.append(np.full(len(uniq), idx, dtype=np.int32))
    if not ids_list:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), True
    all_ids = np.concatenate(ids_list)
    all_grps = np.concatenate(grp_list)
    order = np.argsort(all_ids, kind="stable")
    sorted_ids = all_ids[order]
    sorted_grps = all_grps[order]
    disjoint = bool(len(sorted_ids) <= 1 or np.all(sorted_ids[1:] != sorted_ids[:-1]))
    return sorted_ids, sorted_grps, disjoint


def _lookup_disjoint(values, sorted_ids, sorted_grps):
    out = np.full(len(values), -1, dtype=np.int32)
    if not len(sorted_ids) or not len(values):
        return out
    pos = np.searchsorted(sorted_ids, values)
    in_bounds = pos < len(sorted_ids)
    matched = np.zeros(len(values), dtype=bool)
    matched[in_bounds] = sorted_ids[pos[in_bounds]] == values[in_bounds]
    out[matched] = sorted_grps[pos[matched]]
    return out


def _reduce_pair_sums(keys, values, result, ncols, sign):
    if not len(keys):
        return
    order = np.argsort(keys, kind="stable")
    skeys = keys[order]
    svals = values[order]
    starts = np.flatnonzero(np.concatenate(([True], skeys[1:] != skeys[:-1])))
    ends = np.concatenate((starts[1:], [len(skeys)]))
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        row, col = divmod(int(skeys[start]), ncols)
        total = svals[start:end].sum()
        if sign > 0:
            result[row, col] = total
        else:
            result[row, col] -= total


def _world_points(local, poses, bodies, dtype):
    points = local.astype(dtype or local.dtype, copy=True)
    for body in np.unique(bodies[bodies >= 0]):
        selected = bodies == body
        points[selected] = transform_points(poses[body], local[selected])
    return points


@wp.kernel
def _contact_edges(
    count: wp.array[int],
    geoms: wp.array[wp.vec2i],
    frames: wp.array[wp.mat33],
    addresses: wp.array2d[int],
    geom_groups: wp.array[int],
    up: wp.vec3,
    edges: wp.array2d[int],
):
    i = wp.tid()
    if i >= count[0] or addresses[i, 0] < 0:
        return
    pair = geoms[i]
    if pair[0] < 0 or pair[1] < 0:
        return
    first, second = geom_groups[pair[0]], geom_groups[pair[1]]
    if first != second:
        vertical = wp.dot(frames[i][0], up)
        wp.atomic_or(edges, first, second, 1 + 2 * int(vertical > 0.1))
        wp.atomic_or(edges, second, first, 1 + 2 * int(vertical < -0.1))


def _read_prefix(array, count):
    if isinstance(array, wp.array):
        return array[:count].numpy()
    return array.numpy()[:count]
