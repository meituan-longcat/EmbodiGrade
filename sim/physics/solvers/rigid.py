"""Rigid-body solver (MuJoCo / Steel) construction and switchable weld constraint utilities.

Builds the solver chosen by task.solver for robots and rigid objects. Welds are declared at model build
and switched on or off at run time (add_weld / set_equalities).
"""

from contextlib import contextmanager
from copy import copy
from threading import RLock

import mujoco
import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from newton._src.solvers.mujoco.constants import SOLREF_MODE_MJCF_DEFAULT
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

RIGID_SOLVERS = ("mujoco", "steel")
MUJOCO_SOLVERS = ("cg", "newton", "pgs")
LINE_SEARCH_ITERATIONS, FRICTION_IMPEDANCE_RATIO = 50, 10.0  # count / ratio: MuJoCo default search budget.
NATIVE_CPU_MIN_DOFS = 0
NATIVE_CPU_HOST_MIN_DOFS = 234
NATIVE_CPU_WORKERS = 16
_CPU_CONTROL_LOCK = RLock()


class ImplicitFrameDrives:
    """Compute bounded actuator forces using the transmission Jacobian and the factored mass matrix."""

    def __init__(self, physics, drives):
        solver = physics.rigid_solver
        direct = solver.mjc_actuator_ctrl_source.numpy() == int(solver.CtrlSource.CTRL_DIRECT)
        indices = solver.mjc_actuator_to_newton_actuator_idx.numpy()
        native_rows = dict(zip(indices[direct], np.flatnonzero(direct), strict=True))
        self.rows = np.array([native_rows[drive.row] for drive in drives])
        self.switches = [drive.row for drive in drives]
        self.control = physics.control.mujoco.ctrl
        self.dt = physics.physics_dt
        self.stiffness = np.asarray([d.stiffness for d in drives])
        self.damping = np.asarray([d.damping for d in drives])
        self.limit = np.asarray([d.limit for d in drives])
        self.target = np.asarray([d.target for d in drives])
        self.gain = self.damping + self.dt * self.stiffness
        self.native = solver.use_mujoco_cpu
        if not self.native:
            self.rhs = wp.empty_like(solver.mjw_data.qvel)
            self.solution = wp.empty_like(self.rhs)

    def __call__(self, model, data):
        requested = self.control.numpy()[self.switches] != 0
        if not requested.any():
            return
        enabled = requested & (self.gain > 0)
        rows = self.rows[enabled]
        command = data.ctrl if self.native else data.ctrl.numpy()[0]
        command[self.rows] = 0
        if len(rows):
            if not self.native:
                data.ctrl.assign(command[None, :])
            command[rows] = self._force(model, data, rows, enabled)
        if not self.native:
            data.ctrl.assign(command[None, :])

    def _force(self, model, data, rows, enabled):
        if self.native:
            offsets, counts = data.moment_rowadr[rows], data.moment_rownnz[rows]
            columns, values = data.moment_colind, data.actuator_moment
            length, speed = data.actuator_length[rows], data.actuator_velocity[rows]
            mujoco.mj_fwdActuation(model, data)
            mujoco.mj_fwdAcceleration(model, data)
            smooth_force = data.qfrc_smooth
        else:
            offsets, counts = data.moment_rowadr.numpy()[0, rows], data.moment_rownnz.numpy()[0, rows]
            columns, values = data.moment_colind.numpy()[0], data.actuator_moment.numpy()[0]
            length, speed = data.actuator_length.numpy()[0, rows], data.actuator_velocity.numpy()[0, rows]
            # Warp refreshes M before the control callback without factoring it.
            mjw.factor_m(model, data)
            mjw.fwd_actuation(model, data)
            mjw.fwd_acceleration(model, data)
            smooth_force = data.qfrc_smooth.numpy()[0]
        jacobian = np.zeros((len(rows), model.nv), dtype=values.dtype)
        inverse_mass_jacobian = np.empty_like(jacobian)
        for i, (start, count) in enumerate(zip(offsets, counts, strict=True)):
            span = slice(start, start + count)
            jacobian[i, columns[span]] = values[span]
        if self.native:
            mujoco.mj_solveM(model, data, inverse_mass_jacobian, jacobian)
        else:
            for i in range(len(rows)):
                self.rhs.assign(jacobian[i : i + 1])
                mjw.solve_m(model, data, self.solution, self.rhs)
                inverse_mass_jacobian[i] = self.solution.numpy()[0]

        stiffness, gain = self.stiffness[enabled], self.gain[enabled]
        error = self.target[enabled] - length
        # Predict end-of-step velocity from the background smooth forces and the
        # unknown frame-drive forces. Contact constraints are solved separately.
        mobility = inverse_mass_jacobian.astype(np.float64) @ jacobian.T
        hessian = np.diag(1.0 / gain) + self.dt * (mobility + mobility.T) * 0.5
        background_velocity = self.dt * (inverse_mass_jacobian @ smooth_force)
        rhs = stiffness * error / gain - speed - background_velocity
        force = np.linalg.solve(hessian, rhs)
        limit = self.limit[enabled]
        if (np.abs(force) > limit).any():
            factor = np.linalg.cholesky(hessian)
            result = lsq_linear(
                factor.T, solve_triangular(factor, rhs, lower=True), bounds=(-limit, limit), method="bvls"
            )
            if not result.success:
                raise RuntimeError(f"Could not solve bounded frame drives: {result.message}")
            force = result.x
        return force


class _PipelineContactFilter:
    """Add attached endpoints to the collision pipeline's authored pair filters."""

    def __init__(self, physics, joints):
        self.physics = physics
        self.joints = joints
        self.pipeline = None

    def update(self):
        pipeline = self.physics.pipeline
        if pipeline is not self.pipeline:
            self.pipeline = pipeline
            self.explicit = pipeline.shape_pairs_filtered is not None
            initial = pipeline.shape_pairs_filtered if self.explicit else pipeline.shape_pairs_excluded
            self.initial = initial.numpy() if initial is not None else np.empty((0, 2), np.int32)
            bodies = pipeline.model.shape_body.numpy()
            labels = pipeline.model.body_label
            source_labels = self.physics.model.body_label
            self.bodies = [
                (joint.row, labels.index(source_labels[joint.base]), labels.index(source_labels[joint.cargo]))
                for joint in self.joints
                if not joint.collide
            ]
            self.shape_body = bodies
        active = self.physics.model.mujoco.equality_constraint_enabled.numpy()
        if self.explicit:
            keep = np.ones(len(self.initial), dtype=bool)
            owner, other = self.shape_body[self.initial].T
            for row, a, b in self.bodies:
                if active[row]:
                    keep &= ~(((owner == a) & (other == b)) | ((owner == b) & (other == a)))
            pipeline.shape_pairs_filtered = wp.array(
                self.initial[keep], dtype=wp.vec2i, device=pipeline.device
            )
            self.physics.graph = None
            self.physics._mpm_graphs = None
        else:
            pairs = [self.initial]
            for row, a, b in self.bodies:
                if active[row]:
                    left, right = np.meshgrid(
                        np.flatnonzero(self.shape_body == a), np.flatnonzero(self.shape_body == b)
                    )
                    pairs.append(np.sort(np.column_stack((left.ravel(), right.ravel())), axis=1))
            merged = np.unique(np.concatenate(pairs), axis=0)
            pipeline.shape_pairs_excluded = wp.array(merged, dtype=wp.vec2i, device=pipeline.device)
            pipeline.shape_pairs_excluded_count = len(merged)
            self.physics.graph = None
            self.physics._mpm_graphs = None


class _RigidMuJoCo(newton.solvers.SolverMuJoCo):
    native_control = None
    native_materials = None
    particle_mask = None
    native_contact_filter = None
    external_contact_materials = None
    _cpu_bridge_ready = False
    _cpu_kin_dirty = True
    _cpu_vel_dirty = True
    _cpu_contact_cache = None
    _cpu_contact_xform = None
    _cpu_contacts_exported = False

    def invalidate_cpu_cache(self):
        self._cpu_kin_dirty = True
        self._cpu_vel_dirty = True
        self._cpu_contact_cache = None
        self._cpu_contact_xform = None
        self._cpu_contacts_exported = False

    def _convert_contacts_to_mjwarp(self, model, state_in, contacts):
        super()._convert_contacts_to_mjwarp(model, state_in, contacts)
        if self.external_contact_materials is not None:
            self.external_contact_materials(self.mjw_model, self.mjw_data)

    def _ensure_cpu_bridge(self):
        if self._cpu_bridge_ready:
            return
        model = self.model
        self._cpu_geom_to_shape = self.mjc_geom_to_newton_shape.numpy()[0].copy()
        mjc_to_nw = self.mjc_body_to_newton.numpy()[0].copy()
        self._cpu_mjc_to_nw_body = mjc_to_nw
        nw_to_mjc = np.full(model.body_count, -1, dtype=np.int32)
        valid = mjc_to_nw >= 0
        nw_to_mjc[mjc_to_nw[valid]] = np.flatnonzero(valid)
        self._cpu_nw_to_mjc_body = nw_to_mjc
        self._cpu_all_bodies_mapped = bool(np.all(nw_to_mjc >= 0))
        self._cpu_has_ball_actuators = False
        self._cpu_pos_a = np.empty(0, dtype=np.int32)
        self._cpu_pos_tq = np.empty(0, dtype=np.int32)
        self._cpu_pos_ref = None
        self._cpu_vel_a = np.empty(0, dtype=np.int32)
        self._cpu_vel_dof = np.empty(0, dtype=np.int32)
        self._cpu_dir_a = np.empty(0, dtype=np.int32)
        self._cpu_dir_idx = np.empty(0, dtype=np.int32)
        if self.mjc_actuator_ctrl_source is not None and self.mjc_actuator_to_newton_idx is not None:
            source = self.mjc_actuator_ctrl_source.numpy()
            idx = self.mjc_actuator_to_newton_idx.numpy()
            tq = self.mjc_actuator_to_newton_target_q_idx.numpy()
            axis = self.mjc_actuator_to_target_q_axis_idx.numpy()
            self._cpu_has_ball_actuators = bool(np.any(axis >= 0))
            mujoco_attrs = getattr(model, "mujoco", None)
            dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None
            dof_ref_np = dof_ref.numpy() if dof_ref is not None else None
            pos_mask = (source == 0) & (idx >= 0) & (tq >= 0) & (axis < 0)
            self._cpu_pos_a = np.flatnonzero(pos_mask)
            self._cpu_pos_tq = tq[self._cpu_pos_a]
            if dof_ref_np is not None and self._cpu_pos_a.size:
                self._cpu_pos_ref = dof_ref_np[idx[self._cpu_pos_a]].astype(np.float64)
            vel_mask = (source == 0) & (idx <= -2) & (axis < 0)
            self._cpu_vel_a = np.flatnonzero(vel_mask)
            self._cpu_vel_dof = -(idx[self._cpu_vel_a] + 2)
            dir_mask = source == 1
            self._cpu_dir_a = np.flatnonzero(dir_mask)
            self._cpu_dir_idx = idx[self._cpu_dir_a]
        self._cpu_mj_q_start = self.mj_q_start.numpy().copy()
        self._cpu_joint_q_start = model.joint_q_start.numpy().copy()
        self._cpu_joint_qd_start = model.joint_qd_start.numpy().copy()
        self._cpu_joint_type = model.joint_type.numpy().copy()
        self._cpu_joint_dof_dim = model.joint_dof_dim.numpy().copy()
        self._cpu_joint_child = model.joint_child.numpy().copy()
        self._cpu_joint_X_p = model.joint_X_p.numpy().copy()
        self._cpu_joint_X_c = model.joint_X_c.numpy().copy()
        mujoco_attrs = getattr(model, "mujoco", None)
        dof_ref = getattr(mujoco_attrs, "dof_ref", None) if mujoco_attrs is not None else None
        self._cpu_dof_ref = dof_ref.numpy().copy() if dof_ref is not None else None
        self._cpu_body_flags = model.body_flags.numpy().copy()
        self._cpu_gravity = model.gravity.numpy()[0].astype(np.float64)
        kinematic = int(newton.BodyFlags.KINEMATIC)
        free_kind, ball_kind = int(newton.JointType.FREE), int(newton.JointType.BALL)
        scalar_nw, scalar_mj, scalar_qd = [], [], []
        free_jids, ball_jids = [], []
        for j in range(model.joint_count):
            if (self._cpu_body_flags[self._cpu_joint_child[j]] & kinematic) != 0:
                continue
            mj_q = int(self._cpu_mj_q_start[j])
            if mj_q < 0:
                continue
            kind = int(self._cpu_joint_type[j])
            if kind == free_kind:
                free_jids.append(j)
            elif kind == ball_kind:
                ball_jids.append(j)
            else:
                axes = int(self._cpu_joint_dof_dim[j, 0] + self._cpu_joint_dof_dim[j, 1])
                nw_q = int(self._cpu_joint_q_start[j])
                nw_qd = int(self._cpu_joint_qd_start[j])
                for axis in range(axes):
                    scalar_nw.append(nw_q + axis)
                    scalar_mj.append(mj_q + axis)
                    scalar_qd.append(nw_qd + axis)
        self._cpu_scalar_nw_q = np.asarray(scalar_nw, dtype=np.intp)
        self._cpu_scalar_mj_q = np.asarray(scalar_mj, dtype=np.intp)
        self._cpu_scalar_dof_ref = (
            self._cpu_dof_ref[np.asarray(scalar_qd, dtype=np.intp)].astype(np.float32, copy=True)
            if self._cpu_dof_ref is not None and scalar_qd
            else None
        )
        self._cpu_free_jids = np.asarray(free_jids, dtype=np.intp)
        self._cpu_ball_jids = np.asarray(ball_jids, dtype=np.intp)
        self._cpu_bridge_ready = True

    @property
    def can_cpu_fast_step(self):
        if not self.use_mujoco_cpu or self.model.world_count != 1:
            return False
        self._ensure_cpu_bridge()
        return (
            not self._cpu_has_ball_actuators
            and self._cpu_all_bodies_mapped
            and (
                self._kinematic_weld_eq_np is None
                or not self.mj_data.eq_active[self._kinematic_weld_eq_np].any()
            )
            and self.mj_model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4
        )

    def make_cpu_damping(self, damping_rates, dt):
        """Build a CPU mjcb_control damping callback matching damp_bodies + apply_mjc_body_f_kernel."""
        self._ensure_cpu_bridge()
        mjc_to_nw = self._cpu_mjc_to_nw_body
        active_mjc = []
        active_lin = []
        active_ang = []
        kinematic = int(newton.BodyFlags.KINEMATIC)
        for mjc_b, nw_b in enumerate(mjc_to_nw):
            if nw_b < 0 or (self._cpu_body_flags[nw_b] & kinematic) != 0:
                continue
            r0, r1 = float(damping_rates[nw_b, 0]), float(damping_rates[nw_b, 1])
            if r0 != 0.0 or r1 != 0.0:
                active_mjc.append(mjc_b)
                active_lin.append(r0)
                active_ang.append(r1)
        if not active_mjc:
            return None
        ids = np.asarray(active_mjc, dtype=np.intp)
        lin_coeff = (-self.mj_model.body_mass[ids] * np.asarray(active_lin, dtype=np.float64))[:, None]
        ang_rate = (-np.asarray(active_ang, dtype=np.float64))[:, None]
        inertia = self.mj_model.body_inertia[ids]
        roots = self.mj_model.body_rootid[ids]
        grav_dt = self._cpu_gravity * float(dt)

        def apply_damping(_model, data):
            cvel = data.cvel[ids]
            omega = cvel[:, :3]
            offset = data.xipos[ids] - data.subtree_com[roots]
            linear = cvel[:, 3:] + np.cross(omega, offset) + grav_dt
            rot = data.ximat[ids].reshape(-1, 3, 3)
            local_omega = (rot.swapaxes(1, 2) @ omega[:, :, None])[..., 0]
            torque = (rot @ (inertia * local_omega)[:, :, None])[..., 0]
            data.xfrc_applied[ids, :3] = lin_coeff * linear
            data.xfrc_applied[ids, 3:] = ang_rate * torque

        return apply_damping

    def apply_cpu_targets(self, target_q, target_qd, *, mujoco_ctrl=None):
        """Write scalar joint and direct actuator targets directly into CPU MjData.ctrl."""
        ctrl = self.mj_data.ctrl
        ctrl[:] = 0.0
        if self._cpu_pos_a.size:
            values = target_q[self._cpu_pos_tq]
            if self._cpu_pos_ref is not None:
                values = values + self._cpu_pos_ref
            ctrl[self._cpu_pos_a] = values
        if self._cpu_vel_a.size:
            ctrl[self._cpu_vel_a] = target_qd[self._cpu_vel_dof]
        if self._cpu_dir_a.size and mujoco_ctrl is not None:
            ctrl[self._cpu_dir_a] = mujoco_ctrl[self._cpu_dir_idx]

    def _ensure_cpu_kinematics(self):
        if self._cpu_kin_dirty:
            # Preserve pre-FK input transforms so deferred contact export computes exact local points.
            if not self._cpu_contacts_exported and self._cpu_contact_xform is None:
                self._cpu_contact_xform = (self.mj_data.xpos.copy(), self.mj_data.xmat.copy())
            mujoco.mj_kinematics(self.mj_model, self.mj_data)
            self._cpu_kin_dirty = False

    def cpu_body_pose(self, newton_body):
        self._ensure_cpu_bridge()
        self._ensure_cpu_kinematics()
        mb = int(self._cpu_nw_to_mjc_body[newton_body])
        pos = self.mj_data.xpos[mb]
        w, x, y, z = self.mj_data.xquat[mb]
        return np.array((pos[0], pos[1], pos[2], x, y, z, w), dtype=np.float32)

    def cpu_body_poses(self):
        self._ensure_cpu_bridge()
        self._ensure_cpu_kinematics()
        mb = self._cpu_nw_to_mjc_body
        out = np.empty((len(mb), 7), dtype=np.float32)
        out[:, :3] = self.mj_data.xpos[mb]
        quat = self.mj_data.xquat[mb]
        out[:, 3] = quat[:, 1]
        out[:, 4] = quat[:, 2]
        out[:, 5] = quat[:, 3]
        out[:, 6] = quat[:, 0]
        return out

    def cpu_body_velocities(self):
        self._ensure_cpu_bridge()
        self._ensure_cpu_kinematics()
        if self._cpu_vel_dirty:
            mujoco.mj_comPos(self.mj_model, self.mj_data)
            mujoco.mj_comVel(self.mj_model, self.mj_data)
            self._cpu_vel_dirty = False
        mb = self._cpu_nw_to_mjc_body
        cvel = self.mj_data.cvel[mb]
        omega = cvel[:, :3]
        roots = self.mj_model.body_rootid[mb]
        out = np.empty((len(mb), 6), dtype=np.float32)
        out[:, :3] = cvel[:, 3:] + np.cross(omega, self.mj_data.xipos[mb] - self.mj_data.subtree_com[roots])
        out[:, 3:] = omega
        return out

    def cpu_joint_q(self, base_joint_q):
        """Convert current CPU MjData.qpos into Newton joint_q layout (float32)."""
        self._ensure_cpu_bridge()
        q = np.array(base_joint_q, dtype=np.float32, copy=True)
        qpos = self.mj_data.qpos
        if self._cpu_scalar_nw_q.size:
            values = qpos[self._cpu_scalar_mj_q].astype(np.float32)
            if self._cpu_scalar_dof_ref is not None:
                values = values - self._cpu_scalar_dof_ref
            q[self._cpu_scalar_nw_q] = values
        for j in self._cpu_free_jids.tolist():
            mj_q = int(self._cpu_mj_q_start[j])
            nw_q = int(self._cpu_joint_q_start[j])
            raw = qpos[mj_q : mj_q + 7].astype(np.float32)
            world = wp.transform(wp.vec3(raw[0], raw[1], raw[2]), wp.quat(raw[4], raw[5], raw[6], raw[3]))
            xp = self._cpu_joint_X_p[j]
            xc = self._cpu_joint_X_c[j]
            x_p = wp.transform(wp.vec3(xp[0], xp[1], xp[2]), wp.quat(xp[3], xp[4], xp[5], xp[6]))
            x_c = wp.transform(wp.vec3(xc[0], xc[1], xc[2]), wp.quat(xc[3], xc[4], xc[5], xc[6]))
            local = wp.transform_inverse(x_p) * world * x_c
            q[nw_q : nw_q + 7] = (*local.p, *local.q)
        for j in self._cpu_ball_jids.tolist():
            mj_q = int(self._cpu_mj_q_start[j])
            nw_q = int(self._cpu_joint_q_start[j])
            raw = qpos[mj_q : mj_q + 4].astype(np.float32)
            q_mj = wp.quat(raw[1], raw[2], raw[3], raw[0])
            xc = self._cpu_joint_X_c[j]
            q_cj = wp.quat(xc[3], xc[4], xc[5], xc[6])
            rot = wp.quat_inverse(q_cj) * q_mj * q_cj
            q[nw_q : nw_q + 4] = (*rot,)
        return q

    def cpu_scalar_joint(self, joint_idx, *, fallback=None):
        self._ensure_cpu_bridge()
        kinematic = int(newton.BodyFlags.KINEMATIC)
        mj_q = int(self._cpu_mj_q_start[joint_idx])
        if (self._cpu_body_flags[self._cpu_joint_child[joint_idx]] & kinematic) != 0 or mj_q < 0:
            coord = int(self._cpu_joint_q_start[joint_idx])
            if isinstance(fallback, wp.array):
                return float(fallback[coord : coord + 1].numpy()[0])
            return float(fallback[coord])
        value = np.float32(self.mj_data.qpos[mj_q])
        if self._cpu_dof_ref is not None:
            value = np.float32(value - self._cpu_dof_ref[int(self._cpu_joint_qd_start[joint_idx])])
        return float(value)

    def cpu_contact_rows(self):
        """Read current substep shape IDs, world forces and normals directly from CPU MjData."""
        self._ensure_cpu_bridge()
        if self._cpu_contact_cache is not None:
            return self._cpu_contact_cache
        data = self.mj_data
        count = min(int(data.ncon), int(self.get_max_contact_count()))
        if count <= 0:
            shapes = np.empty(0, dtype=np.int32)
            vectors = np.empty((0, 3), dtype=np.float32)
            result = (shapes, shapes, vectors, vectors)
        else:
            geoms = data.contact.geom[:count]
            shapes = self._cpu_geom_to_shape[geoms]
            frames = data.contact.frame[:count].reshape(count, 3, 3)
            normals = frames[:, 0].astype(np.float32, copy=True)
            forces = np.empty((count, 6), dtype=np.float64)
            for index in range(count):
                mujoco.mj_contactForce(self.mj_model, data, index, forces[index])
            forces_world = -np.einsum("ni,nij->nj", forces[:, :3], frames).astype(np.float32)
            result = (shapes[:, 0], shapes[:, 1], forces_world, normals)
        self._cpu_contact_cache = result
        return result

    def step_cpu_substeps(
        self,
        n_substeps,
        *,
        dt,
        state_in,
        state_out,
        control,
        observables,
        before_substep,
        after_substep=None,
        damping_fn=None,
    ):
        """Run a full control interval in CPU MuJoCo, syncing Newton device state only at boundaries."""
        self._ensure_cpu_bridge()
        self._update_mjc_data(self.mj_data, self.model, state_in)
        self.mj_model.opt.timestep = dt
        self.mj_data.qfrc_applied[:] = 0.0
        self.mj_data.xfrc_applied[:] = 0.0
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        self._cpu_kin_dirty = False
        self._cpu_vel_dirty = True
        mujoco_ctrl = None
        if self._cpu_dir_a.size and control is not None:
            ctrl_ns = getattr(control, "mujoco", None)
            ctrl_arr = getattr(ctrl_ns, "ctrl", None) if ctrl_ns is not None else None
            if ctrl_arr is not None:
                mujoco_ctrl = ctrl_arr.numpy()
        with self._cpu_callbacks(damping_fn):
            for index in range(n_substeps):
                before_substep(mujoco_ctrl)
                mujoco.mj_step(self.mj_model, self.mj_data)
                self._cpu_kin_dirty = True
                self._cpu_vel_dirty = True
                self._cpu_contact_cache = None
                self._cpu_contact_xform = None
                self._cpu_contacts_exported = False
                # Export with the input transforms, before a callback can refresh FK.
                if index + 1 == n_substeps:
                    self.export_cpu_contacts(observables)
                if after_substep is not None:
                    after_substep(index + 1)

        self._cpu_contact_xform = None
        self._update_newton_state(
            self.model, state_out, self.mj_data, state_prev=state_in, observables=observables
        )
        self._step += n_substeps

    def step(self, *args, **kwargs):
        if not self.use_mujoco_cpu:
            return super().step(*args, **kwargs)
        with self._cpu_callbacks():
            return super().step(*args, **kwargs)

    def export_cpu_contacts(self, observables):
        if self._cpu_contacts_exported or observables is None:
            return
        if observables.is_requested(self.ObservableKind.CONTACT_F):
            saved = self._cpu_contact_xform
            if saved is not None:
                post_xpos = self.mj_data.xpos.copy()
                post_xmat = self.mj_data.xmat.copy()
                self.mj_data.xpos[:] = saved[0]
                self.mj_data.xmat[:] = saved[1]
                try:
                    self._populate_contact_observables(
                        observables.contacts, observables.contact_f, warning_stacklevel=5
                    )
                finally:
                    self.mj_data.xpos[:] = post_xpos
                    self.mj_data.xmat[:] = post_xmat
            else:
                self._populate_contact_observables(
                    observables.contacts, observables.contact_f, warning_stacklevel=5
                )
            self._cpu_contacts_exported = True

    @contextmanager
    def _cpu_callbacks(self, damping_fn=None):
        # MuJoCo callbacks are process-wide. Dispatch by MjData and restore the
        # previous callbacks even when a simulation step raises.
        with _CPU_CONTROL_LOCK:
            previous = mujoco.get_mjcb_control()
            previous_filter = mujoco.get_mjcb_contactfilter()

            def control(model, data):
                if previous is not None:
                    previous(model, data)
                if data is self.mj_data:
                    if self.native_materials is not None:
                        self.native_materials(model, data)
                    if damping_fn is not None:
                        damping_fn(model, data)
                    if self.native_control is not None:
                        self.native_control(model, data)

            def contact_filter(model, data, a, b):
                # A native filter replaces MuJoCo's geom mask test.
                if previous_filter is not None:
                    excluded = previous_filter(model, data, a, b)
                else:
                    excluded = not (
                        model.geom_contype[a] & model.geom_conaffinity[b]
                        or model.geom_contype[b] & model.geom_conaffinity[a]
                    )
                return int(excluded or (data is self.mj_data and self.native_contact_filter(data, a, b)))

            try:
                mujoco.set_mjcb_control(control)
                if self.native_contact_filter is not None:
                    mujoco.set_mjcb_contactfilter(contact_filter)
                yield
            finally:
                if damping_fn is not None:
                    self.mj_data.xfrc_applied[:] = 0.0
                if self.native_contact_filter is not None:
                    mujoco.set_mjcb_contactfilter(previous_filter)
                mujoco.set_mjcb_control(previous)


def install_contact_filter(physics, joints):
    """Exclude the endpoints of active welds in the configured contact backend."""
    solver = physics.rigid_solver
    native = solver.mj_model
    mapping = solver.mjc_eq_to_newton_eq.numpy()[0]
    body_indices = {body: i for i, body in enumerate(solver.mjc_body_to_newton.numpy()[0])}
    pairs = []
    for joint in joints:
        (row,) = np.flatnonzero(mapping == joint.row)
        joint.native_row = int(row)
        if not joint.collide:
            pairs.append((body_indices[joint.base], body_indices[joint.cargo], row))
    if pairs and solver.use_mujoco_cpu:
        welds = {}
        for a, b, row in pairs:
            welds.setdefault(tuple(sorted((a, b))), []).append(row)
        body = native.geom_bodyid.tolist()

        def attached(data, a, b):
            rows = welds.get(tuple(sorted((body[a], body[b]))), ())
            return any(data.eq_active[row] for row in rows)

        solver.native_contact_filter = attached
    elif pairs and not solver.mjw_model.opt.run_collision_detection:
        filters = _PipelineContactFilter(physics, joints)
        for joint in joints:
            joint.update_pairs = filters.update
        physics.update_collision_pairs = filters.update
    elif pairs:
        previous = solver.mjw_model.callback.contactfilter
        pairs = wp.array(pairs, dtype=wp.vec3i, device=physics.model.device)

        def filter_contacts(model, data):
            if previous is not None:
                previous(model, data)
            wp.launch(
                _filter_pairs,
                dim=data.contact.type.size,
                inputs=[data.nacon, data.contact.geom, model.geom_bodyid, pairs, data.eq_active],
                outputs=[data.contact.type],
                device=physics.model.device,
            )

        solver.mjw_model.callback.contactfilter = filter_contacts


def configure_rigid_contact_law(model, *, native_contacts, contact_solref=None):
    """Apply the task's MuJoCo contact reference mode and parameters on a model or view."""
    if contact_solref is not None:
        model.mujoco.solref_mode.fill_(1)  # Newton's raw MuJoCo reference parameters per shape.
        model.mujoco.solref.fill_(wp.vec2(*contact_solref))
    elif not native_contacts:
        model.mujoco.solref_mode.fill_(0)  # External contacts use Newton's force-space conversion.


def rigid_solver(
    model,
    name,
    iterations,
    *,
    nconmax,
    njmax,
    native_contacts,
    prefer_native_cpu=None,
    mujoco_solver=None,
    contact_solref=None,
    contact_mass=0.0,
    particle_bodies=(),
    ccd_tolerance=None,
    enable_sleeping=False,
    coupled=False,
    requires_warp=False,
    host_substeps=False,
):
    if mujoco_solver is not None and (
        not isinstance(mujoco_solver, str) or mujoco_solver not in MUJOCO_SOLVERS
    ):
        raise ValueError(f"mujoco_solver must be one of {MUJOCO_SOLVERS}, got {mujoco_solver!r}")
    if name == "steel":
        if mujoco_solver is not None:
            raise ValueError("mujoco_solver requires the MuJoCo rigid solver")
        return newton.solvers.SolverSteel(model, iterations=iterations)
    configure_rigid_contact_law(model, native_contacts=native_contacts, contact_solref=contact_solref)
    if particle_bodies and not native_contacts and contact_solref is None:
        # The external contact converter applies a force-space override only
        # when both shapes request it. Keep the per-geom law for grain pairs.
        modes = model.mujoco.solref_mode.numpy().copy()
        modes[np.isin(model.shape_body.numpy(), particle_bodies)] = SOLREF_MODE_MJCF_DEFAULT
        model.mujoco.solref_mode.assign(modes)
    use_pgs = mujoco_solver == "pgs"
    # Native Newton factors individual islands. Warp's captured dense solve
    # avoids per-substep state transfers on small single worlds with capture.
    min_cpu_dofs = NATIVE_CPU_HOST_MIN_DOFS if host_substeps else NATIVE_CPU_MIN_DOFS
    use_mujoco_cpu = (
        model.world_count == 1
        and native_contacts
        and not (coupled or requires_warp or enable_sleeping)
        and (
            prefer_native_cpu
            if prefer_native_cpu is not None
            else use_pgs
            or model.joint_dof_count >= min_cpu_dofs
            or (contact_solref is None and _needs_double_precision_contacts(model, contact_mass))
        )
    )
    if use_pgs and not use_mujoco_cpu:
        raise ValueError("mujoco_solver='pgs' requires native CPU MuJoCo")
    export, aliases = (model, None) if native_contacts else _external_geom_model(model)
    solver = _RigidMuJoCo(
        export,
        use_mujoco_contacts=native_contacts,
        use_mujoco_cpu=use_mujoco_cpu,
        ccd_tolerance=ccd_tolerance,
        enable_sleeping=enable_sleeping,
        enable_multiccd=native_contacts,
        disable_sensors=True,
        integrator="discrete",  # Integrate the stiff contact and limit forces implicitly.
        cone="elliptic",
        **({"solver": mujoco_solver} if mujoco_solver is not None and not use_pgs else {}),
        iterations=iterations,
        ls_iterations=LINE_SEARCH_ITERATIONS,
        impratio=FRICTION_IMPEDANCE_RATIO,
        nconmax=nconmax,
        njmax=njmax,
        # Avoid the native planner's all-pairs geom scan for single worlds.
        njmax_nnz=(
            _rigid_jacobian_capacity(export, njmax) if not native_contacts or model.world_count == 1 else None
        ),
    )
    if use_mujoco_cpu:
        if use_pgs:
            solver.mj_model.opt.solver = int(mujoco.mjtSolver.mjSOL_PGS)
        mujoco.mju_threadpool(solver.mj_data, NATIVE_CPU_WORKERS)
    if enable_sleeping:
        # A large discrete solve still factors the full world Hessian. Two warps per
        # block reduce its factorization time on the measured GPU (tests/rwsleep).
        solver.mjw_model.block_dim.update_gradient_cholesky_blocked = 64
    if aliases is not None:
        pieces, representatives = aliases
        mapping = solver.newton_shape_to_mjc_geom.numpy()
        mapping[pieces] = mapping[representatives]
        solver.newton_shape_to_mjc_geom.assign(mapping)
        solver.model = model
    return solver


def add_weld(builder, first, second, label, relative, *, anchor=None, enabled=False):
    """Author a mutable body weld using Newton's MuJoCo equality attributes."""
    values = builder.add_custom_values(
        **{
            "mujoco:equality_constraint_type": int(mujoco.mjtEq.mjEQ_WELD),
            "mujoco:equality_constraint_objtype": int(mujoco.mjtObj.mjOBJ_BODY),
            "mujoco:equality_constraint_body1": first,
            "mujoco:equality_constraint_body2": second,
            "mujoco:equality_constraint_anchor": wp.vec3() if anchor is None else anchor,
            "mujoco:equality_constraint_relpose": relative,
            "mujoco:equality_constraint_torquescale": 1.0,
            "mujoco:equality_constraint_label": label,
            "mujoco:equality_constraint_enabled": enabled,
        }
    )
    return values["mujoco:equality_constraint_enabled"]


def set_equalities(physics, rows, enabled):
    active = physics.model.mujoco.equality_constraint_enabled
    values = active.numpy()
    values[rows] = enabled
    active.assign(values)
    physics.notify_pose_edits(newton.ModelFlags.CONSTRAINT_PROPERTIES)


@wp.kernel
def _filter_pairs(
    count: wp.array[int],
    geoms: wp.array[wp.vec2i],
    bodies: wp.array[int],
    pairs: wp.array[wp.vec3i],
    enabled: wp.array2d[bool],
    kinds: wp.array[int],
):
    i = wp.tid()
    if i >= count[0]:
        return
    g = geoms[i]
    a, b = bodies[g[0]], bodies[g[1]]
    for j in range(pairs.shape[0]):
        pair = pairs[j]
        if enabled[0, pair[2]] and ((a == pair[0] and b == pair[1]) or (b == pair[0] and a == pair[1])):
            kinds[i] = 0
            return


def _external_geom_model(model):
    """Export one MuJoCo geom per decomposed room collider; Newton detects contacts on every hull."""
    compound = getattr(model, "room_compound", None)
    if compound is None:
        return model, None
    flags = model.shape_flags.numpy().copy()
    groups = compound.numpy()
    pieces = np.flatnonzero((groups >= 0) & ((flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0))
    keys = np.column_stack(
        (model.shape_world.numpy()[pieces], model.shape_body.numpy()[pieces], groups[pieces])
    )
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(pieces):
        return model, None
    representatives = pieces[first[inverse]]
    flags[pieces[pieces != representatives]] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    export = copy(model)
    export.shape_flags = wp.array(flags, dtype=model.shape_flags.dtype, device=model.device)
    return export, (pieces, representatives)


def _rigid_jacobian_capacity(model, rows):
    widths = model.joint_dof_dim.numpy().sum(axis=1)
    dof_count = int(widths.sum())
    if not dof_count:
        return 1
    # Each rigid contact or body equality row touches at most two independent
    # joint trees, regardless of the number of geoms or how contacts are generated.
    if model.custom_frequency_counts.get("mujoco:tendon", 0):
        return rows * dof_count
    tree = model.joint_articulation.numpy() >= 0
    roots = ~tree | (model.joint_ancestor.numpy() < 0)
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
    if np.isin(parents[roots], children).any():
        # Connect joint trees sharing links, including joints exported as loop
        # constraints. Separate mechanisms may still share the static world.
        links = parents >= 0
        graph = coo_matrix(
            (np.ones(links.sum(), dtype=bool), (parents[links], children[links])),
            shape=(model.body_count, model.body_count),
        )
        _, components = connected_components(graph, directed=False)
        widths = np.bincount(components[children], weights=widths)
    elif model.articulation_count:
        starts = np.r_[0, widths.cumsum()]
        widths = np.concatenate(
            (
                widths[~tree],
                starts[model.articulation_end.numpy()] - starts[model.articulation_start.numpy()[:-1]],
            )
        )
    width = max(2, 2 * int(widths.max(initial=0)))
    return rows * min(width, dof_count)


def _needs_double_precision_contacts(model, contact_mass):
    """Estimate loss of the inertial term in a float32 discrete contact solve.

    Each contact adds dt * (damping + dt * stiffness), in kg, to the
    effective mass along its normal. For interlocking compound bodies the
    number of candidate contacts grows as the product of the shape counts.
    If one float32 spacing at that scale spans the reduced mass, the
    assembled Hessian can lose positive definiteness before factorization.
    """
    if not contact_mass:
        return False
    free = model.joint_child.numpy()[model.joint_type.numpy() == int(newton.JointType.FREE)]
    if len(free) < 2:
        return False
    bodies = model.shape_body.numpy()
    active = (bodies >= 0) & (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0)
    counts = np.bincount(bodies[active], minlength=model.body_count)
    inverse_mass = model.body_inv_mass.numpy()
    free = free[(counts[free] > 1) & (inverse_mass[free] > 0)]
    i, j = np.triu_indices(len(free), 1)
    a, b = free[i], free[j]
    spacing = np.finfo(np.float32).eps * contact_mass * counts[a] * counts[b]
    return bool(np.any(spacing * (inverse_mass[a] + inverse_mass[b]) >= 1))
