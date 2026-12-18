"""Runtime geometric plane slicing (CSG) solver for Newton and OVRTX.

Provides triangle-plane clipping with linear UV interpolation, earcut cross-section
capping, inscribed sphere-compound collider fitting for Newton/MuJoCo, pre-allocated
rigid-body slot pooling, and OVRTX MeshPrimvars + SwitchedVisibility synchronization.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import mapbox_earcut
import newton
import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from sim.objects.behaviors import MeshPrimvars, SwitchedVisibility

DEFAULT_SLICE_SLOTS = 4
COLLIDERS_PER_SLOT = 16
DEFAULT_DENSITY_KG_M3 = 950.0
DEFAULT_SEPARATION_SPEED_M_S = 0.08
DEFAULT_TRIGGER_DEPTH_RATIO = 0.72
_PLANE_EPS = 1e-6
_WELD_DIGITS = 6


@dataclass
class SurfaceMesh:
    """Indexed triangle surface mesh with per-vertex UVs and normals."""

    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (F, 3) int32
    uvs: np.ndarray  # (N, 2) float32
    normals: np.ndarray  # (N, 3) float32

    @classmethod
    def empty(cls) -> SurfaceMesh:
        return cls(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            uvs=np.zeros((0, 2), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
        )

    @property
    def is_empty(self) -> bool:
        return len(self.faces) == 0 or len(self.vertices) == 0

    def to_trimesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)

    def render_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return OVRTX-ready contiguous arrays, using a collapsed dummy triangle if empty."""
        if self.is_empty:
            pts = np.zeros((3, 3), dtype=np.float32)
            nrm = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
            fvc = np.array([3], dtype=np.int32)
            fvi = np.array([0, 1, 2], dtype=np.int32)
            st = np.zeros((3, 2), dtype=np.float32)
            return pts, nrm, fvc, fvi, st
        pts = np.ascontiguousarray(self.vertices, dtype=np.float32)
        nrm = np.ascontiguousarray(self.normals, dtype=np.float32)
        fvc = np.full(len(self.faces), 3, dtype=np.int32)
        fvi = np.ascontiguousarray(self.faces.reshape(-1), dtype=np.int32)
        st = np.ascontiguousarray(self.uvs, dtype=np.float32)
        return pts, nrm, fvc, fvi, st


@dataclass
class SlicedBodyMesh:
    """Multi-material body surface (outer rind, cut pulp cross-sections, optional stem)."""

    rind: SurfaceMesh
    pulp: SurfaceMesh
    stem: SurfaceMesh | None = None
    cut_normals: tuple[np.ndarray, ...] = ()

    def combined_trimesh(self, *, merge_vertices: bool = True) -> trimesh.Trimesh:
        verts = []
        faces = []
        offset = 0
        for part in (self.rind, self.pulp):
            if not part.is_empty:
                verts.append(part.vertices)
                faces.append(part.faces + offset)
                offset += len(part.vertices)
        if not verts:
            return trimesh.Trimesh()
        mesh = trimesh.Trimesh(
            vertices=np.vstack(verts),
            faces=np.vstack(faces),
            process=merge_vertices,
        )
        if merge_vertices:
            mesh.merge_vertices(digits_vertex=_WELD_DIGITS, merge_tex=False, merge_norm=False)
            # Welding can collapse triangles, or leave two opposite faces of a zero-thickness fold.
            # Keep narrow faces that still close the shell.
            canonical = np.sort(mesh.faces, axis=1)
            distinct = np.all(np.diff(canonical, axis=1) != 0, axis=1)
            faces = mesh.faces[distinct]
            _, groups, counts = np.unique(
                canonical[distinct], axis=0, return_inverse=True, return_counts=True
            )
            a, b, c = faces.T
            reversed_winding = (a > b) ^ (a > c) ^ (b > c)
            reversed_counts = np.bincount(groups[reversed_winding], minlength=len(counts))
            opposite_pairs = (counts == 2) & (reversed_counts == 1)
            distinct[distinct] = ~opposite_pairs[groups]
            mesh.update_faces(distinct)
            mesh.remove_unreferenced_vertices()
            trimesh.repair.fix_normals(mesh)
        return mesh


@dataclass(frozen=True)
class SlotMaterialSpec:
    """Texture specification for one material channel on a slice slot USD."""

    basecolor: Path
    normal: Path | None = None
    roughness: Path | None = None
    tint: tuple[float, float, float, float] | None = None
    clamp: bool = False


@dataclass(frozen=True)
class CutConfig:
    """Configuration for runtime geometric plane slicing and MuJoCo slot allocation."""

    max_slots: int = DEFAULT_SLICE_SLOTS
    colliders_per_slot: int = COLLIDERS_PER_SLOT
    density_kg_m3: float = DEFAULT_DENSITY_KG_M3
    separation_speed_m_s: float = DEFAULT_SEPARATION_SPEED_M_S
    trigger_depth_ratio: float = DEFAULT_TRIGGER_DEPTH_RATIO
    pulp_uv_radius_m: float = 0.036
    blade_thickness_offset_m: float = 0.0012
    disable_knife_collision: bool = False


@dataclass
class CutSlot:
    """Pre-allocated Newton/MuJoCo rigid body slot for a dynamically generated piece."""

    name: str
    body_index: int
    joint_index: int
    q_start: int
    qd_start: int
    shape_indices: tuple[int, ...]
    active: bool = False
    visible: bool = False
    body_mesh: SlicedBodyMesh | None = None
    last_cut_step: int = -1000
    collider_count: int = 0
    mass_kg: float = 0.0
    volume_m3: float = 0.0
    watertight: bool = False


@dataclass(frozen=True)
class CutEvent:
    """Telemetry recorded for one runtime geometric plane slice event."""

    step: int
    time_s: float
    parent_name: str
    child_names: tuple[str, str]
    slice_latency_ms: float
    collider_latency_ms: float
    sync_latency_ms: float
    total_latency_ms: float
    plane_origin_w: tuple[float, float, float]
    plane_normal_w: tuple[float, float, float]
    parent_pose_w: tuple[float, ...]
    mesh_watertight: tuple[bool, bool]
    collider_counts: tuple[int, int]
    volumes_m3: tuple[float, float]
    vertex_counts: tuple[int, int]
    face_counts: tuple[int, int]


@dataclass(frozen=True)
class _CutSolverSnapshot:
    """Captured CutSolver slots, cut events, mesh cache, and parking state."""

    slots: tuple[tuple[str, CutSlot], ...]
    events: tuple[CutEvent, ...]
    mesh_cache: tuple[tuple[tuple[str, str, str], np.ndarray], ...]
    whole_visible: bool
    whole_reset_properties: tuple[float, np.ndarray] | None
    sim_step: int


class CutSyncBehavior(MeshPrimvars, SwitchedVisibility):
    """Behavior attached to a slice slot object to sync OVRTX meshes and visibility."""

    mechanism = "runtime_plane_cut"
    updates_model = True
    capture_substep = False
    solver: CutSolver | None = None

    def bind_world(self, builder, objects, task=None):
        if self.solver is not None:
            self.solver.on_bind_world(builder, objects)

    def reset(self, physics):
        if self.solver is not None:
            self.solver.on_reset(physics)

    def after_state_restore(self, physics):
        if self.solver is None or not hasattr(self, "cut_events"):
            return
        cuts = tuple(
            (
                int(event.step),
                float(event.time_s),
                event.parent_name,
                tuple(event.child_names),
                event.plane_origin_w,
                event.plane_normal_w,
                event.parent_pose_w,
            )
            if isinstance(event, CutEvent)
            else (
                int(event[0]),
                float(event[1]),
                event[3][0],
                tuple(child[0] for child in event[4]),
                event[5],
                event[6],
                event[7],
            )
            for event in self.cut_events
        )
        self.solver.restore_cuts(physics, cuts)

    def substep(self, physics):
        if self.solver is not None:
            self.solver.on_substep(physics)

    def render_meshes(self, prim):
        return ()

    def mesh_primvars(self):
        if self.solver is None:
            return {}
        return self.solver.mesh_primvars()

    def visible_prims(self):
        if self.solver is None:
            return ()
        return self.solver.visible_prims()


class CutSolver:
    """Runtime geometric plane-slicing solver managing pre-allocated Newton/MuJoCo rigid slots."""

    def __init__(
        self,
        *,
        whole_name: str,
        whole_visual_rel: str,
        whole_mesh: SlicedBodyMesh,
        slot_names: tuple[str, ...],
        knife_name: str | None = None,
        config: CutConfig | None = None,
    ):
        self.whole_name = whole_name
        self.whole_visual_rel = whole_visual_rel
        self.whole_mesh = whole_mesh
        self.slot_names = slot_names
        self.knife_name = knife_name
        self.config = config if config is not None else CutConfig()

        self.slots: dict[str, CutSlot] = {}
        self.events: list[CutEvent] = []
        self._mesh_cache: dict[tuple[str, str, str], np.ndarray] = {}
        self._whole_visible = True
        self._whole_body: int = -1
        self._whole_joint: int = -1
        self._whole_q_start: int = 0
        self._whole_qd_start: int = 0
        self._whole_shapes: tuple[int, ...] = ()
        self._whole_reset_properties: tuple[float, np.ndarray] | None = None
        self._knife_body: int = -1
        self._sim_step: int = 0

        self._init_empty_mesh_cache()

    def on_bind_world(self, builder, objects) -> None:
        self._whole_reset_properties = None
        if not self.config.disable_knife_collision or not self.knife_name:
            return
        knife_prefix = f"/{self.knife_name}"
        for s_idx, body_idx in enumerate(builder.shape_body):
            label = builder.body_label[body_idx]
            if label == knife_prefix or label.startswith(knife_prefix + "/"):
                builder.shape_flags[s_idx] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)

    def on_reset(self, physics) -> None:
        model = physics.model
        children = model.joint_child.numpy()
        q_starts = model.joint_q_start.numpy()
        qd_starts = model.joint_qd_start.numpy()
        shape_body = model.shape_body.numpy()

        def lookup_body(name: str) -> tuple[int, int, int, int, tuple[int, ...]]:
            bodies = physics.bodies(name)
            body = int(bodies[0])
            joint = int(np.flatnonzero(children == body)[0])
            shapes = tuple(int(s) for s in np.flatnonzero(shape_body == body))
            return body, joint, int(q_starts[joint]), int(qd_starts[joint]), shapes

        (
            self._whole_body,
            self._whole_joint,
            self._whole_q_start,
            self._whole_qd_start,
            self._whole_shapes,
        ) = lookup_body(self.whole_name)
        self._knife_body = int(physics.bodies(self.knife_name)[0]) if self.knife_name else -1
        self._whole_visible = True
        self._sim_step = 0
        self.events.clear()
        self._init_empty_mesh_cache()

        self.slots.clear()
        for name in self.slot_names:
            b, j, qs, qds, shapes = lookup_body(name)
            self.slots[name] = CutSlot(
                name=name,
                body_index=b,
                joint_index=j,
                q_start=qs,
                qd_start=qds,
                shape_indices=shapes,
                active=False,
                visible=False,
            )

        self._park_bodies(physics, [s.body_index for s in self.slots.values()])

    def snapshot(self) -> _CutSolverSnapshot:
        """Capture active slots, cut events, mesh primvar cache, and parking state."""
        return _CutSolverSnapshot(
            slots=tuple((name, copy(slot)) for name, slot in self.slots.items()),
            events=tuple(self.events),
            mesh_cache=tuple(self._mesh_cache.items()),
            whole_visible=self._whole_visible,
            whole_reset_properties=(
                None
                if self._whole_reset_properties is None
                else (self._whole_reset_properties[0], self._whole_reset_properties[1].copy())
            ),
            sim_step=self._sim_step,
        )

    def restore_snapshot(self, state: _CutSolverSnapshot) -> None:
        """Restore active slots, cut events, mesh primvar cache, and parking state."""
        self.slots = {name: copy(slot) for name, slot in state.slots}
        self.events = list(state.events)
        self._mesh_cache = dict(state.mesh_cache)
        self._whole_visible = state.whole_visible
        self._whole_reset_properties = (
            None
            if state.whole_reset_properties is None
            else (state.whole_reset_properties[0], state.whole_reset_properties[1].copy())
        )
        self._sim_step = state.sim_step

    def on_substep(self, physics) -> None:
        self._sim_step += 1

    def active_targets(self) -> list[tuple[str, int, SlicedBodyMesh]]:
        targets = []
        if self._whole_visible:
            targets.append((self.whole_name, self._whole_body, self.whole_mesh))
        for name, slot in self.slots.items():
            if slot.active and slot.body_mesh is not None:
                targets.append((name, slot.body_index, slot.body_mesh))
        return targets

    def inactive_targets(self) -> tuple[str, ...]:
        """Return component node names that are currently parked and inactive."""
        inactive = [] if self._whole_visible else [self.whole_name]
        if self.slots:
            inactive.extend(name for name, slot in self.slots.items() if not slot.active)
        else:
            inactive.extend(self.slot_names)
        return tuple(inactive)

    def next_free_pair(self) -> tuple[CutSlot, CutSlot] | None:
        free = [s for s in self.slots.values() if not s.active]
        if len(free) < 2:
            return None
        return free[0], free[1]

    def slice_target(
        self,
        physics,
        target_name: str,
        plane_origin_w: np.ndarray,
        plane_normal_w: np.ndarray,
        *,
        step: int,
        time_s: float,
    ) -> CutEvent | None:
        """Execute a runtime geometric plane slice on an active target (whole or slot)."""
        return self._execute_slice(
            physics,
            target_name,
            plane_origin_w,
            plane_normal_w,
            step=step,
            time_s=time_s,
        )

    def restore_cuts(
        self,
        physics,
        cuts: Sequence[
            tuple[int, float, str, tuple[str, str], Sequence[float], Sequence[float], Sequence[float]]
        ],
        *,
        leaf_poses: Mapping[str, tuple[Sequence[float], Sequence[float] | None]] | None = None,
    ) -> None:
        """Reconstruct solver meshes, colliders, active slots and poses from recorded cut events."""
        if self.events or not self._whole_visible or any(slot.active for slot in self.slots.values()):
            self.on_reset(physics)
        for step, time_s, parent_name, child_names, origin_w, normal_w, parent_pose in cuts:
            if len(child_names) != 2 or child_names[0] == child_names[1]:
                raise ValueError(f"Invalid cut child slots: {child_names!r}")
            slot_pos = self.slots.get(child_names[0])
            slot_neg = self.slots.get(child_names[1])
            if slot_pos is None or slot_neg is None or slot_pos.active or slot_neg.active:
                raise ValueError(f"Cut slots unavailable for restore: {child_names!r}")
            event = self._execute_slice(
                physics,
                parent_name,
                np.asarray(origin_w, dtype=np.float64),
                np.asarray(normal_w, dtype=np.float64),
                step=int(step),
                time_s=float(time_s),
                slot_pair=(slot_pos, slot_neg),
                parent_pose=np.asarray(parent_pose, dtype=np.float32),
                parent_vel=np.zeros(6, dtype=np.float32),
            )
            if event is None:
                raise ValueError(f"Failed to restore CSG cut on {parent_name} -> {child_names}")
        active = {
            name: (
                self._whole_q_start if name == self.whole_name else self.slots[name].q_start,
                self._whole_qd_start if name == self.whole_name else self.slots[name].qd_start,
            )
            for name, _, _ in self.active_targets()
        }
        changed = bool(cuts)
        if leaf_poses:
            leaf_edits = [(name, pose) for name, (pose, _) in leaf_poses.items() if name in active]
            if leaf_edits:
                physics._restore_component_poses(leaf_edits)
                qd = physics.state_0.joint_qd.numpy()
                for name, (_, twist) in leaf_poses.items():
                    if name in active and twist is not None:
                        _, qd_start = active[name]
                        qd[qd_start : qd_start + 6] = np.asarray(twist, dtype=np.float32)
                physics.state_0.joint_qd.assign(qd)
                changed = True
        task_edits = [
            (name, pose)
            for name, pose in physics.task.component_poses
            if name in active
            and (
                not leaf_poses
                or name not in leaf_poses
                or not np.allclose(pose, leaf_poses[name][0], atol=1e-6, rtol=0)
            )
        ]
        if task_edits:
            physics._restore_component_poses(task_edits)
            changed = True
        if changed:
            newton.eval_fk(physics.model, physics.state_0.joint_q, physics.state_0.joint_qd, physics.state_0)
            physics.notify_pose_edits(
                newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
            )

    def _execute_slice(
        self,
        physics,
        target_name: str,
        plane_origin_w: np.ndarray,
        plane_normal_w: np.ndarray,
        *,
        step: int,
        time_s: float,
        slot_pair: tuple[CutSlot, CutSlot] | None = None,
        parent_pose: np.ndarray | None = None,
        parent_vel: np.ndarray | None = None,
    ) -> CutEvent | None:
        """Execute a runtime geometric plane slice on an active target (whole or slot)."""
        pair = self.next_free_pair() if slot_pair is None else slot_pair
        if pair is None:
            return None
        slot_pos, slot_neg = pair

        if target_name == self.whole_name:
            if not self._whole_visible:
                return None
            parent_body = self._whole_body
            parent_mesh = self.whole_mesh
        else:
            parent_slot = self.slots.get(target_name)
            if parent_slot is None or not parent_slot.active or parent_slot.body_mesh is None:
                return None
            parent_body = parent_slot.body_index
            parent_mesh = parent_slot.body_mesh

        t0 = time.perf_counter()
        if parent_pose is None:
            parent_pose = physics.state_0.body_q.numpy()[parent_body]
        if parent_vel is None:
            parent_vel = physics.state_0.body_qd.numpy()[parent_body]

        r_wp = Rotation.from_quat(parent_pose[3:7]).as_matrix()
        t_wp = parent_pose[:3]
        plane_origin_local = r_wp.T @ (np.asarray(plane_origin_w, dtype=np.float64) - t_wp)
        plane_normal_local = r_wp.T @ np.asarray(plane_normal_w, dtype=np.float64)
        plane_normal_local /= np.linalg.norm(plane_normal_local)

        pos_mesh, neg_mesh = slice_body_mesh(
            parent_mesh,
            plane_origin_local,
            plane_normal_local,
            pulp_radius_m=self.config.pulp_uv_radius_m,
        )
        t_slice = (time.perf_counter() - t0) * 1000.0

        if pos_mesh.rind.is_empty or neg_mesh.rind.is_empty:
            return None

        t1_col = time.perf_counter()
        tm_pos = pos_mesh.combined_trimesh(merge_vertices=True)
        tm_neg = neg_mesh.combined_trimesh(merge_vertices=True)
        if not tm_pos.is_volume or not tm_neg.is_volume:
            return None
        spheres_pos = fit_sphere_colliders(tm_pos, self.config.colliders_per_slot)
        spheres_neg = fit_sphere_colliders(tm_neg, self.config.colliders_per_slot)
        if not spheres_pos or not spheres_neg:
            return None
        t_col = (time.perf_counter() - t1_col) * 1000.0

        t2_sync = time.perf_counter()
        self._activate_slots(
            physics,
            parent_name=target_name,
            parent_body=parent_body,
            parent_pose=parent_pose,
            parent_vel=parent_vel,
            plane_normal_w=np.asarray(plane_normal_w, dtype=np.float64),
            pieces=(
                (slot_pos, pos_mesh, tm_pos, spheres_pos, +1.0),
                (slot_neg, neg_mesh, tm_neg, spheres_neg, -1.0),
            ),
            step=step,
        )
        t_sync = (time.perf_counter() - t2_sync) * 1000.0

        ev = CutEvent(
            step=step,
            time_s=time_s,
            parent_name=target_name,
            child_names=(slot_pos.name, slot_neg.name),
            slice_latency_ms=t_slice,
            collider_latency_ms=t_col,
            sync_latency_ms=t_sync,
            total_latency_ms=t_slice + t_col + t_sync,
            plane_origin_w=tuple(float(x) for x in plane_origin_w),
            plane_normal_w=tuple(float(x) for x in plane_normal_w),
            parent_pose_w=tuple(float(x) for x in parent_pose),
            mesh_watertight=(bool(tm_pos.is_watertight), bool(tm_neg.is_watertight)),
            collider_counts=(len(spheres_pos), len(spheres_neg)),
            volumes_m3=(float(abs(tm_pos.volume)), float(abs(tm_neg.volume))),
            vertex_counts=(
                len(pos_mesh.rind.vertices) + len(pos_mesh.pulp.vertices),
                len(neg_mesh.rind.vertices) + len(neg_mesh.pulp.vertices),
            ),
            face_counts=(
                len(pos_mesh.rind.faces) + len(pos_mesh.pulp.faces),
                len(neg_mesh.rind.faces) + len(neg_mesh.pulp.faces),
            ),
        )
        self.events.append(ev)
        return ev

    def mesh_primvars(self) -> dict[tuple[str, str, str], np.ndarray]:
        return self._mesh_cache

    def visible_prims(self) -> tuple[tuple[str, str, bool], ...]:
        items: list[tuple[str, str, bool]] = [(self.whole_name, self.whole_visual_rel, self._whole_visible)]
        for name, slot in self.slots.items():
            items.append((name, "Visuals", slot.visible))
        return tuple(items)

    def _init_empty_mesh_cache(self) -> None:
        empty = SurfaceMesh.empty()
        pts, nrm, fvc, fvi, st = empty.render_arrays()
        for name in self.slot_names:
            for mesh_rel in ("Visuals/RindMesh", "Visuals/PulpMesh", "Visuals/StemMesh"):
                self._mesh_cache[(name, mesh_rel, "points")] = pts
                self._mesh_cache[(name, mesh_rel, "normals")] = nrm
                self._mesh_cache[(name, mesh_rel, "faceVertexCounts")] = fvc
                self._mesh_cache[(name, mesh_rel, "faceVertexIndices")] = fvi
                self._mesh_cache[(name, mesh_rel, "primvars:st")] = st

    def _publish_slot_meshes(self, name: str, body_mesh: SlicedBodyMesh) -> None:
        for mesh_rel, surf in (
            ("Visuals/RindMesh", body_mesh.rind),
            ("Visuals/PulpMesh", body_mesh.pulp),
            ("Visuals/StemMesh", body_mesh.stem if body_mesh.stem is not None else SurfaceMesh.empty()),
        ):
            pts, nrm, fvc, fvi, st = surf.render_arrays()
            self._mesh_cache[(name, mesh_rel, "points")] = pts
            self._mesh_cache[(name, mesh_rel, "normals")] = nrm
            self._mesh_cache[(name, mesh_rel, "faceVertexCounts")] = fvc
            self._mesh_cache[(name, mesh_rel, "faceVertexIndices")] = fvi
            self._mesh_cache[(name, mesh_rel, "primvars:st")] = st

    @staticmethod
    def _inactive_pose(body_index: int) -> list[float]:
        """Give each inactive rigid body a distinct parking pose in the model."""
        return [0.0, -2.0 - 0.5 * body_index, -5.0, 0.0, 0.0, 0.0, 1.0]

    def _park_bodies(self, physics, body_indices: list[int]) -> None:
        if not body_indices:
            return
        model = physics.model
        q = physics.state_0.joint_q.numpy()
        qd = physics.state_0.joint_qd.numpy()
        gravcomp = model.mujoco.gravcomp.numpy()
        children = model.joint_child.numpy()
        q_starts = model.joint_q_start.numpy()
        qd_starts = model.joint_qd_start.numpy()
        shape_scale = model.shape_scale.numpy()
        shape_body = model.shape_body.numpy()
        whole_shapes = list(self._whole_shapes)
        if self._whole_reset_properties is None:
            self._whole_reset_properties = float(gravcomp[self._whole_body]), shape_scale[whole_shapes]
        else:
            gravcomp[self._whole_body], shape_scale[whole_shapes] = self._whole_reset_properties

        for b in body_indices:
            j = int(np.flatnonzero(children == b)[0])
            qs, qds = int(q_starts[j]), int(qd_starts[j])
            q[qs : qs + 7] = self._inactive_pose(b)
            qd[qds : qds + 6] = 0.0
            gravcomp[b] = 1.0
            for s in np.flatnonzero(shape_body == b):
                shape_scale[s] = [0.001, 0.001, 0.001]

        model.mujoco.gravcomp.assign(gravcomp)
        model.shape_scale.assign(shape_scale)
        physics.state_0.joint_q.assign(q)
        physics.state_0.joint_qd.assign(qd)
        newton.eval_fk(model, physics.state_0.joint_q, physics.state_0.joint_qd, physics.state_0)
        physics.notify_pose_edits(
            newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        )

    def _activate_slots(
        self,
        physics,
        *,
        parent_name: str,
        parent_body: int,
        parent_pose: np.ndarray,
        parent_vel: np.ndarray,
        plane_normal_w: np.ndarray,
        pieces: tuple,
        step: int,
    ) -> None:
        model = physics.model
        shape_tf = model.shape_transform.numpy()
        shape_scale = model.shape_scale.numpy()
        body_mass = model.body_mass.numpy()
        body_com = model.body_com.numpy()
        body_inertia = model.body_inertia.numpy()
        gravcomp = model.mujoco.gravcomp.numpy()
        q = physics.state_0.joint_q.numpy()
        qd = physics.state_0.joint_qd.numpy()

        n_w = plane_normal_w / np.linalg.norm(plane_normal_w)

        if parent_name == self.whole_name:
            self._whole_visible = False
            parent_q_start = self._whole_q_start
            parent_qd_start = self._whole_qd_start
            parent_shapes = self._whole_shapes
        else:
            p_slot = self.slots[parent_name]
            p_slot.active = False
            p_slot.visible = False
            parent_q_start = p_slot.q_start
            parent_qd_start = p_slot.qd_start
            parent_shapes = p_slot.shape_indices

        q[parent_q_start : parent_q_start + 7] = self._inactive_pose(parent_body)
        qd[parent_qd_start : parent_qd_start + 6] = 0.0
        gravcomp[parent_body] = 1.0
        for s in parent_shapes:
            shape_scale[s] = [0.001, 0.001, 0.001]

        for slot, body_mesh, tm, spheres, sign in pieces:
            tm.density = self.config.density_kg_m3
            mass = max(float(abs(tm.mass)), 0.005)
            com = (
                np.asarray(tm.center_mass, dtype=np.float32)
                if tm.is_volume
                else tm.centroid.astype(np.float32)
            )
            inertia = (
                np.asarray(tm.moment_inertia, dtype=np.float32)
                if tm.is_volume
                else np.eye(3, dtype=np.float32) * 1e-5
            )
            eigvals = np.linalg.eigvalsh(inertia)
            if (eigvals <= 1e-8).any():
                inertia = np.eye(3, dtype=np.float32) * max(1e-5, 0.4 * mass * (0.03**2))

            body_mass[slot.body_index] = mass
            body_com[slot.body_index] = com
            body_inertia[slot.body_index] = inertia
            gravcomp[slot.body_index] = 0.0

            for idx, shape_idx in enumerate(slot.shape_indices):
                if idx < len(spheres):
                    c, r = spheres[idx]
                    shape_tf[shape_idx] = [*c.tolist(), 0.0, 0.0, 0.0, 1.0]
                    shape_scale[shape_idx] = [r, r, r]
                else:
                    shape_tf[shape_idx] = [*com.tolist(), 0.0, 0.0, 0.0, 1.0]
                    shape_scale[shape_idx] = [0.001, 0.001, 0.001]

            spawn_pose = parent_pose.copy()
            spawn_pose[:3] += sign * self.config.blade_thickness_offset_m * n_w
            spawn_vel = parent_vel.copy()
            spawn_vel[:3] += sign * self.config.separation_speed_m_s * n_w
            tangent_w = np.cross(np.array([0.0, 0.0, 1.0]), n_w)
            tn = np.linalg.norm(tangent_w)
            if tn > 1e-6:
                tangent_w /= tn
                spawn_vel[3:6] += sign * 0.9 * tangent_w

            q[slot.q_start : slot.q_start + 7] = spawn_pose
            qd[slot.qd_start : slot.qd_start + 6] = spawn_vel

            slot.active = True
            slot.visible = True
            slot.body_mesh = body_mesh
            slot.last_cut_step = step
            slot.collider_count = len(spheres)
            slot.mass_kg = mass
            slot.volume_m3 = float(abs(tm.volume))
            slot.watertight = bool(tm.is_watertight)
            self._publish_slot_meshes(slot.name, body_mesh)

        model.shape_transform.assign(shape_tf)
        model.shape_scale.assign(shape_scale)
        model.body_mass.assign(body_mass)
        model.body_com.assign(body_com)
        model.body_inertia.assign(body_inertia)
        model.mujoco.gravcomp.assign(gravcomp)

        physics.state_0.joint_q.assign(q)
        physics.state_0.joint_qd.assign(qd)
        newton.eval_fk(model, physics.state_0.joint_q, physics.state_0.joint_qd, physics.state_0)
        physics.notify_pose_edits(
            newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        )


def cut_sync_behavior(solver: CutSolver) -> type[CutSyncBehavior]:
    """Build a CutSyncBehavior subclass bound to the given CutSolver instance."""

    class _BoundCutSyncBehavior(CutSyncBehavior):
        def __init__(self, obj):
            super().__init__(obj)
            self.solver = solver

    return _BoundCutSyncBehavior


def load_cuttable_surface_mesh(
    usd_path: Path | str,
    *,
    rind_prim: str = "OrangeSkin",
    stem_prim: str | None = "OrangeStem",
    rind_uv_scale: tuple[float, float] = (5.0, 2.9),
    stem_uv_scale: tuple[float, float] = (1.0, 1.0),
) -> SlicedBodyMesh:
    """Load visual surface meshes (outer rind and optional stem) from a USD asset."""
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    skin = next(p for p in Usd.PrimRange(root) if p.GetName() == rind_prim)
    stem = next((p for p in Usd.PrimRange(root) if p.GetName() == stem_prim), None) if stem_prim else None
    rind_mesh = _extract_usd_mesh(skin, uv_scale=rind_uv_scale)
    stem_mesh = _extract_usd_mesh(stem, uv_scale=stem_uv_scale) if stem is not None else None
    return SlicedBodyMesh(rind=rind_mesh, pulp=SurfaceMesh.empty(), stem=stem_mesh)


def slice_surface_mesh(
    surf: SurfaceMesh,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> tuple[SurfaceMesh, SurfaceMesh, list[tuple[np.ndarray, np.ndarray]]]:
    """Clip an indexed UV surface mesh by a plane, returning (+side, -side, cut_segments)."""
    if surf.is_empty:
        return SurfaceMesh.empty(), SurfaceMesh.empty(), []

    origin = np.asarray(plane_origin, dtype=np.float64)
    normal = np.asarray(plane_normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)

    v = surf.vertices.astype(np.float64)
    uv = surf.uvs.astype(np.float64)
    d = (v - origin) @ normal
    on_plane = np.abs(d) < _PLANE_EPS
    if on_plane.any():
        # Keep clipping vertices and cap endpoints on the same plane.
        v[on_plane] -= d[on_plane, None] * normal
        d[on_plane] = 0.0

    faces = surf.faces
    df = d[faces]
    pos_mask = df >= 0.0

    all_pos = pos_mask.all(axis=1)
    all_neg = (~pos_mask).all(axis=1)
    straddle_idx = np.flatnonzero(~all_pos & ~all_neg)

    verts_list = [v]
    uvs_list = [uv]
    next_idx = len(v)
    new_verts = []
    new_uvs = []

    pos_faces = [faces[all_pos]]
    neg_faces = [faces[all_neg]]
    cut_segments: list[tuple[np.ndarray, np.ndarray]] = []

    def add_interp(ia: int, ib: int, da: float, db: float) -> tuple[int, np.ndarray]:
        nonlocal next_idx
        t = da / (da - db)
        p = v[ia] + t * (v[ib] - v[ia])
        q = uv[ia] + t * (uv[ib] - uv[ia])
        idx = next_idx
        next_idx += 1
        new_verts.append(p)
        new_uvs.append(q)
        return idx, p

    for fi in straddle_idx:
        tri = faces[fi]
        signs = pos_mask[fi]
        n_pos = int(signs.sum())
        lone = int(np.flatnonzero(signs)[0]) if n_pos == 1 else int(np.flatnonzero(~signs)[0])
        i0, i1, i2 = int(tri[lone]), int(tri[(lone + 1) % 3]), int(tri[(lone + 2) % 3])
        d0, d1, d2 = float(d[i0]), float(d[i1]), float(d[i2])

        i01, p01 = add_interp(i0, i1, d0, d1)
        i02, p02 = add_interp(i0, i2, d0, d2)

        if n_pos == 1:
            pos_faces.append(np.array([[i0, i01, i02]], dtype=np.int32))
            neg_faces.append(np.array([[i01, i1, i2], [i01, i2, i02]], dtype=np.int32))
            cut_segments.append((p01, p02))
        else:
            neg_faces.append(np.array([[i0, i01, i02]], dtype=np.int32))
            pos_faces.append(np.array([[i01, i1, i2], [i01, i2, i02]], dtype=np.int32))
            cut_segments.append((p02, p01))

    if new_verts:
        verts_list.append(np.asarray(new_verts, dtype=np.float64))
        uvs_list.append(np.asarray(new_uvs, dtype=np.float64))

    all_v = np.vstack(verts_list)
    all_uv = np.vstack(uvs_list)
    pf = np.vstack(pos_faces) if any(len(x) for x in pos_faces) else np.zeros((0, 3), dtype=np.int32)
    nf = np.vstack(neg_faces) if any(len(x) for x in neg_faces) else np.zeros((0, 3), dtype=np.int32)

    return _compact_surface(all_v, all_uv, pf), _compact_surface(all_v, all_uv, nf), cut_segments


def cap_cross_section(
    segments: list[tuple[np.ndarray, np.ndarray]],
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    pulp_radius_m: float = 0.036,
) -> tuple[SurfaceMesh, SurfaceMesh]:
    """Triangulate cut-plane loops and build opposing radial-UV pulp cap meshes."""
    if not segments:
        return SurfaceMesh.empty(), SurfaceMesh.empty()

    origin = np.asarray(plane_origin, dtype=np.float64)
    t1, t2, n = _plane_basis(plane_normal)
    loops = _chain_segments_to_loops(segments, origin, t1, t2)
    if not loops:
        return SurfaceMesh.empty(), SurfaceMesh.empty()

    def signed_area(pts2d: np.ndarray) -> float:
        x, y = pts2d[:, 0], pts2d[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    pos_verts, pos_uvs, pos_faces = [], [], []
    neg_verts, neg_uvs, neg_faces = [], [], []
    pos_v_off = 0
    neg_v_off = 0

    for pts2d in loops:
        area = signed_area(pts2d)
        if abs(area) < 1e-9:
            continue
        ring = pts2d if area > 0 else pts2d[::-1]
        tri_idx = mapbox_earcut.triangulate_float32(
            ring.astype(np.float32),
            np.array([len(ring)], dtype=np.uint32),
        ).reshape(-1, 3)
        if len(tri_idx) == 0:
            continue

        pts3d = origin + ring[:, 0:1] * t1 + ring[:, 1:2] * t2
        center_2d = ring.mean(axis=0)
        max_r = max(float(np.linalg.norm(ring - center_2d, axis=1).max()), 0.5 * pulp_radius_m)
        uv_scale = 0.48 / max(max_r, 1e-4)
        uv = 0.5 + (ring - center_2d) * uv_scale
        uv = np.clip(uv, 0.01, 0.99).astype(np.float32)

        pos_verts.append(pts3d.astype(np.float32))
        pos_uvs.append(uv)
        pos_faces.append(tri_idx[:, ::-1].astype(np.int32) + pos_v_off)
        pos_v_off += len(pts3d)

        neg_verts.append(pts3d.astype(np.float32))
        neg_uvs.append(uv)
        neg_faces.append(tri_idx.astype(np.int32) + neg_v_off)
        neg_v_off += len(pts3d)

    if not pos_faces:
        return SurfaceMesh.empty(), SurfaceMesh.empty()

    pv = np.vstack(pos_verts)
    pu = np.vstack(pos_uvs)
    pf = np.vstack(pos_faces)
    pn = np.tile((-n).astype(np.float32), (len(pv), 1))

    nv = np.vstack(neg_verts)
    nu = np.vstack(neg_uvs)
    nf = np.vstack(neg_faces)
    nn = np.tile(n.astype(np.float32), (len(nv), 1))

    return (
        SurfaceMesh(vertices=pv, faces=pf, uvs=pu, normals=pn),
        SurfaceMesh(vertices=nv, faces=nf, uvs=nu, normals=nn),
    )


def slice_body_mesh(
    body_mesh: SlicedBodyMesh,
    plane_origin_local: np.ndarray,
    plane_normal_local: np.ndarray,
    pulp_radius_m: float = 0.036,
) -> tuple[SlicedBodyMesh, SlicedBodyMesh]:
    """Slice a multi-material body mesh along a local plane and cap both halves."""
    rind_pos, rind_neg, seg_rind = slice_surface_mesh(body_mesh.rind, plane_origin_local, plane_normal_local)
    pulp_pos, pulp_neg, seg_pulp = slice_surface_mesh(body_mesh.pulp, plane_origin_local, plane_normal_local)

    stem_pos = stem_neg = None
    if body_mesh.stem is not None and not body_mesh.stem.is_empty:
        s_pos, s_neg, _ = slice_surface_mesh(body_mesh.stem, plane_origin_local, plane_normal_local)
        stem_pos = None if s_pos.is_empty else s_pos
        stem_neg = None if s_neg.is_empty else s_neg

    cap_pos, cap_neg = cap_cross_section(
        seg_rind + seg_pulp,
        plane_origin_local,
        plane_normal_local,
        pulp_radius_m=pulp_radius_m,
    )
    n = np.asarray(plane_normal_local, dtype=np.float64)
    n = n / np.linalg.norm(n)

    pos_body = SlicedBodyMesh(
        rind=rind_pos,
        pulp=_merge_surfaces(pulp_pos, cap_pos),
        stem=stem_pos,
        cut_normals=(*body_mesh.cut_normals, -n),
    )
    neg_body = SlicedBodyMesh(
        rind=rind_neg,
        pulp=_merge_surfaces(pulp_neg, cap_neg),
        stem=stem_neg,
        cut_normals=(*body_mesh.cut_normals, n),
    )
    return pos_body, neg_body


def fit_sphere_colliders(
    mesh: trimesh.Trimesh,
    max_spheres: int = COLLIDERS_PER_SLOT,
) -> list[tuple[np.ndarray, float]]:
    """Fit <= max_spheres strictly-inscribed sphere colliders inside a sliced piece.

    Returns list of (center_local [3], radius_m) with exact closest-point verification so
    newly spawned halves never protrude past curved peel or cut faces.
    """
    if not mesh.is_volume or max_spheres <= 0:
        return []

    bmin, bmax = mesh.bounds
    ext = np.maximum(bmax - bmin, 1e-4)
    n_grid = 5
    xs = np.linspace(bmin[0] + 0.1 * ext[0], bmax[0] - 0.1 * ext[0], n_grid)
    ys = np.linspace(bmin[1] + 0.1 * ext[1], bmax[1] - 0.1 * ext[1], n_grid)
    zs = np.linspace(bmin[2] + 0.1 * ext[2], bmax[2] - 0.1 * ext[2], n_grid)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    cand = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    in_pts = cand[mesh.contains(cand)]
    if len(in_pts) == 0:
        return []
    # Rank by exact clearance so a replay rebuilds the same set of sphere colliders.
    _, dists, _ = trimesh.proximity.closest_point(mesh, in_pts)
    radii = dists - 0.0010

    selected: list[tuple[np.ndarray, float]] = []
    avail = radii >= 0.0012
    for _ in range(max_spheres):
        if not avail.any():
            break
        best = int(np.argmax(np.where(avail, radii, -np.inf)))
        c = in_pts[best]
        r = float(radii[best])
        selected.append((c.astype(np.float32), r))
        d_to_c = np.linalg.norm(in_pts - c, axis=1)
        avail &= d_to_c > (0.65 * r)
    return selected


def create_slot_usd(
    usd_path: Path,
    *,
    rind: SlotMaterialSpec,
    pulp: SlotMaterialSpec,
    stem: SlotMaterialSpec | None = None,
    num_colliders: int = COLLIDERS_PER_SLOT,
) -> Path:
    """Create a pre-allocated slice slot USD with sphere colliders and Rind/Pulp/Stem meshes."""
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Slot")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(0.1)

    UsdGeom.Xform.Define(stage, "/Slot/Collisions")
    for i in range(num_colliders):
        sph = UsdGeom.Sphere.Define(stage, f"/Slot/Collisions/sph_{i:02d}")
        sph.CreateRadiusAttr(0.002)
        UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
        UsdGeom.Imageable(sph.GetPrim()).CreateVisibilityAttr().Set("invisible")

    UsdGeom.Scope.Define(stage, "/Slot/Looks")
    mat_rind = _define_textured_material(stage, "Rind", rind)
    mat_pulp = _define_textured_material(stage, "Pulp", pulp)
    mat_stem = _define_textured_material(stage, "Stem", stem) if stem is not None else mat_rind

    UsdGeom.Xform.Define(stage, "/Slot/Visuals")
    for mesh_name, mat in (("RindMesh", mat_rind), ("PulpMesh", mat_pulp), ("StemMesh", mat_stem)):
        m = UsdGeom.Mesh.Define(stage, f"/Slot/Visuals/{mesh_name}")
        m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 0, 0)])
        m.CreateNormalsAttr([Gf.Vec3f(0, 0, 1), Gf.Vec3f(0, 0, 1), Gf.Vec3f(0, 0, 1)])
        m.SetNormalsInterpolation("vertex")
        m.CreateFaceVertexCountsAttr([3])
        m.CreateFaceVertexIndicesAttr([0, 1, 2])
        pv = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(0, 0), Gf.Vec2f(0, 0)])
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

    stage.GetRootLayer().Save()
    return usd_path


def _define_textured_material(stage: Usd.Stage, name: str, spec: SlotMaterialSpec) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, f"/Slot/Looks/{name}")
    pbr = UsdShade.Shader.Define(stage, f"/Slot/Looks/{name}/Preview")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.48)
    st_reader = UsdShade.Shader.Define(stage, f"/Slot/Looks/{name}/ST")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    wrap = "clamp" if spec.clamp else "repeat"
    col = UsdShade.Shader.Define(stage, f"/Slot/Looks/{name}/Color")
    col.CreateIdAttr("UsdUVTexture")
    col.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(spec.basecolor.resolve()))
    col.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    col.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
    col.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
    if spec.tint is not None:
        col.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*spec.tint))
    col.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    rgb_out = col.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb_out)

    if spec.roughness is not None:
        rgh = UsdShade.Shader.Define(stage, f"/Slot/Looks/{name}/Roughness")
        rgh.CreateIdAttr("UsdUVTexture")
        rgh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(spec.roughness.resolve()))
        rgh.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        rgh.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
        rgh.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
        rgh.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        r_out = rgh.CreateOutput("r", Sdf.ValueTypeNames.Float)
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r_out)

    if spec.normal is not None:
        nrm = UsdShade.Shader.Define(stage, f"/Slot/Looks/{name}/Normal")
        nrm.CreateIdAttr("UsdUVTexture")
        nrm.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(spec.normal.resolve()))
        nrm.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        nrm.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        nrm.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        nrm.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
        nrm.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
        nrm.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        n_out = nrm.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(n_out)

    mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((len(vertices), 3), dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    safe = norms[:, 0] > 1e-12
    vn[safe] /= norms[safe]
    vn[~safe] = np.array([0.0, 0.0, 1.0])
    return vn.astype(np.float32)


def _extract_usd_mesh(prim: Usd.Prim, uv_scale: tuple[float, float] = (1.0, 1.0)) -> SurfaceMesh:
    mesh = UsdGeom.Mesh(prim)
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    fvc = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    fvi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    raw_uvs = np.asarray(pv.Get(), dtype=np.float32) if pv else np.zeros((len(pts), 2), dtype=np.float32)
    uv_idx = np.asarray(pv.GetIndices(), dtype=np.int32) if (pv and pv.IsIndexed()) else None

    tri_pos_corners = []
    tri_uv_corners = []
    cursor = 0
    for count in fvc:
        c = int(count)
        poly_p = fvi[cursor : cursor + c]
        poly_u = uv_idx[cursor : cursor + c] if uv_idx is not None else poly_p
        for k in range(1, c - 1):
            tri_pos_corners.extend((int(poly_p[0]), int(poly_p[k]), int(poly_p[k + 1])))
            tri_uv_corners.extend((int(poly_u[0]), int(poly_u[k]), int(poly_u[k + 1])))
        cursor += c

    corner_pairs = np.column_stack((tri_pos_corners, tri_uv_corners))
    unique_pairs, inverse = np.unique(corner_pairs, axis=0, return_inverse=True)
    new_verts = pts[unique_pairs[:, 0]]
    new_uvs = raw_uvs[unique_pairs[:, 1]] * np.asarray(uv_scale, dtype=np.float32)
    new_faces = inverse.reshape(-1, 3).astype(np.int32)
    normals = _compute_vertex_normals(new_verts, new_faces)
    return SurfaceMesh(vertices=new_verts, faces=new_faces, uvs=new_uvs, normals=normals)


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, ref)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    t2 /= np.linalg.norm(t2)
    return t1, t2, n


def _compact_surface(
    verts: list[np.ndarray] | np.ndarray,
    uvs: list[np.ndarray] | np.ndarray,
    faces: np.ndarray,
) -> SurfaceMesh:
    if len(faces) == 0:
        return SurfaceMesh.empty()
    verts_arr = np.asarray(verts, dtype=np.float32)
    uvs_arr = np.asarray(uvs, dtype=np.float32)
    used, inv = np.unique(faces.reshape(-1), return_inverse=True)
    comp_verts = np.ascontiguousarray(verts_arr[used], dtype=np.float32)
    comp_uvs = np.ascontiguousarray(uvs_arr[used], dtype=np.float32)
    comp_faces = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)
    normals = _compute_vertex_normals(comp_verts, comp_faces)
    return SurfaceMesh(vertices=comp_verts, faces=comp_faces, uvs=comp_uvs, normals=normals)


def _chain_segments_to_loops(
    segments: list[tuple[np.ndarray, np.ndarray]],
    origin: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
) -> list[np.ndarray]:
    if not segments:
        return []
    pts_a = np.asarray([s[0] for s in segments], dtype=np.float64)
    pts_b = np.asarray([s[1] for s in segments], dtype=np.float64)

    all_pts = np.vstack((pts_a, pts_b))
    keys = np.round(all_pts, decimals=_WELD_DIGITS)
    _, uniq_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    weld_pts = all_pts[uniq_idx]
    n_seg = len(segments)
    edges_a = inv[:n_seg]
    edges_b = inv[n_seg:]

    adj: dict[int, list[int]] = {}
    for a, b in zip(edges_a.tolist(), edges_b.tolist(), strict=True):
        if a != b:
            adj.setdefault(a, []).append(b)

    loops: list[np.ndarray] = []
    while adj:
        start = next(iter(adj))
        loop_idx = [start]
        curr = start
        while curr in adj and adj[curr]:
            nxt = adj[curr].pop(0)
            if not adj[curr]:
                del adj[curr]
            if nxt == start:
                break
            loop_idx.append(nxt)
            curr = nxt
        if len(loop_idx) >= 3:
            pts_3d = weld_pts[loop_idx]
            rel = pts_3d - origin
            pts_2d = np.column_stack((rel @ t1, rel @ t2))
            loops.append(pts_2d)
    return loops


def _merge_surfaces(a: SurfaceMesh, b: SurfaceMesh) -> SurfaceMesh:
    if a.is_empty:
        return b
    if b.is_empty:
        return a
    verts = np.vstack((a.vertices, b.vertices)).astype(np.float32)
    uvs = np.vstack((a.uvs, b.uvs)).astype(np.float32)
    normals = np.vstack((a.normals, b.normals)).astype(np.float32)
    faces = np.vstack((a.faces, b.faces + len(a.vertices))).astype(np.int32)
    return SurfaceMesh(vertices=verts, faces=faces, uvs=uvs, normals=normals)
