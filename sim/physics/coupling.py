"""Newton multi-solver coupling: cloth surface contact, one-way cloth stepping and MPM rigid proxies.

Physics._build_solver uses it to combine rigid, cloth (VBD) and fluid (MPM) sub-solvers into one solver
that steps and resets as a whole.
"""

import hashlib
import heapq
import math
import re
import sys
from copy import copy
from dataclasses import dataclass
from functools import partial
from itertools import groupby

import newton
import numpy as np
import warp as wp
from newton._src.geometry.flags import MeshProperties
from newton.solvers.experimental.coupled import ModelView, SolverCoupledADMM, SolverCoupledProxy
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from sim.objects.materials.cloth import SOFT_CONTACT_KE, ClothContactCache
from sim.physics.solvers import deformable_solver, fluid_solver
from sim.physics.solvers.deformable import NEDO_BODY_RADIUS, VBD_SELF_CONTACT_CAPACITY

MPM_PROXY_MASS_SCALE, MPM_PROXY_MODE = 1.0, "lagged"  # rigid proxy inertia seen by the fluid / pose sync.
SCHEDULED_MPM_PROXY_MASS_SCALE = 1000.0  # RoboSimStudio's tool and container proxy inertia.
FABRIC_CONTACT_BUFFER = 262_144  # Stored surface contacts, checked against the actual count every frame.
FABRIC_BODY_HULL_LIMIT = 24  # Consolidate dense CoACD convex compounds beyond this count for soft contact.
FABRIC_CONSOLIDATED_HULLS = 12  # Merge target for dense compounds when geometric bounds permit.
FABRIC_TOUCH_GAP = 1e-5  # Require true zero-gap contact (<= 0.01 mm) between merged hull pairs.
FABRIC_MAX_OUTWARD_ERROR = 0.004  # Maximum outward deviation from original source hulls (4 mm).
FABRIC_OUTWARD_RIGID_RESERVE = 1e-5  # 10 um reserve (20x rigid corner tol) inside outward certificate.
FABRIC_ENVELOPE_MAX_PLANES = 24  # Supporting half-space cap for conservative outer hull envelopes.
FABRIC_ENVELOPE_EXTRA_TOL = 0.001  # Extra outward tolerance for outer half-space simplification (1 mm).
FABRIC_INWARD_SAFETY_MARGIN = 2e-6  # Strict negative containment margin (2 um >> f64 error & rigid tol).
FABRIC_CONTAINMENT_MARGINS = (1e-5, 5e-5, 2e-4)  # Outward push retries for strict <= -2 um f32 containment.
FABRIC_CERT_MAX_NODES = 96  # Exact 3D branch-and-bound node budget per candidate hull certificate.
FABRIC_MAX_NEIGHBORS_PER_HULL = 16  # Per-hull adjacency cap in SAP and merge updates for O(N) memory.
FABRIC_MAX_CANDIDATE_PAIRS_PER_HULL = 8  # Total candidate pair budget per hull for O(N) memory.
FABRIC_MAX_MERGE_EVALS_PER_HULL = 2  # Bounded candidate evaluations per hull in dense compounds.
FABRIC_MAX_MERGE_REJECTS = 12  # Stop trying unmergeable crevices once rejected candidates exceed cap.
FABRIC_DENSE_OVERFLOW_SKIP_LIMIT = 1024  # Skip consolidation on dense-overlap compounds exceeding this size.
FABRIC_HULL_CACHE_SIZE = 64  # Maximum LRU entries for consolidated convex compounds.
FABRIC_HULL_CACHE_MAX_BYTES = 16 * 1024 * 1024  # Strict 16 MiB byte budget for consolidated hull cache.
FABRIC_RIGID_CORNER_TOL = 5e-7  # Maximum spatial corner displacement (0.5 um) for rigid group sync.
_CONVEX_SUFFIX = re.compile(r"_convex_\d+$")
_CONSOLIDATED_SHAPE_ATTRS = (
    "shape_flags",
    "shape_transform",
    "shape_scale",
    "shape_source",
    "shape_source_ptr",
    "_shape_mesh_properties",
    "shape_collision_aabb_lower",
    "shape_collision_aabb_upper",
    "shape_collision_radius",
)
_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_TET_OTHERS = ((2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1))
_HULL_CACHE = None


@dataclass(frozen=True)
class _SourceHull:
    raw_verts: np.ndarray
    verts: np.ndarray
    eq_n: np.ndarray
    eq_d: np.ndarray
    tri_ax: np.ndarray
    tri_ay: np.ndarray
    tri_az: np.ndarray
    tri_abx: np.ndarray
    tri_aby: np.ndarray
    tri_abz: np.ndarray
    tri_acx: np.ndarray
    tri_acy: np.ndarray
    tri_acz: np.ndarray
    tri_abab: np.ndarray
    tri_abac: np.ndarray
    tri_acac: np.ndarray
    lo0: float
    lo1: float
    lo2: float
    hi0: float
    hi1: float
    hi2: float
    volume: float


@dataclass(frozen=True)
class _HullCluster:
    verts: np.ndarray
    verts_f32: np.ndarray | None
    faces_f32: np.ndarray | None
    volume: float
    members: tuple[int, ...]
    aabb_min: np.ndarray
    aabb_max: np.ndarray


@dataclass(frozen=True, slots=True)
class _HullCacheEntry:
    digest: bytes
    counts: tuple[int, ...]
    coords_len: int
    coords_bytes: bytes
    result: tuple[tuple[np.ndarray, np.ndarray, tuple[int, ...]], ...] | None
    nbytes: int


@dataclass(frozen=True, slots=True)
class _MeshPoolEntry:
    counts: tuple[int, ...]
    coords_len: int
    coords_bytes: bytes
    meshes: tuple[newton.Mesh, ...]
    ptrs: tuple[int, ...]
    local_members: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class _ConsolidatedGroup:
    sids: tuple[int, ...]
    active_slots: tuple[int, ...]
    disabled_slots: tuple[int, ...]
    cluster_members: tuple[tuple[int, ...], ...]
    orig_flags: np.ndarray
    orig_xforms: np.ndarray
    orig_scales: np.ndarray
    orig_mus: np.ndarray
    orig_margins: np.ndarray
    orig_gaps: np.ndarray
    src_local_low: np.ndarray
    src_local_high: np.ndarray


@dataclass(frozen=True)
class _ConsolidationState:
    meshes: tuple[newton.Mesh, ...]
    groups: tuple[_ConsolidatedGroup, ...]
    mask: np.ndarray


class _BoundedHullCache:
    """Exact-key, byte-budgeted LRU cache for consolidated convex compounds."""

    def __init__(self, max_entries: int, max_bytes: int):
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: list[_HullCacheEntry] = []
        self._total_bytes = 0
        self._base_bytes = (
            _aligned_alloc_bytes(sys.getsizeof(self))
            + (_aligned_alloc_bytes(sys.getsizeof(self.__dict__)) if hasattr(self, "__dict__") else 0)
            + _aligned_alloc_bytes(sys.getsizeof([None] * max_entries))
        )

    def get(self, counts: tuple[int, ...], coords_bytes: bytes, digest: bytes | None = None):
        coords_len = len(coords_bytes)
        key_digest = _compound_digest(counts, coords_bytes) if digest is None else digest
        for idx, entry in enumerate(self._entries):
            if (
                entry.digest == key_digest
                and entry.coords_len == coords_len
                and entry.counts == counts
                and entry.coords_bytes == coords_bytes
            ):
                if idx != len(self._entries) - 1:
                    self._entries.append(self._entries.pop(idx))
                return True, entry.result
        return False, None

    def put(self, counts: tuple[int, ...], coords_bytes: bytes, result, digest: bytes | None = None) -> None:
        key_digest = _compound_digest(counts, coords_bytes) if digest is None else digest
        item_bytes = _cache_entry_bytes(counts, coords_bytes, result, digest=key_digest)
        if self._base_bytes + item_bytes > self._max_bytes:
            return
        coords_len = len(coords_bytes)
        for idx, entry in enumerate(self._entries):
            if (
                entry.digest == key_digest
                and entry.coords_len == coords_len
                and entry.counts == counts
                and entry.coords_bytes == coords_bytes
            ):
                self._total_bytes -= entry.nbytes
                self._entries.pop(idx)
                break
        while self._entries and (
            len(self._entries) >= self._max_entries
            or self._base_bytes + self._total_bytes + item_bytes > self._max_bytes
        ):
            evicted = self._entries.pop(0)
            self._total_bytes -= evicted.nbytes
        self._entries.append(
            _HullCacheEntry(key_digest, counts, coords_len, coords_bytes, result, item_bytes)
        )
        self._total_bytes += item_bytes

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)


@wp.kernel
def coupled_friction(
    source: wp.array[float],
    particle_mu: float,
    encoded: wp.array[float],
):
    shape = wp.tid()
    mean = 0.5 * (source[shape] + particle_mu)
    encoded[shape] = mean * mean / particle_mu


@wp.kernel
def sample_fabric_surface(
    positions: wp.array[wp.vec3],
    flags: wp.array[int],
    edges: wp.array2d[int],
    samples: wp.array[wp.vec3],
    active: wp.array[int],
):
    i = wp.tid()
    if i < positions.shape[0]:
        samples[i] = positions[i]
        active[i] = flags[i]
    else:
        edge = i - positions.shape[0]
        a = edges[edge, 2]
        b = edges[edge, 3]
        samples[i] = (positions[a] + positions[b]) * 0.5
        active[i] = flags[a] & flags[b]


@wp.kernel
def bind_fabric_edge_contacts(
    count: wp.array[int],
    vertices: int,
    edges: wp.array2d[int],
    particles: wp.array[int],
    corners: wp.array[wp.vec3i],
    weights: wp.array[wp.vec3],
):
    # Use Newton's edge record so the load and relative motion use the same interpolation.
    i = wp.tid()
    if i < count[0]:
        edge = particles[i] - vertices
        if edge >= 0:
            particles[i] = -1
            corners[i] = wp.vec3i(edges[edge, 2], edges[edge, 3], -1)
            weights[i] = wp.vec3(0.5, 0.5, 0.0)


@wp.kernel
def sum_fabric_reactions(
    count: wp.array[int],
    shapes: wp.array[int],
    bodies: wp.array[int],
    wrenches: wp.array[wp.spatial_vector],
    reaction: wp.array[wp.spatial_vector],
):
    # NeDO exports the wrench on the rigid body, already about its COM in world coordinates.
    i = wp.tid()
    if i < count[0]:
        body = bodies[shapes[i]]
        if body >= 0:
            wp.atomic_add(reaction, body, wrenches[i])


@wp.kernel
def track_contact_usage(count: wp.array[int], usage: wp.array[int]):
    wp.atomic_max(usage, 0, count[0])


@wp.kernel
def clear_fabric_bounds(bounds: wp.array[wp.vec3], radius: wp.array[float]):
    bounds[0] = wp.vec3(wp.inf)
    bounds[1] = wp.vec3(-wp.inf)
    radius[0] = 0.0


@wp.kernel
def measure_fabric_bounds(
    points: wp.array[wp.vec3], radii: wp.array[float], bounds: wp.array[wp.vec3], radius: wp.array[float]
):
    node = wp.tid()
    p = points[node]
    if wp.isfinite(p) and wp.isfinite(radii[node]):
        wp.atomic_min(bounds, 0, p)
        wp.atomic_max(bounds, 1, p)
        wp.atomic_max(radius, 0, radii[node])
    else:
        wp.atomic_min(bounds, 0, wp.vec3(-wp.inf))
        wp.atomic_max(bounds, 1, wp.vec3(wp.inf))


@wp.kernel
def filter_fabric_mesh_shapes(
    bounds: wp.array[wp.vec3],
    radius: wp.array[float],
    flags: wp.array[int],
    types: wp.array[int],
    bodies: wp.array[int],
    body_q: wp.array[wp.transform],
    shape_q: wp.array[wp.transform],
    local_lower: wp.array[wp.vec3],
    local_upper: wp.array[wp.vec3],
    margins: wp.array[float],
    gaps: wp.array[float],
    soft_gap: float,
    filtered: wp.array[int],
):
    shape = wp.tid()
    original = flags[shape]
    filtered[shape] = original
    kind = types[shape]
    if (original & newton.ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    if kind != newton.GeoType.MESH and kind != newton.GeoType.CONVEX_MESH:
        return
    pose = shape_q[shape]
    body = bodies[shape]
    if body >= 0:
        pose = wp.transform_multiply(body_q[body], pose)
    lower, upper = local_lower[shape], local_upper[shape]
    center = wp.transform_point(pose, (lower + upper) * 0.5)
    # Pad in the shape frame, as Newton's mesh recovery contacts do. Every
    # point on an edge or face of the cloth is inside the node bounds.
    padding = radius[0] + margins[shape] + wp.max(soft_gap, gaps[shape])
    half = (upper - lower) * 0.5 + wp.vec3(padding)
    rotation = wp.transform_get_rotation(pose)
    half_world = (
        wp.abs(wp.quat_rotate(rotation, wp.vec3(half[0], 0.0, 0.0)))
        + wp.abs(wp.quat_rotate(rotation, wp.vec3(0.0, half[1], 0.0)))
        + wp.abs(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, half[2])))
    )
    for axis in range(3):
        if (
            center[axis] + half_world[axis] < bounds[0][axis]
            or center[axis] - half_world[axis] > bounds[1][axis]
        ):
            filtered[shape] = original & ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
            return


@wp.kernel
def move_fabric_boundary(
    vertices: wp.array[int],
    bodies: wp.array[int],
    local: wp.array[wp.vec3],
    advanced: wp.array[wp.transform],
    positions: wp.array[wp.vec3],
):
    i = wp.tid()
    positions[vertices[i]] = wp.transform_point(advanced[bodies[i]], local[i])


@wp.kernel
def fabric_boundary_velocity(
    vertices: wp.array[int],
    bodies: wp.array[int],
    local: wp.array[wp.vec3],
    previous: wp.array[wp.transform],
    positions: wp.array[wp.vec3],
    dt: float,
    velocities: wp.array[wp.vec3],
):
    i = wp.tid()
    vertex = vertices[i]
    velocities[vertex] = (positions[vertex] - wp.transform_point(previous[bodies[i]], local[i])) / dt


class OneWayFabric:
    """Advance fabric against prescribed poses. NeDO returns reactions on the next rigid step."""

    def __init__(
        self,
        model,
        cloths,
        contact,
        shape_friction,
        contact_capacity,
        *,
        solver,
        mounts=None,
        cache_contacts=False,
        block_initialization=False,
        iterations=None,
        self_contact_capacity=VBD_SELF_CONTACT_CAPACITY,
        soft_contact_max=None,
    ):
        contact_limit = _validate_soft_contact_max(soft_contact_max, FABRIC_CONTACT_BUFFER)
        self.model = model
        self.device = model.device
        self.mounts = mounts
        self.count = cloths[-1][1][0].stop
        self.reaction = wp.zeros_like(model.body_qd) if solver == "nedo" else None
        self._contact_limit = contact_limit
        self._soft_contact_gap = _soft_contact_gap(model, contact)
        fabric_model = ModelView(model, "fabric")
        fabric_model.particle_count = self.count
        self.collision_model = ModelView(model, "fabric_collision")
        self.collision_model.particle_count = self.count
        self._consolidation = _consolidate_fabric_convex_shapes(model, fabric_model, self.collision_model)
        self.fabric = deformable_solver(
            fabric_model,
            cloths,
            contact,
            shape_friction,
            contact_capacity,
            solver=solver,
            external_rigid=True,
            iterations=iterations,
            block_initialization=block_initialization,
            self_contact_capacity=self_contact_capacity,
        )
        self.contact_cache = None
        radius = self.fabric.particle_self_contact_margin + self.fabric.particle_self_contact_gap
        if (
            solver == "vbd"
            and cache_contacts
            and model.particle_contact_material_id is None
            and radius > 0
            and model.device.is_cuda
            and wp.is_conditional_graph_supported()
            and model.tri_count
            and model.edge_count
            and len(set(model.particle_world.numpy())) == 1
        ):
            self.contact_cache = ClothContactCache(self.fabric, radius)
            self.fabric.trimesh_collision_detector = self.contact_cache
        self.collision_model.particle_q = fabric_model.particle_q
        if self.reaction is not None:
            # Midpoints close gaps between vertex samples on stretched cloth. Only the
            # collision view has extra points. Mass, topology and recorded state stay intact.
            collision = self.collision_model
            samples = self.count + fabric_model.edge_count
            worlds = fabric_model.particle_world.numpy()
            endpoints = fabric_model.edge_indices.numpy()[:, 2]
            collision.particle_world = wp.array(
                np.concatenate((worlds, worlds[endpoints])), dtype=int, device=self.device
            )
            collision.particle_flags = wp.empty(samples, dtype=int, device=self.device)
            collision.particle_radius = wp.full(samples, NEDO_BODY_RADIUS, dtype=float, device=self.device)
            collision.particle_q = wp.empty(samples, dtype=wp.vec3, device=self.device)
            collision.particle_count = samples
        # Keep visibility and the authoritative rigid/soft shape flags in the parent model.
        self.collision_model.shape_flags = wp.clone(fabric_model.shape_flags)
        self._build_pipeline()
        self.usage = wp.zeros(1, dtype=int, device=self.device)
        self.bounds = wp.empty(2, dtype=wp.vec3, device=self.device)
        self.max_radius = wp.empty(1, dtype=float, device=self.device)

    def _build_pipeline(self):
        self.pipeline = newton.CollisionPipeline(
            self.collision_model,
            broad_phase="explicit",
            shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=self.device),
            rigid_contact_max=0,
            soft_contact_max=self._contact_limit,
            soft_contact_gap=self._soft_contact_gap,
            # NeDO sums point penalties. Full-surface edge and face rows multiply the same
            # load as a compound collider is tessellated more finely.
            enable_rigid_soft_full_surface_contact=self.reaction is None,
            publish_capacity=False,
        )
        self.contacts = self.pipeline.contacts()
        self.observables = self.fabric.observables(("contact_f",), contacts=self.contacts)

    def reset(self, state, *, flags):
        state = self._fabric_state(state)
        self.fabric.reset(state, flags=flags)
        if self.reaction is not None:
            self.reaction.zero_()
        if self.contact_cache is not None:
            self.contact_cache.invalidate()
        self.usage.zero_()

    def step(self, state, out, control, dt):
        state, out = self._fabric_state(state), self._fabric_state(out)
        # Prescribed boundary conditions only on massless vertices. The solver
        # advances the remaining vertices under strain, bending and contact.
        if self.mounts is not None:
            wp.launch(
                move_fabric_boundary,
                self.mounts[0].size,
                inputs=[*self.mounts, out.body_q],
                outputs=[state.particle_q],
                device=self.device,
            )
        # Detect against the advanced rigid poses, including the original finger pads.
        collision_state = copy(state)
        collision_state.body_q = out.body_q
        self._filter_contacts(collision_state)
        if self.reaction is not None:
            model = self.fabric.model
            collision = self.collision_model
            wp.launch(
                sample_fabric_surface,
                collision.particle_count,
                inputs=[state.particle_q, model.particle_flags, model.edge_indices],
                outputs=[collision.particle_q, collision.particle_flags],
                device=self.device,
            )
            collision_state.particle_q = collision.particle_q
        self.pipeline.collide(collision_state, self.contacts)
        if self.reaction is not None:
            wp.launch(
                bind_fabric_edge_contacts,
                self.contacts.soft_contact_max,
                inputs=[self.contacts.soft_contact_count, self.count, self.fabric.model.edge_indices],
                outputs=[
                    self.contacts.soft_contact_particle,
                    self.contacts.soft_contact_indices,
                    self.contacts.soft_contact_barycentric,
                ],
                device=self.device,
            )
        wp.launch(
            track_contact_usage,
            1,
            inputs=[self.contacts.soft_contact_count],
            outputs=[self.usage],
            device=self.device,
        )
        self.fabric.step(state, out, control, self.contacts, dt, observables=self.observables)
        if self.reaction is not None:
            self.reaction.zero_()
            wp.launch(
                sum_fabric_reactions,
                self.contacts.soft_contact_max,
                inputs=[
                    self.contacts.soft_contact_count,
                    self.contacts.soft_contact_shape,
                    self.fabric.model.shape_body,
                    self.observables.contact_f,
                ],
                outputs=[self.reaction],
                device=self.device,
            )
        if self.mounts is not None:
            # The solver's velocity difference is zero for a prescribed vertex.
            wp.launch(
                fabric_boundary_velocity,
                self.mounts[0].size,
                inputs=[*self.mounts, state.body_q, out.particle_q, dt],
                outputs=[out.particle_qd],
                device=self.device,
            )

    def _fabric_state(self, state):
        if state.particle_count == self.count:
            return state
        view = copy(state)
        view.particle_q = state.particle_q[: self.count]
        view.particle_qd = state.particle_qd[: self.count]
        view.particle_f = state.particle_f[: self.count]
        return view

    def _filter_contacts(self, state):
        model = self.fabric.model
        wp.launch(clear_fabric_bounds, 1, outputs=[self.bounds, self.max_radius], device=self.device)
        wp.launch(
            measure_fabric_bounds,
            model.particle_count,
            inputs=[state.particle_q, model.particle_radius],
            outputs=[self.bounds, self.max_radius],
            device=self.device,
        )
        wp.launch(
            filter_fabric_mesh_shapes,
            model.shape_count,
            inputs=[
                self.bounds,
                self.max_radius,
                model.shape_flags,
                model.shape_type,
                model.shape_body,
                state.body_q,
                model.shape_transform,
                model.shape_collision_aabb_lower,
                model.shape_collision_aabb_upper,
                model.shape_margin,
                model.shape_gap,
                self.pipeline.soft_contact_gap,
            ],
            outputs=[self.collision_model.shape_flags],
            device=self.device,
        )

    def check_contacts(self):
        peak = int(self.usage.numpy()[0])
        if peak > self.contacts.soft_contact_max:
            raise RuntimeError(f"Fabric surface contacts exceeded {self.contacts.soft_contact_max} records")

    def notify_model_changed(self, flags):
        shape_mask = int(newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.SHAPE_TYPE_AND_SOURCE)
        forward_flags = flags
        if flags & shape_mask and self._sync_shape_views(flags):
            forward_flags |= int(newton.ModelFlags.SHAPE_TYPE_AND_SOURCE)
        self.fabric.notify_model_changed(forward_flags)
        if self.contact_cache is not None:
            self.contact_cache.invalidate()

    def _sync_shape_views(self, flags) -> bool:
        fabric_model = self.fabric.model
        if self._consolidation is None:
            if flags & int(newton.ModelFlags.SHAPE_TYPE_AND_SOURCE):
                self._consolidation = _consolidate_fabric_convex_shapes(
                    self.model, fabric_model, self.collision_model
                )
                self.collision_model.shape_flags = wp.clone(fabric_model.shape_flags)
                self._build_pipeline()
                return True
            self.collision_model.shape_flags.assign(fabric_model.shape_flags)
            return False

        if flags & int(newton.ModelFlags.SHAPE_TYPE_AND_SOURCE):
            self._rebuild_consolidated_views()
            return True

        p_flags = self.model.shape_flags.numpy()
        p_xforms = self.model.shape_transform.numpy()
        p_scales = self.model.shape_scale.numpy()
        p_mus = self.model.shape_material_mu.numpy()
        p_margins = self.model.shape_margin.numpy()
        p_gaps = self.model.shape_gap.numpy()
        p_low = self.model.shape_collision_aabb_lower.numpy()
        p_high = self.model.shape_collision_aabb_upper.numpy()
        p_radius = self.model.shape_collision_radius.numpy()

        group_deltas = []
        for group in self._consolidation.groups:
            sid_idx = np.asarray(group.sids, dtype=np.intp)
            if (
                not np.array_equal(p_flags[sid_idx], group.orig_flags)
                or not np.array_equal(p_mus[sid_idx], group.orig_mus)
                or not np.array_equal(p_margins[sid_idx], group.orig_margins)
                or not np.array_equal(p_gaps[sid_idx], group.orig_gaps)
            ):
                self._rebuild_consolidated_views()
                return True
            delta = _rigid_group_delta(
                group.orig_xforms,
                group.orig_scales,
                p_xforms[sid_idx],
                p_scales[sid_idx],
                group.src_local_low,
                group.src_local_high,
            )
            if delta is None:
                self._rebuild_consolidated_views()
                return True
            group_deltas.append(delta)

        unmerged = ~self._consolidation.mask
        v_flags = fabric_model.shape_flags.numpy().copy()
        v_xforms = fabric_model.shape_transform.numpy().copy()
        v_scales = fabric_model.shape_scale.numpy().copy()
        v_low = fabric_model.shape_collision_aabb_lower.numpy().copy()
        v_high = fabric_model.shape_collision_aabb_upper.numpy().copy()
        v_radius = fabric_model.shape_collision_radius.numpy().copy()

        v_flags[unmerged] = p_flags[unmerged]
        v_xforms[unmerged] = p_xforms[unmerged]
        v_scales[unmerged] = p_scales[unmerged]
        v_low[unmerged] = p_low[unmerged]
        v_high[unmerged] = p_high[unmerged]
        v_radius[unmerged] = p_radius[unmerged]

        collide_bit = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        for group, delta in zip(self._consolidation.groups, group_deltas, strict=True):
            active = list(group.active_slots)
            disabled = list(group.disabled_slots)
            v_flags[active] = p_flags[active]
            v_flags[disabled] = p_flags[disabled] & ~collide_bit
            v_xforms[active] = delta

        fabric_model.shape_flags.assign(v_flags)
        fabric_model.shape_transform.assign(v_xforms)
        fabric_model.shape_scale.assign(v_scales)
        fabric_model.shape_collision_aabb_lower.assign(v_low)
        fabric_model.shape_collision_aabb_upper.assign(v_high)
        fabric_model.shape_collision_radius.assign(v_radius)
        self.collision_model.shape_flags.assign(fabric_model.shape_flags)
        return False

    def _rebuild_consolidated_views(self):
        fabric_model = self.fabric.model
        fabric_overrides = fabric_model.overrides
        collision_overrides = self.collision_model.overrides
        for name in _CONSOLIDATED_SHAPE_ATTRS:
            if name in fabric_overrides:
                delattr(fabric_model, name)
            if name in collision_overrides:
                delattr(self.collision_model, name)
        self._consolidation = _consolidate_fabric_convex_shapes(
            self.model, fabric_model, self.collision_model
        )
        self.collision_model.shape_flags = wp.clone(fabric_model.shape_flags)
        self._build_pipeline()


def configure_cloth_contact(model, cloths, materials):
    """Assign VBD contact coefficients and preserve source rigid friction."""
    shape_friction, contact = model.shape_material_mu, ()
    model.soft_contact_ke = SOFT_CONTACT_KE
    if materials:
        ((model.soft_contact_ke, damping),) = set(material[4:] for material in materials)
        if damping is not None:
            model.soft_contact_kd = damping
        if len(set(materials)) > 1:
            contact = (
                max(material[1] for material in materials),
                max(material[2] for material in materials),
                max(material[3] for material in materials),
            )
            ids = np.full(model.particle_count, -1, dtype=np.int32)
            for cloth_id, (_, (span, _, _)) in enumerate(cloths):
                ids[span] = cloth_id
            rows = [(mu, mu, distance, reach, rest) for mu, distance, reach, rest, _, _ in materials]
            model.particle_contact_material_id = wp.array(ids, dtype=int, device=model.device)
            model.particle_contact_material_properties = wp.array(
                rows, dtype=float, ndim=2, device=model.device
            )
            return shape_friction, contact
        friction, margin, gap, exclusion = materials[0][:4]
        contact = margin, gap, exclusion
        model.particle_mu = model.soft_contact_mu = friction
        # ADMM takes a geometric mean; solver views retain the source material.
        shape_friction = wp.clone(model.shape_material_mu)
        wp.launch(
            coupled_friction,
            dim=model.shape_count,
            inputs=[shape_friction, float(model.particle_mu)],
            outputs=[model.shape_material_mu],
            device=model.device,
        )
    return shape_friction, contact


def articulated_vbd_solver(model, robot_bodies, robot_solver, material_solver):
    """Exchange contact wrenches between driven articulations and VBD materials."""
    robot_members = set(robot_bodies)
    material_bodies = [b for b in range(model.body_count) if b not in robot_members]
    robot_mask = [child in robot_members for child in model.joint_child.numpy()]
    robot_joints = [j for j, owned in enumerate(robot_mask) if owned]
    material_joints = [j for j, owned in enumerate(robot_mask) if not owned]
    # Coupled reset restores link poses from the entry views. Evaluate the robot's
    # configured home while building the views, then restore model.body_q to the USD
    # authored rest pose expected by RtxRenderer.
    rest_q = wp.clone(model.body_q)
    rest_qd = wp.clone(model.body_qd)
    newton.eval_fk(
        model,
        model.joint_q,
        model.joint_qd,
        model,
        joint_mask=wp.array(robot_mask, dtype=bool, device=model.device),
    )
    entries = [
        SolverCoupledProxy.Entry("robot", robot_solver, bodies=robot_bodies, joints=robot_joints),
        SolverCoupledProxy.Entry(
            "rigid",
            material_solver,
            bodies=material_bodies,
            joints=material_joints,
            particles=range(model.particle_count),
        ),
    ]
    proxy = SolverCoupledProxy.Proxy(
        source="robot", destination="rigid", bodies=robot_bodies, mode="staggered"
    )
    try:
        return SolverCoupledProxy(model, entries=entries, coupling=SolverCoupledProxy.Config(proxies=[proxy]))
    finally:
        model.body_q.assign(rest_q)
        model.body_qd.assign(rest_qd)


def coupled_solver(
    model,
    rigid,
    cloths,
    cloth_count,
    *,
    has_fluid,
    reserve_mpm_grid=True,
    cloth_contact,
    deformable_iterations,
    deformable_block_initialization=False,
    deformable_self_contact_capacity=VBD_SELF_CONTACT_CAPACITY,
    soft_contact_max,
    shape_friction,
    contact_capacity,
    mpm_stride=None,
    mpm_project_outside=True,
    mpm_iterations=50,
    mpm_strain_basis=None,
    mpm_critical_fraction=None,
    mpm_volume_recovery_time=None,
    mpm_integration_scheme=None,
    physics_dt=None,
):
    # Newton 1.8 omits zero-row tendon attributes, but constraint projection in
    # non-compact views still needs the tendon domain referenced by equality rows.
    tendon_frequency = "mujoco:tendon"
    if model.get_custom_frequency_count(tendon_frequency) == 0 and not hasattr(model.mujoco, "tendon_world"):
        model.add_attribute(
            "tendon_world",
            wp.empty(0, dtype=wp.int32, device=model.device),
            tendon_frequency,
            assignment=newton.Model.AttributeAssignment.MODEL,
            namespace="mujoco",
            references=newton.Model.AttributeFrequency.WORLD,
        )

    Coupled = SolverCoupledADMM if cloths else SolverCoupledProxy
    bodies, joints = range(model.body_count), range(model.joint_count)
    entries = []
    if bodies:
        entries.append(Coupled.Entry("rigid", rigid, bodies=bodies, joints=joints))
    if cloths:
        # Leave rigid-owned shapes to two-way ADMM coupling; VBD sees only world-static shapes.
        static_shapes = [i for i, b in enumerate(model.shape_body.numpy()) if b < 0]

        def _clear_dynamic_shapes(view):
            mask = int(
                newton.ShapeFlags.COLLIDE_SHAPES
                | newton.ShapeFlags.COLLIDE_PARTICLES
                | newton.ShapeFlags.HYDROELASTIC
            )
            flags = view.shape_flags.numpy().copy()
            flags[model.shape_body.numpy() >= 0] &= ~mask
            view.shape_flags = wp.array(flags, dtype=int, device=model.device)

        entries.append(
            Coupled.Entry(
                "cloth",
                partial(
                    deformable_solver,
                    cloths=cloths,
                    contact=cloth_contact,
                    shape_friction=shape_friction,
                    contact_capacity=contact_capacity,
                    iterations=deformable_iterations,
                    block_initialization=deformable_block_initialization,
                    self_contact_capacity=deformable_self_contact_capacity,
                ),
                particles=range(cloth_count),
                shapes=static_shapes if bodies else range(model.shape_count),
                configure_view=_clear_dynamic_shapes if bodies and not static_shapes else None,
            )
        )
    if has_fluid:
        entries.append(
            Coupled.Entry(
                "fluid",
                partial(
                    fluid_solver,
                    shape_friction=shape_friction,
                    mpm_stride=mpm_stride,
                    reserve_grid=reserve_mpm_grid,
                    mpm_project_outside=mpm_project_outside,
                    mpm_iterations=mpm_iterations,
                    strain_basis=mpm_strain_basis,
                    critical_fraction=mpm_critical_fraction,
                    volume_recovery_time=mpm_volume_recovery_time,
                    integration_scheme=mpm_integration_scheme,
                ),
                particles=range(cloth_count, model.particle_count),
                in_place=True,
            )
        )
    if cloths:
        coupling = Coupled.Config(
            iterations=5,
            rho=200.0,
            gamma=max(0.001, float(physics_dt)) if physics_dt is not None else 0.001,
            baumgarte=0.5,
            rigid_particle_average_friction=model.particle_contact_material_id is not None,
            soft_contact_max=_validate_soft_contact_max(soft_contact_max),
            soft_contact_gap=_soft_contact_gap(model, cloth_contact),
            contact_pairs=Coupled.auto_detect_contact_pairs(entries),
        )
    elif bodies:
        coupling = Coupled.Config(
            proxies=[
                Coupled.Proxy(
                    source="rigid",
                    destination="fluid",
                    bodies=bodies,
                    mass_scale=MPM_PROXY_MASS_SCALE if mpm_stride is None else SCHEDULED_MPM_PROXY_MASS_SCALE,
                    mode=MPM_PROXY_MODE,
                )
            ]
        )
    else:
        coupling = Coupled.Config(proxies=[])
    return Coupled(model, entries=entries, coupling=coupling)


def project_fluid(solver, out, dt):
    fluid_state = solver.entry_state("fluid", "current")
    if fluid_state.particle_count != out.particle_count:
        # Cloth occupies the prefix of the parent state. The MPM view owns the suffix.
        start = out.particle_count - fluid_state.particle_count
        projected = copy(out)
        projected.particle_q = out.particle_q[start:]
        projected.particle_qd = out.particle_qd[start:]
        out = projected
    # The rigid-to-fluid proxy covers all bodies in parent order. After feedback is
    # harvested, use the actual rigid velocity to extrapolate its step-start pose.
    # The velocity rewound for the MPM solve can move even a world-fixed collider.
    fluid_state = copy(fluid_state)
    if isinstance(solver, newton.solvers.experimental.coupled.SolverCoupledProxy):
        fluid_state.body_qd = out.body_qd
    # Projection is particle-local. Read the gathered (possibly ADMM-corrected) coordinates in place.
    fluid_state.particle_q, fluid_state.particle_qd = out.particle_q, out.particle_qd
    solver.solver("fluid").project_outside(fluid_state, out, dt)


def _validate_soft_contact_max(soft_contact_max, default=None):
    if soft_contact_max is None:
        return default
    if type(soft_contact_max) is not int or soft_contact_max <= 0:
        raise ValueError(f"soft_contact_max must be a positive int, got {soft_contact_max!r}")
    return soft_contact_max


def _soft_contact_gap(model, contact):
    gap = float(contact[1]) if contact else 0.0
    props = getattr(model, "particle_contact_material_properties", None)
    if props is not None and props.shape[0] > 0:
        rows = props.numpy()
        ids = getattr(model, "particle_contact_material_id", None)
        if ids is not None:
            used = ids.numpy()
            valid = used[(used >= 0) & (used < len(rows))]
            if len(valid):
                gap = max(gap, float(np.max(rows[np.unique(valid), 3])))
        else:
            gap = max(gap, float(np.max(rows[:, 3])))
    return gap


def _hull_cache() -> _BoundedHullCache:
    global _HULL_CACHE
    if _HULL_CACHE is None:
        _HULL_CACHE = _BoundedHullCache(FABRIC_HULL_CACHE_SIZE, FABRIC_HULL_CACHE_MAX_BYTES)
    return _HULL_CACHE


def _compound_digest(counts: tuple[int, ...], coords_bytes: bytes) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(np.asarray(counts, dtype=np.int64).tobytes())
    hasher.update(b"|")
    hasher.update(coords_bytes)
    return hasher.digest()


def _aligned_alloc_bytes(size: int) -> int:
    """Round an object allocation size up to 16-byte CPython pymalloc block alignment."""
    return ((size + 15) // 16) * 16


def _array_retained_bytes(arr: np.ndarray) -> int:
    header = sys.getsizeof(arr) if arr.base is not None else max(0, sys.getsizeof(arr) - arr.nbytes)
    return _aligned_alloc_bytes(header) + _aligned_alloc_bytes(arr.nbytes)


def _int_tuple_retained_bytes(values: tuple[int, ...]) -> int:
    total = _aligned_alloc_bytes(sys.getsizeof(values))
    if values:
        bound = max(abs(min(values)), abs(max(values)))
        total += _aligned_alloc_bytes(sys.getsizeof(bound)) * len(values)
    return total


def _cache_entry_bytes(
    counts: tuple[int, ...], coords_bytes: bytes, result, *, digest: bytes | None = None
) -> int:
    key_digest = _compound_digest(counts, coords_bytes) if digest is None else digest
    coords_len = len(coords_bytes)
    shell = _HullCacheEntry(key_digest, counts, coords_len, coords_bytes, result, 0)
    # Include dataclass shell, list slot + allocator alignment margin, key/value containers, and payloads.
    total = (
        _aligned_alloc_bytes(sys.getsizeof(shell))
        + 16
        + _aligned_alloc_bytes(sys.getsizeof(key_digest))
        + _aligned_alloc_bytes(sys.getsizeof(coords_bytes))
        + _int_tuple_retained_bytes(counts)
        + _aligned_alloc_bytes(sys.getsizeof(coords_len))
        + _aligned_alloc_bytes(sys.getsizeof(FABRIC_HULL_CACHE_MAX_BYTES))
    )
    if result is not None:
        total += _aligned_alloc_bytes(sys.getsizeof(result))
        for item in result:
            vf, ff, members = item
            total += (
                _aligned_alloc_bytes(sys.getsizeof(item))
                + _array_retained_bytes(vf)
                + _array_retained_bytes(ff)
                + _int_tuple_retained_bytes(members)
            )
    return total


def _quat_mul(q1, q2):
    """Multiply two xyzw quaternions in float64."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dtype=np.float64,
    )


def _quat_rot_matrix(q):
    qx, qy, qz, qw = (float(v) for v in q)
    return np.array(
        (
            (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)),
            (2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)),
            (2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)),
        ),
        dtype=np.float64,
    )


def _aabb_corners(low, high):
    return np.array(
        (
            (low[0], low[1], low[2]),
            (low[0], low[1], high[2]),
            (low[0], high[1], low[2]),
            (low[0], high[1], high[2]),
            (high[0], low[1], low[2]),
            (high[0], low[1], high[2]),
            (high[0], high[1], low[2]),
            (high[0], high[1], high[2]),
        ),
        dtype=np.float64,
    )


def _rigid_group_delta(orig_xforms, orig_scales, cur_xforms, cur_scales, src_local_low, src_local_high):
    """Return the shared rigid delta if every source AABB corner agrees within 0.5 um, else None."""
    if not (
        np.isfinite(orig_xforms).all()
        and np.isfinite(orig_scales).all()
        and np.isfinite(cur_xforms).all()
        and np.isfinite(cur_scales).all()
        and np.isfinite(src_local_low).all()
        and np.isfinite(src_local_high).all()
    ):
        return None
    if np.array_equal(orig_xforms, cur_xforms) and np.array_equal(orig_scales, cur_scales):
        return np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), dtype=np.float32)
    if not np.allclose(orig_scales, cur_scales, atol=1e-6, rtol=1e-6):
        return None
    p0 = np.asarray(orig_xforms[0, :3], dtype=np.float64)
    q0 = np.asarray(orig_xforms[0, 3:7], dtype=np.float64)
    q0_norm = float(np.linalg.norm(q0))
    pc = np.asarray(cur_xforms[0, :3], dtype=np.float64)
    qc = np.asarray(cur_xforms[0, 3:7], dtype=np.float64)
    qc_norm = float(np.linalg.norm(qc))
    if not (q0_norm >= 1e-12 and qc_norm >= 1e-12):
        return None
    q0 = q0 / q0_norm
    qc = qc / qc_norm
    dq = _quat_mul(qc, np.array((-q0[0], -q0[1], -q0[2], q0[3]), dtype=np.float64))
    dq_norm = float(np.linalg.norm(dq))
    if not (dq_norm >= 1e-12):
        return None
    dq = dq / dq_norm
    dp = pc - (_quat_rot_matrix(dq) @ p0)
    delta_f32 = np.array((dp[0], dp[1], dp[2], dq[0], dq[1], dq[2], dq[3]), dtype=np.float32)
    if not np.isfinite(delta_f32).all():
        return None
    unit_scale = np.ones(3, dtype=np.float64)
    for k in range(len(orig_xforms)):
        corners = _aabb_corners(src_local_low[k], src_local_high[k])
        orig_pts = _transform_shape_points(corners, orig_scales[k], orig_xforms[k])
        pred_pts = _transform_shape_points(orig_pts, unit_scale, delta_f32)
        cur_pts = _transform_shape_points(corners, cur_scales[k], cur_xforms[k])
        diff = pred_pts - cur_pts
        if not np.isfinite(diff).all():
            return None
        disp = float(np.max(np.linalg.norm(diff, axis=1)))
        if not (disp <= FABRIC_RIGID_CORNER_TOL):
            return None
    return delta_f32


def _transform_shape_points(points, scale, xform):
    p = np.asarray(points, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
    return p @ _quat_rot_matrix(xform[3:7]).T + np.asarray(xform[:3], dtype=np.float64)


def _oriented_convex_hull_f32(verts_f32):
    """Build an outward-oriented convex hull directly from float32 vertices and return f64 equations."""
    vf = np.ascontiguousarray(verts_f32, dtype=np.float32)
    v64 = vf.astype(np.float64)
    hull = ConvexHull(v64)
    unique = np.unique(hull.simplices)
    remap = np.full(len(v64), -1, dtype=np.int32)
    remap[unique] = np.arange(len(unique), dtype=np.int32)
    out_verts = np.ascontiguousarray(vf[unique], dtype=np.float32)
    out_faces = np.ascontiguousarray(remap[hull.simplices], dtype=np.int32)
    eqs = np.ascontiguousarray(hull.equations, dtype=np.float64)
    u64 = out_verts.astype(np.float64)
    v0 = u64[out_faces[:, 0]]
    normals = np.cross(u64[out_faces[:, 1]] - v0, u64[out_faces[:, 2]] - v0)
    flip = np.einsum("ij,ij->i", normals, eqs[:, :3]) < 0.0
    if np.any(flip):
        out_faces[flip] = out_faces[flip][:, (0, 2, 1)]
    return out_verts, out_faces, eqs, float(hull.volume)


def _max_inward_violation(verts_f32, faces_f32, eqs_f32, source_verts_list) -> float:
    """Return error-bounded upper limit on max(n @ v + d) of source vertices vs f32 hull (fail-closed)."""
    v64 = np.asarray(verts_f32, dtype=np.float64)
    eqs = np.asarray(eqs_f32, dtype=np.float64)
    if (
        len(faces_f32) < 4
        or len(eqs) < 4
        or len(faces_f32) != len(eqs)
        or not np.isfinite(v64).all()
        or not np.isfinite(eqs).all()
    ):
        return np.inf
    eq_n = eqs[:, :3]
    eq_d = eqs[:, 3]
    eq_lens = np.linalg.norm(eq_n, axis=1)
    if not np.all(np.abs(eq_lens - 1.0) <= 1e-6):
        return np.inf

    v0 = v64[faces_f32[:, 0]]
    e1 = v64[faces_f32[:, 1]] - v0
    e2 = v64[faces_f32[:, 2]] - v0
    normals = np.cross(e1, e2)
    lens = np.linalg.norm(normals, axis=1)
    if not np.all(lens > 0.0) or not np.isfinite(lens).all():
        return np.inf
    eps64 = float(np.finfo(np.float64).eps)
    area_scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    err_n = 32.0 * eps64 * area_scale / lens
    if not np.isfinite(err_n).all() or np.any(err_n > 1e-4):
        return np.inf
    tri_n = normals / lens[:, None]
    if not np.all(np.einsum("ij,ij->i", tri_n, eq_n) > 0.999):
        return np.inf
    tri_d = -np.einsum("ij,ij->i", tri_n, v0)
    v0_norm = np.linalg.norm(v0, axis=1)
    v0_abs_dot = np.einsum("ij,ij->i", np.abs(tri_n), np.abs(v0))
    abs_eq_n = np.abs(eq_n)
    abs_eq_d = np.abs(eq_d)
    abs_tri_n = np.abs(tri_n)
    abs_tri_d = np.abs(tri_d)

    worst = -np.inf
    for pts in source_verts_list:
        if len(pts) == 0:
            continue
        if not np.isfinite(pts).all():
            return np.inf
        for p_start in range(0, len(pts), 256):
            chunk = pts[p_start : p_start + 256]
            abs_chunk = np.abs(chunk)
            p_norm = np.linalg.norm(chunk, axis=1)
            for f_start in range(0, len(eqs), 256):
                f_stop = f_start + 256
                fn = eq_n[f_start:f_stop]
                fd = eq_d[f_start:f_stop]
                err_eq = 32.0 * eps64 * (abs_chunk @ abs_eq_n[f_start:f_stop].T + abs_eq_d[f_start:f_stop])
                upper = chunk @ fn.T + fd + err_eq
                if not np.isfinite(upper).all():
                    return np.inf
                val = float(np.max(upper))
                if val > worst:
                    worst = val
            for f_start in range(0, len(tri_n), 256):
                f_stop = f_start + 256
                tn = tri_n[f_start:f_stop]
                td = tri_d[f_start:f_stop]
                en = err_n[f_start:f_stop]
                err_tri = (p_norm[:, None] + v0_norm[None, f_start:f_stop]) * en[None, :] + 32.0 * eps64 * (
                    abs_chunk @ abs_tri_n[f_start:f_stop].T
                    + v0_abs_dot[None, f_start:f_stop]
                    + abs_tri_d[None, f_start:f_stop]
                )
                upper = chunk @ tn.T + td + err_tri
                if not np.isfinite(upper).all():
                    return np.inf
                val = float(np.max(upper))
                if val > worst:
                    worst = val
    return np.inf if not math.isfinite(worst) else worst


def _dedup_unit_normals(normals):
    """Deduplicate nearly identical unit normals without hash tables."""
    arr = np.asarray(normals, dtype=np.float64)
    if len(arr) == 0:
        return np.empty((0, 3), dtype=np.float64)
    lens = np.linalg.norm(arr, axis=1)
    valid = lens > 1e-12
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    u = arr[valid] / lens[valid, None]
    n = len(u)
    if n <= 512:
        gram = u @ u.T
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if keep[i]:
                keep[i + 1 :] &= gram[i, i + 1 :] <= 1.0 - 1e-9
        return np.ascontiguousarray(u[keep], dtype=np.float64)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if keep[i]:
            dots = u[i + 1 :] @ u[i]
            keep[i + 1 :] &= dots <= 1.0 - 1e-9
    return np.ascontiguousarray(u[keep], dtype=np.float64)


def _build_contained_f32_hull(cand_verts64, source_verts_list, base_normals=None):
    """Build a float32 hull strictly containing all exact float64 source vertices (<= -2 um inward)."""
    try:
        vf, ff, eqs, vol = _oriented_convex_hull_f32(np.asarray(cand_verts64, dtype=np.float32))
    except QhullError:
        vf = None
    if (
        vf is not None
        and _max_inward_violation(vf, ff, eqs, source_verts_list) <= -FABRIC_INWARD_SAFETY_MARGIN
    ):
        return vf, ff, eqs, vol

    pts64 = np.asarray(cand_verts64, dtype=np.float64)
    try:
        hull64 = ConvexHull(pts64)
    except QhullError:
        return None
    interior = pts64[np.unique(hull64.simplices)].mean(axis=0)
    normals = (
        np.asarray(base_normals, dtype=np.float64)
        if base_normals is not None
        else _dedup_unit_normals(hull64.equations[:, :3])
    )
    for margin in FABRIC_CONTAINMENT_MARGINS:
        pushed_verts = None
        if len(normals) >= 4:
            offsets = np.empty(len(normals), dtype=np.float64)
            for idx, n in enumerate(normals):
                sup = float(np.max(pts64 @ n))
                for src_pts in source_verts_list:
                    s_val = float(np.max(src_pts @ n))
                    if s_val > sup:
                        sup = s_val
                offsets[idx] = -sup - margin
            if float(np.max(normals @ interior + offsets)) < -1e-9:
                planes = np.column_stack((normals, offsets))
                try:
                    hs = HalfspaceIntersection(planes, interior)
                    if len(hs.intersections) >= 4 and np.all(np.isfinite(hs.intersections)):
                        pushed_verts = hs.intersections
                except QhullError:
                    pushed_verts = None
        if pushed_verts is None:
            min_depth = -float(np.max(hull64.equations[:, :3] @ interior + hull64.equations[:, 3]))
            if min_depth > 1e-7:
                scale = 1.0 + margin / min_depth
                if scale <= 1.05:
                    pushed_verts = interior + scale * (pts64 - interior)
        if pushed_verts is None:
            continue
        try:
            vf, ff, eqs, vol = _oriented_convex_hull_f32(np.asarray(pushed_verts, dtype=np.float32))
        except QhullError:
            continue
        if _max_inward_violation(vf, ff, eqs, source_verts_list) <= -FABRIC_INWARD_SAFETY_MARGIN:
            return vf, ff, eqs, vol
    return None


def _point_to_triangles_dist2(px, py, pz, ax, ay, az, abx, aby, abz, acx, acy, acz, abab, abac, acac):
    """Exact squared Euclidean distance from (px, py, pz) to each triangle (a, a+ab, a+ac)."""
    apx = px - ax
    apy = py - ay
    apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    d3 = d1 - abab
    d4 = d2 - abac
    d5 = d1 - abac
    d6 = d2 - acac

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-30, denom, 1.0)
    u = vb / safe_denom
    v = vc / safe_denom

    num_bc = d4 - d3
    den_bc = num_bc + (d5 - d6)
    e_bc = (va <= 0.0) & (num_bc >= 0.0) & ((d5 - d6) >= 0.0) & (den_bc > 1e-30)
    w_bc = np.where(e_bc, num_bc / np.where(e_bc, den_bc, 1.0), 0.0)
    u = np.where(e_bc, 1.0 - w_bc, u)
    v = np.where(e_bc, w_bc, v)

    den_ac = d2 - d6
    e_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (den_ac > 1e-30)
    u = np.where(e_ac, 0.0, u)
    v = np.where(e_ac, d2 / np.where(e_ac, den_ac, 1.0), v)

    den_ab = d1 - d3
    e_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (den_ab > 1e-30)
    u = np.where(e_ab, d1 / np.where(e_ab, den_ab, 1.0), u)
    v = np.where(e_ab, 0.0, v)

    r_c = (d6 >= 0.0) & (d5 <= d6)
    u = np.where(r_c, 0.0, u)
    v = np.where(r_c, 1.0, v)

    r_b = (d3 >= 0.0) & (d4 <= d3)
    u = np.where(r_b, 1.0, u)
    v = np.where(r_b, 0.0, v)

    r_a = (d1 <= 0.0) & (d2 <= 0.0)
    u = np.where(r_a, 0.0, u)
    v = np.where(r_a, 0.0, v)

    dx = apx - u * abx - v * acx
    dy = apy - u * aby - v * acy
    dz = apz - u * abz - v * acz
    return dx * dx + dy * dy + dz * dz


def _point_to_tri_dist2_scalar(
    px, py, pz, ax, ay, az, abx, aby, abz, acx, acy, acz, abab, abac, acac
) -> float:
    """Exact squared Euclidean distance from (px, py, pz) to one 3D triangle (zero NumPy allocation)."""
    apx = px - ax
    apy = py - ay
    apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz

    d3 = d1 - abab
    d4 = d2 - abac
    if d3 >= 0.0 and d4 <= d3:
        dx = apx - abx
        dy = apy - aby
        dz = apz - abz
        return dx * dx + dy * dy + dz * dz

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and (d1 - d3) > 1e-30:
        v = d1 / (d1 - d3)
        dx = apx - v * abx
        dy = apy - v * aby
        dz = apz - v * abz
        return dx * dx + dy * dy + dz * dz

    d5 = d1 - abac
    d6 = d2 - acac
    if d6 >= 0.0 and d5 <= d6:
        dx = apx - acx
        dy = apy - acy
        dz = apz - acz
        return dx * dx + dy * dy + dz * dz

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and (d2 - d6) > 1e-30:
        w = d2 / (d2 - d6)
        dx = apx - w * acx
        dy = apy - w * acy
        dz = apz - w * acz
        return dx * dx + dy * dy + dz * dz

    va = d3 * d6 - d5 * d4
    num_bc = d4 - d3
    den_bc = num_bc + (d5 - d6)
    if va <= 0.0 and num_bc >= 0.0 and (d5 - d6) >= 0.0 and den_bc > 1e-30:
        w = num_bc / den_bc
        u = 1.0 - w
        dx = apx - u * abx - w * acx
        dy = apy - u * aby - w * acy
        dz = apz - u * abz - w * acz
        return dx * dx + dy * dy + dz * dz

    denom = va + vb + vc
    if abs(denom) <= 1e-30:
        return apx * apx + apy * apy + apz * apz
    u = vb / denom
    v = vc / denom
    dx = apx - u * abx - v * acx
    dy = apy - u * aby - v * acy
    dz = apz - u * abz - v * acz
    return dx * dx + dy * dy + dz * dz


def _point_to_hull_dist2(p, hull: _SourceHull, best_d2: float, accept_d2: float = -1.0) -> float:
    """Exact squared Euclidean distance from point p to convex hull, pruned by best_d2.

    When ``accept_d2 >= 0``, returns early with a valid upper bound <= ``accept_d2`` as soon as any
    facet triangle proves ``dist(p, hull)^2 <= accept_d2``.
    """
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    dx = hull.lo0 - px if px < hull.lo0 else (px - hull.hi0 if px > hull.hi0 else 0.0)
    dy = hull.lo1 - py if py < hull.lo1 else (py - hull.hi1 if py > hull.hi1 else 0.0)
    dz = hull.lo2 - pz if pz < hull.lo2 else (pz - hull.hi2 if pz > hull.hi2 else 0.0)
    if dx * dx + dy * dy + dz * dz >= best_d2:
        return best_d2
    eq_n = hull.eq_n
    eq_d = hull.eq_d
    n_faces = len(eq_d)
    if n_faces <= 512:
        h_vals = eq_n @ p + eq_d
        f_best = int(np.argmax(h_vals))
        max_h = float(h_vals[f_best])
        if max_h <= 0.0:
            return 0.0
        max_h2 = max_h * max_h
        if max_h2 >= best_d2:
            return best_d2
        # Check most-violated facet first: triangle <= hull gives an exact upper bound, and matching
        # max_h^2 proves exact optimality with zero further facet work.
        ax, ay, az = hull.tri_ax, hull.tri_ay, hull.tri_az
        abx, aby, abz = hull.tri_abx, hull.tri_aby, hull.tri_abz
        acx, acy, acz = hull.tri_acx, hull.tri_acy, hull.tri_acz
        abab, abac, acac = hull.tri_abab, hull.tri_abac, hull.tri_acac
        d2_best = _point_to_tri_dist2_scalar(
            px,
            py,
            pz,
            float(ax[f_best]),
            float(ay[f_best]),
            float(az[f_best]),
            float(abx[f_best]),
            float(aby[f_best]),
            float(abz[f_best]),
            float(acx[f_best]),
            float(acy[f_best]),
            float(acz[f_best]),
            float(abab[f_best]),
            float(abac[f_best]),
            float(acac[f_best]),
        )
        if d2_best <= max_h2 + 1e-18 or (accept_d2 >= 0.0 and d2_best <= accept_d2):
            return d2_best if d2_best < best_d2 else best_d2
        cur = d2_best if d2_best < best_d2 else best_d2
        vis = np.flatnonzero(h_vals > -1e-12)
        n_vis = len(vis)
        if n_vis <= 1:
            return cur
        if n_vis <= 16:
            for idx in vis.tolist():
                if idx == f_best:
                    continue
                d2 = _point_to_tri_dist2_scalar(
                    px,
                    py,
                    pz,
                    float(ax[idx]),
                    float(ay[idx]),
                    float(az[idx]),
                    float(abx[idx]),
                    float(aby[idx]),
                    float(abz[idx]),
                    float(acx[idx]),
                    float(acy[idx]),
                    float(acz[idx]),
                    float(abab[idx]),
                    float(abac[idx]),
                    float(acac[idx]),
                )
                if d2 < cur:
                    cur = d2
                    if cur <= max_h2 + 1e-18 or (accept_d2 >= 0.0 and cur <= accept_d2):
                        return cur
            return cur
        d2 = float(
            _point_to_triangles_dist2(
                px,
                py,
                pz,
                ax[vis],
                ay[vis],
                az[vis],
                abx[vis],
                aby[vis],
                abz[vis],
                acx[vis],
                acy[vis],
                acz[vis],
                abab[vis],
                abac[vis],
                acac[vis],
            ).min()
        )
        return d2 if d2 < cur else cur

    max_h = -np.inf
    for start in range(0, n_faces, 512):
        end = start + 512
        chunk_max = float((eq_n[start:end] @ p + eq_d[start:end]).max())
        if chunk_max > max_h:
            max_h = chunk_max
    if max_h <= 0.0:
        return 0.0
    if max_h * max_h >= best_d2:
        return best_d2
    cur_best = best_d2
    for start in range(0, n_faces, 512):
        end = start + 512
        d2 = float(
            _point_to_triangles_dist2(
                px,
                py,
                pz,
                hull.tri_ax[start:end],
                hull.tri_ay[start:end],
                hull.tri_az[start:end],
                hull.tri_abx[start:end],
                hull.tri_aby[start:end],
                hull.tri_abz[start:end],
                hull.tri_acx[start:end],
                hull.tri_acy[start:end],
                hull.tri_acz[start:end],
                hull.tri_abab[start:end],
                hull.tri_abac[start:end],
                hull.tri_acac[start:end],
            ).min()
        )
        if d2 < cur_best:
            cur_best = d2
            if accept_d2 >= 0.0 and cur_best <= accept_d2:
                return cur_best
    return cur_best


def _point_within_union(p, member_ids, src_hulls, tol2: float, hint_k=-1) -> bool:
    """Return True iff exact dist_Euclid(p, union(H_k))^2 <= tol2 (early-exits on first covering facet)."""
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    limit = tol2 + 1e-18
    if hint_k >= 0:
        h = src_hulls[hint_k]
        if (
            h.lo0 <= px <= h.hi0
            and h.lo1 <= py <= h.hi1
            and h.lo2 <= pz <= h.hi2
            and float((h.eq_n @ p + h.eq_d).max()) <= 0.0
        ):
            return True
    for k in member_ids:
        if k == hint_k:
            continue
        h = src_hulls[k]
        if (
            h.lo0 <= px <= h.hi0
            and h.lo1 <= py <= h.hi1
            and h.lo2 <= pz <= h.hi2
            and float((h.eq_n @ p + h.eq_d).max()) <= 0.0
        ):
            return True
    if hint_k >= 0 and _point_to_hull_dist2(p, src_hulls[hint_k], limit, accept_d2=tol2) <= tol2:
        return True
    for k in member_ids:
        if k != hint_k and _point_to_hull_dist2(p, src_hulls[k], limit, accept_d2=tol2) <= tol2:
            return True
    return False


def _point_to_union_dist(p, member_ids, src_hulls, hint_k=-1, max_d2: float = np.inf):
    """Return exact (dist_euclid, closest_member_id) within sqrt(max_d2), or (>sqrt(max_d2), -1)."""
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    # Pass 1: zero-triangle-work interior containment check (returns 0.0 immediately if inside any hull).
    if hint_k >= 0:
        h = src_hulls[hint_k]
        if (
            h.lo0 <= px <= h.hi0
            and h.lo1 <= py <= h.hi1
            and h.lo2 <= pz <= h.hi2
            and float((h.eq_n @ p + h.eq_d).max()) <= 0.0
        ):
            return 0.0, hint_k
    for k in member_ids:
        if k == hint_k:
            continue
        h = src_hulls[k]
        if (
            h.lo0 <= px <= h.hi0
            and h.lo1 <= py <= h.hi1
            and h.lo2 <= pz <= h.hi2
            and float((h.eq_n @ p + h.eq_d).max()) <= 0.0
        ):
            return 0.0, k

    # Pass 2: exact Euclidean distance tightly pruned by best_d2 <= max_d2.
    best_d2 = max_d2
    best_k = -1
    if hint_k >= 0:
        d2 = _point_to_hull_dist2(p, src_hulls[hint_k], best_d2)
        if d2 < best_d2:
            best_d2 = d2
            best_k = hint_k
            if best_d2 == 0.0:
                return 0.0, best_k
    for k in member_ids:
        if k == hint_k:
            continue
        d2 = _point_to_hull_dist2(p, src_hulls[k], best_d2)
        if d2 < best_d2:
            best_d2 = d2
            best_k = k
            if best_d2 == 0.0:
                return 0.0, best_k
    if best_k < 0:
        return math.sqrt(max_d2) + 1.0 if math.isfinite(max_d2) else np.inf, -1
    return math.sqrt(best_d2), best_k


def _point_cover_mask_and_dist(p, member_ids, src_hulls, tol2: float, *, need_dist: bool = False):
    """Return (bitmask of members within sqrt(tol2) of p, exact/upper-bound min dist if mask != 0)."""
    limit = tol2 + 1e-18
    accept = -1.0 if need_dist else tol2
    mask = 0
    best_d2 = limit
    for bit, k in enumerate(member_ids):
        d2 = _point_to_hull_dist2(p, src_hulls[k], limit, accept_d2=accept)
        if d2 <= tol2:
            mask |= 1 << bit
            if d2 < best_d2:
                best_d2 = d2
    return mask, (math.sqrt(best_d2) if mask else np.inf)


def _certify_hull_within_tolerance(verts_f32, faces_f32, member_ids, src_hulls, tol: float) -> bool:
    """Prove sup_{x in E_f32} dist_Euclid(x, union(H_k)) <= tol over the full 3D solid via B&B."""
    eff_tol = tol - FABRIC_OUTWARD_RIGID_RESERVE
    if eff_tol <= 0.0:
        return False
    eff_tol2 = eff_tol * eff_tol
    v64 = np.asarray(verts_f32, dtype=np.float64)
    n_verts = len(v64)
    v_masks = [0] * n_verts
    all_mask = (1 << len(member_ids)) - 1

    for i in range(n_verts):
        m, _ = _point_cover_mask_and_dist(v64[i], member_ids, src_hulls, eff_tol2)
        if m == 0:
            return False
        v_masks[i] = m
        all_mask &= m

    # Convexity shortcut: H_k (+) B(0, tol) is convex, so one shared covering hull certifies the full solid.
    if all_mask != 0:
        return True

    origin = v64.mean(axis=0)
    m_o, d_o = _point_cover_mask_and_dist(origin, member_ids, src_hulls, eff_tol2, need_dist=True)
    if m_o == 0:
        return False
    max_r = float(np.max(np.linalg.norm(v64 - origin, axis=1)))
    if d_o + max_r <= eff_tol:
        return True

    # Fast bridging-edge and face-centroid witness pass rejects invalid merges before building the tet queue.
    checked_edges = set()
    for i0, i1, i2 in faces_f32:
        m0, m1, m2 = v_masks[i0], v_masks[i1], v_masks[i2]
        if (m0 & m1 & m2) != 0:
            continue
        for a_i, b_i, ma, mb in ((i0, i1, m0, m1), (i1, i2, m1, m2), (i2, i0, m2, m0)):
            if (ma & mb) != 0:
                continue
            ekey = (a_i, b_i) if a_i < b_i else (b_i, a_i)
            if ekey in checked_edges:
                continue
            checked_edges.add(ekey)
            mid = 0.5 * (v64[a_i] + v64[b_i])
            if not _point_within_union(mid, member_ids, src_hulls, eff_tol2):
                return False
        fc = (v64[i0] + v64[i1] + v64[i2]) / 3.0
        if not _point_within_union(fc, member_ids, src_hulls, eff_tol2):
            return False

    heap = []
    seq = 0

    def _enqueue_tet(pts4, ms4) -> bool | None:
        nonlocal seq
        # Exact Rule 1 (O(1) bitwise AND): if all 4 vertices share a covering hull, tet is certified.
        if (ms4[0] & ms4[1] & ms4[2] & ms4[3]) != 0:
            return True
        c = 0.25 * (pts4[0] + pts4[1] + pts4[2] + pts4[3])
        d_c, k_c = _point_to_union_dist(c, member_ids, src_hulls, max_d2=eff_tol2 + 1e-18)
        if k_c < 0 or d_c > eff_tol:
            return False
        cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
        r2 = 0.0
        for pt in pts4:
            dx = float(pt[0]) - cx
            dy = float(pt[1]) - cy
            dz = float(pt[2]) - cz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > r2:
                r2 = d2
        r = math.sqrt(r2)
        if d_c + r <= eff_tol:
            return True
        heapq.heappush(heap, (-(d_c + r), -r, seq, pts4, ms4))
        seq += 1
        return None

    for i0, i1, i2 in faces_f32:
        pts4 = (origin, v64[i0], v64[i1], v64[i2])
        ms4 = (m_o, v_masks[i0], v_masks[i1], v_masks[i2])
        if _enqueue_tet(pts4, ms4) is False:
            return False

    evals = 0
    while heap:
        if evals >= FABRIC_CERT_MAX_NODES:
            return False
        evals += 1
        _, _, _, pts4, ms4 = heapq.heappop(heap)
        best_all_e = 0
        best_all_l2 = -1.0
        best_cross_e = -1
        best_cross_l2 = -1.0
        for e_idx, (a_i, b_i) in enumerate(_TET_EDGES):
            pa, pb = pts4[a_i], pts4[b_i]
            dx = float(pb[0]) - float(pa[0])
            dy = float(pb[1]) - float(pa[1])
            dz = float(pb[2]) - float(pa[2])
            l2 = dx * dx + dy * dy + dz * dz
            if l2 > best_all_l2:
                best_all_l2 = l2
                best_all_e = e_idx
            if (ms4[a_i] & ms4[b_i]) == 0 and l2 > best_cross_l2:
                best_cross_l2 = l2
                best_cross_e = e_idx
        split_e = best_cross_e if (best_cross_e >= 0 and best_cross_l2 >= 0.04 * best_all_l2) else best_all_e
        ea, eb = _TET_EDGES[split_e]
        ec, ed = _TET_OTHERS[split_e]
        mid = 0.5 * (pts4[ea] + pts4[eb])
        m_mid, _ = _point_cover_mask_and_dist(mid, member_ids, src_hulls, eff_tol2)
        if m_mid == 0:
            return False
        if _enqueue_tet((pts4[ea], mid, pts4[ec], pts4[ed]), (ms4[ea], m_mid, ms4[ec], ms4[ed])) is False:
            return False
        if _enqueue_tet((mid, pts4[eb], pts4[ec], pts4[ed]), (m_mid, ms4[eb], ms4[ec], ms4[ed])) is False:
            return False
    return True


def _segment_closest_to_origin(a, b):
    ab = b - a
    ab2 = float(ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2])
    if ab2 <= 1e-30:
        return a, (0,), (1.0,)
    t = -float(a[0] * ab[0] + a[1] * ab[1] + a[2] * ab[2]) / ab2
    if t <= 0.0:
        return a, (0,), (1.0,)
    if t >= 1.0:
        return b, (1,), (1.0,)
    return a + t * ab, (0, 1), (1.0 - t, t)


def _triangle_closest_to_origin(a, b, c):
    ab = b - a
    ac = c - a
    ap = -a
    d1 = float(ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2])
    d2 = float(ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2])
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (0,), (1.0,)

    bp = -b
    d3 = float(ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2])
    d4 = float(ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2])
    if d3 >= 0.0 and d4 <= d3:
        return b, (1,), (1.0,)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and (d1 - d3) > 1e-30:
        v = d1 / (d1 - d3)
        return a + v * ab, (0, 1), (1.0 - v, v)

    cp = -c
    d5 = float(ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2])
    d6 = float(ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2])
    if d6 >= 0.0 and d5 <= d6:
        return c, (2,), (1.0,)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and (d2 - d6) > 1e-30:
        w = d2 / (d2 - d6)
        return a + w * ac, (0, 2), (1.0 - w, w)

    va = d3 * d6 - d5 * d4
    num_bc = d4 - d3
    den_bc = num_bc + (d5 - d6)
    if va <= 0.0 and num_bc >= 0.0 and (d5 - d6) >= 0.0 and den_bc > 1e-30:
        w = num_bc / den_bc
        return b + w * (c - b), (1, 2), (1.0 - w, w)

    denom = va + vb + vc
    if abs(denom) <= 1e-30:
        pts3 = (a, b, c)
        best_d2 = np.inf
        best_res = (a, (0,), (1.0,))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            w_e, idx_e, wt_e = _segment_closest_to_origin(pts3[i], pts3[j])
            d2 = float(w_e[0] * w_e[0] + w_e[1] * w_e[1] + w_e[2] * w_e[2])
            if d2 < best_d2:
                best_d2 = d2
                edge_map = (i, j)
                best_res = (w_e, tuple(edge_map[k] for k in idx_e), wt_e)
        return best_res
    v = vb / denom
    w = vc / denom
    u = 1.0 - v - w
    return u * a + v * b + w * c, (0, 1, 2), (u, v, w)


def _simplex_closest_to_origin(pts, max_gap2: float):
    k = len(pts)
    if k == 1:
        return pts[0], (0,), (1.0,)
    if k == 2:
        return _segment_closest_to_origin(pts[0], pts[1])
    if k == 3:
        return _triangle_closest_to_origin(pts[0], pts[1], pts[2])
    s0, s1, s2, s3 = pts
    mat = np.column_stack((s1 - s0, s2 - s0, s3 - s0))
    det = float(np.linalg.det(mat))
    if abs(det) > 1e-30:
        try:
            sol = np.linalg.solve(mat, -s0)
        except np.linalg.LinAlgError:
            sol = None
        if sol is not None and np.isfinite(sol).all():
            l0 = 1.0 - float(sol[0] + sol[1] + sol[2])
            ls = (l0, float(sol[0]), float(sol[1]), float(sol[2]))
            if min(ls) >= -1e-12:
                clamped = [max(0.0, v) for v in ls]
                s_sum = sum(clamped)
                if s_sum > 0.0:
                    weights = tuple(v / s_sum for v in clamped)
                    w = weights[0] * s0 + weights[1] * s1 + weights[2] * s2 + weights[3] * s3
                    if float(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) <= max_gap2:
                        return w, (0, 1, 2, 3), weights
    best_d2 = np.inf
    best_res = (s0, (0,), (1.0,))
    for f0, f1, f2 in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        w_f, idx_f, wt_f = _triangle_closest_to_origin(pts[f0], pts[f1], pts[f2])
        d2 = float(w_f[0] * w_f[0] + w_f[1] * w_f[1] + w_f[2] * w_f[2])
        if d2 < best_d2:
            best_d2 = d2
            fmap = (f0, f1, f2)
            best_res = (w_f, tuple(fmap[i] for i in idx_f), wt_f)
    return best_res


def _hulls_touch(verts_a: np.ndarray, verts_b: np.ndarray, max_gap: float) -> bool:
    """Return True iff exact Euclidean distance between conv(verts_a) and conv(verts_b) <= max_gap."""
    max_gap2 = max_gap * max_gap
    d = verts_a.mean(axis=0) - verts_b.mean(axis=0)
    if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= 1e-30:
        d = np.array((1.0, 0.0, 0.0), dtype=np.float64)

    def _support(direction):
        pa = verts_a[int(np.argmax(verts_a @ direction))]
        pb = verts_b[int(np.argmin(verts_b @ direction))]
        return pa - pb, pa, pb

    simplex = [_support(d)]
    for _ in range(32):
        _, keep_idx, weights = _simplex_closest_to_origin([item[0] for item in simplex], max_gap2)
        simplex = [simplex[i] for i in keep_idx]
        wa = np.zeros(3, dtype=np.float64)
        wb = np.zeros(3, dtype=np.float64)
        for wt, (_, pa, pb) in zip(weights, simplex, strict=True):
            wa += wt * pa
            wb += wt * pb
        diff = wa - wb
        dist2 = float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
        if dist2 <= max_gap2:
            return True
        dist = math.sqrt(dist2)
        s, pa, pb = _support(-diff)
        # Every x in conv(A) - conv(B) satisfies diff . x >= diff . s, so dist(A, B) >= (diff . s) / ||diff||.
        sep_dot = float(diff[0] * s[0] + diff[1] * s[1] + diff[2] * s[2])
        if sep_dot > max_gap * dist:
            return False
        if dist2 - sep_dot <= 1e-18 * (dist2 + 1.0):
            return False
        for existing, _, _ in simplex:
            dx = float(s[0] - existing[0])
            dy = float(s[1] - existing[1])
            dz = float(s[2] - existing[2])
            if dx * dx + dy * dy + dz * dz <= 1e-24:
                return False
        simplex.append((s, pa, pb))
    return False


def _touching_aabb_pairs(mins, maxs, gap):
    """Stream touching AABB pairs via 1D SAP with strict O(N) per-hull and total pair budgets."""
    n = len(mins)
    if n < 2:
        return [], False
    max_pairs = max(256, FABRIC_MAX_CANDIDATE_PAIRS_PER_HULL * n)
    axis = int(np.argmax(np.var(0.5 * (mins + maxs), axis=0)))
    a1, a2 = (axis + 1) % 3, (axis + 2) % 3
    order = np.argsort(mins[:, axis], kind="mergesort")
    m0 = mins[order, axis]
    x0 = maxs[order, axis] + gap
    m1, x1 = mins[order, a1], maxs[order, a1]
    m2, x2 = mins[order, a2], maxs[order, a2]
    deg = np.zeros(n, dtype=np.int32)
    pairs = []
    overflowed = False
    saturated = 0
    chunk = 256
    for pos in range(n - 1):
        if overflowed:
            break
        u = int(order[pos])
        if deg[u] >= FABRIC_MAX_NEIGHBORS_PER_HULL:
            saturated += 1
            if saturated > n // 2:
                overflowed = True
                break
            continue
        end = int(np.searchsorted(m0, x0[pos], side="right"))
        if end <= pos + 1:
            continue
        m1_u, x1_u = m1[pos] - gap, x1[pos] + gap
        m2_u, x2_u = m2[pos] - gap, x2[pos] + gap
        for start in range(pos + 1, end, chunk):
            stop = min(end, start + chunk)
            sl = slice(start, stop)
            hit = (m1_u <= x1[sl]) & (x1_u >= m1[sl]) & (m2_u <= x2[sl]) & (x2_u >= m2[sl])
            if not np.any(hit):
                continue
            for offset in np.flatnonzero(hit):
                v = int(order[start + int(offset)])
                if deg[v] >= FABRIC_MAX_NEIGHBORS_PER_HULL:
                    continue
                if len(pairs) >= max_pairs:
                    overflowed = True
                    break
                pairs.append((u, v) if u < v else (v, u))
                deg[u] += 1
                deg[v] += 1
                if deg[u] >= FABRIC_MAX_NEIGHBORS_PER_HULL:
                    saturated += 1
                    if saturated > n // 2:
                        overflowed = True
                    break
            if deg[u] >= FABRIC_MAX_NEIGHBORS_PER_HULL or overflowed:
                break
    return pairs, overflowed


def _outer_hull_envelope(cluster_verts, base_vf, base_ff, member_ids, src_hulls):
    """Build a strictly certified conservative outer float32 envelope (<= 0.0 inward, <= 4 mm outward)."""
    if len(base_ff) <= 32:
        return base_vf, base_ff
    try:
        hull = ConvexHull(cluster_verts)
    except QhullError:
        return base_vf, base_ff
    eqs = np.ascontiguousarray(hull.equations, dtype=np.float64)
    lo, hi = cluster_verts.min(axis=0), cluster_verts.max(axis=0)
    if np.any(hi - lo < 1e-6):
        return base_vf, base_ff
    interior = cluster_verts.mean(axis=0)
    if float(np.max(eqs[:, :3] @ interior + eqs[:, 3])) >= -1e-7:
        return base_vf, base_ff

    source_verts_list = [src_hulls[k].raw_verts for k in member_ids]
    margin = FABRIC_CONTAINMENT_MARGINS[0]

    def _support_plane(normal):
        sup = max(float(np.max(pts @ normal)) for pts in source_verts_list)
        return np.array((normal[0], normal[1], normal[2], -sup - margin), dtype=np.float64)

    init_normals = (
        np.array((1.0, 0.0, 0.0)),
        np.array((-1.0, 0.0, 0.0)),
        np.array((0.0, 1.0, 0.0)),
        np.array((0.0, -1.0, 0.0)),
        np.array((0.0, 0.0, 1.0)),
        np.array((0.0, 0.0, -1.0)),
    )
    _, eigvecs = np.linalg.eigh(np.cov((cluster_verts - interior).T))
    pca_proj = cluster_verts @ eigvecs
    pca_lo, pca_hi = pca_proj.min(axis=0), pca_proj.max(axis=0)
    if float(np.prod(pca_hi - pca_lo)) < float(np.prod(hi - lo)) and np.all(pca_hi - pca_lo > 1e-6):
        init_normals = (
            eigvecs[:, 0],
            -eigvecs[:, 0],
            eigvecs[:, 1],
            -eigvecs[:, 1],
            eigvecs[:, 2],
            -eigvecs[:, 2],
        )
    planes = [_support_plane(n) for n in init_normals]

    best_verts = None
    best_normals = None
    for _ in range(FABRIC_ENVELOPE_MAX_PLANES - 6 + 1):
        try:
            hs = HalfspaceIntersection(np.asarray(planes, dtype=np.float64), interior)
        except QhullError:
            return base_vf, base_ff
        p_verts = hs.intersections
        if len(p_verts) < 4 or not np.all(np.isfinite(p_verts)):
            return base_vf, base_ff
        worst_viol = -np.inf
        worst_f = 0
        for f_start in range(0, len(eqs), 256):
            feq = eqs[f_start : f_start + 256]
            viol = p_verts @ feq[:, :3].T + feq[:, 3]
            flat_idx = int(np.argmax(viol))
            val = float(viol.ravel()[flat_idx])
            if val > worst_viol:
                worst_viol = val
                worst_f = f_start + (flat_idx % viol.shape[1])
        if worst_viol <= FABRIC_ENVELOPE_EXTRA_TOL:
            env_tol2 = (FABRIC_MAX_OUTWARD_ERROR - 1e-4) ** 2
            worst_v = -1
            for vi, pv in enumerate(p_verts):
                if not _point_within_union(pv, member_ids, src_hulls, env_tol2):
                    worst_v = vi
                    break
            if worst_v < 0:
                best_verts = p_verts
                best_normals = np.asarray([pl[:3] for pl in planes], dtype=np.float64)
                break
            if len(planes) >= FABRIC_ENVELOPE_MAX_PLANES:
                break
            # Cut the sharp protruding corner along the outward direction from interior.
            out_dir = p_verts[worst_v] - interior
            norm = float(np.linalg.norm(out_dir))
            if norm < 1e-12:
                break
            planes.append(_support_plane(out_dir / norm))
            continue
        if len(planes) >= FABRIC_ENVELOPE_MAX_PLANES:
            break
        planes.append(_support_plane(eqs[worst_f, :3]))

    if best_verts is None:
        return base_vf, base_ff
    built = _build_contained_f32_hull(best_verts, source_verts_list, base_normals=best_normals)
    if built is None:
        return base_vf, base_ff
    env_vf, env_ff, _, _ = built
    if len(env_ff) >= len(base_ff):
        return base_vf, base_ff
    if not _certify_hull_within_tolerance(env_vf, env_ff, member_ids, src_hulls, FABRIC_MAX_OUTWARD_ERROR):
        return base_vf, base_ff
    return env_vf, env_ff


def _aabb_bloat(min_a, max_a, min_b, max_b):
    bmin = np.minimum(min_a, min_b)
    bmax = np.maximum(max_a, max_b)
    return max(
        0.0,
        float(np.prod(np.maximum(bmax - bmin, 1e-6)))
        - float(np.prod(np.maximum(max_a - min_a, 1e-6)))
        - float(np.prod(np.maximum(max_b - min_b, 1e-6))),
    )


def _merge_convex_compound(hull_points_list):
    """Merge touching convex hulls under exact post-f32 containment and 3D solid outward certificates."""
    n = len(hull_points_list)
    if n < 2:
        return None
    src_mins = np.zeros((n, 3), dtype=np.float64)
    src_maxs = np.zeros((n, 3), dtype=np.float64)
    pts_all_64 = []
    for i, pts in enumerate(hull_points_list):
        pts64 = np.asarray(pts, dtype=np.float64)
        if len(pts64) < 4 or not np.isfinite(pts64).all():
            return None
        pts_all_64.append(pts64)
        src_mins[i] = pts64.min(axis=0)
        src_maxs[i] = pts64.max(axis=0)

    pairs, overflowed = _touching_aabb_pairs(src_mins, src_maxs, FABRIC_TOUCH_GAP)
    if not pairs or (overflowed and n > FABRIC_DENSE_OVERFLOW_SKIP_LIMIT):
        return None

    src_hulls: list[_SourceHull] = []
    for i, pts64 in enumerate(pts_all_64):
        try:
            hull = ConvexHull(pts64)
        except QhullError:
            return None
        unique = np.unique(hull.simplices)
        remap = np.full(len(pts64), -1, dtype=np.int32)
        remap[unique] = np.arange(len(unique), dtype=np.int32)
        verts = np.ascontiguousarray(pts64[unique], dtype=np.float64)
        faces = np.ascontiguousarray(remap[hull.simplices], dtype=np.int32)
        v0 = verts[faces[:, 0]]
        ab = verts[faces[:, 1]] - v0
        ac = verts[faces[:, 2]] - v0
        eqs = np.ascontiguousarray(hull.equations, dtype=np.float64)
        bmin, bmax = src_mins[i], src_maxs[i]
        src_hulls.append(
            _SourceHull(
                raw_verts=np.ascontiguousarray(pts64, dtype=np.float64),
                verts=verts,
                eq_n=np.ascontiguousarray(eqs[:, :3], dtype=np.float64),
                eq_d=np.ascontiguousarray(eqs[:, 3], dtype=np.float64),
                tri_ax=np.ascontiguousarray(v0[:, 0], dtype=np.float64),
                tri_ay=np.ascontiguousarray(v0[:, 1], dtype=np.float64),
                tri_az=np.ascontiguousarray(v0[:, 2], dtype=np.float64),
                tri_abx=np.ascontiguousarray(ab[:, 0], dtype=np.float64),
                tri_aby=np.ascontiguousarray(ab[:, 1], dtype=np.float64),
                tri_abz=np.ascontiguousarray(ab[:, 2], dtype=np.float64),
                tri_acx=np.ascontiguousarray(ac[:, 0], dtype=np.float64),
                tri_acy=np.ascontiguousarray(ac[:, 1], dtype=np.float64),
                tri_acz=np.ascontiguousarray(ac[:, 2], dtype=np.float64),
                tri_abab=np.ascontiguousarray(np.sum(ab * ab, axis=1), dtype=np.float64),
                tri_abac=np.ascontiguousarray(np.sum(ab * ac, axis=1), dtype=np.float64),
                tri_acac=np.ascontiguousarray(np.sum(ac * ac, axis=1), dtype=np.float64),
                lo0=float(bmin[0]),
                lo1=float(bmin[1]),
                lo2=float(bmin[2]),
                hi0=float(bmax[0]),
                hi1=float(bmax[1]),
                hi2=float(bmax[2]),
                volume=float(hull.volume),
            )
        )

    touching_pairs = [
        (i, j) for i, j in pairs if _hulls_touch(src_hulls[i].verts, src_hulls[j].verts, FABRIC_TOUCH_GAP)
    ]
    if not touching_pairs:
        return None

    nodes: list[_HullCluster | None] = [
        _HullCluster(src_hulls[i].verts, None, None, src_hulls[i].volume, (i,), src_mins[i], src_maxs[i])
        for i in range(n)
    ]
    adj: list[set[int]] = [set() for _ in range(n)]
    heap = []
    for i, j in touching_pairs:
        adj[i].add(j)
        adj[j].add(i)
        heapq.heappush(heap, (_aabb_bloat(src_mins[i], src_maxs[i], src_mins[j], src_maxs[j]), 0, i, j))

    active_count = n
    eval_budget = min(384, max(128, FABRIC_MAX_MERGE_EVALS_PER_HULL * n))
    reject_budget = min(FABRIC_MAX_MERGE_REJECTS, max(8, n // 4))
    evals = 0
    rejects = 0
    while (
        active_count > FABRIC_CONSOLIDATED_HULLS and heap and evals < eval_budget and rejects < reject_budget
    ):
        _, is_exact, ia, ib = heapq.heappop(heap)
        na, nb = nodes[ia], nodes[ib]
        if na is None or nb is None:
            continue
        evals += 1
        pts_all = np.vstack((na.verts, nb.verts))
        try:
            hull = ConvexHull(pts_all)
        except QhullError:
            rejects += 1
            continue
        bloat = max(0.0, float(hull.volume) - na.volume - nb.volume)
        if is_exact == 0 and heap and bloat > heap[0][0] * 1.5:
            heapq.heappush(heap, (bloat, 1, ia, ib))
            continue
        members = na.members + nb.members
        v_new = pts_all[np.unique(hull.simplices)]
        pre_tol2 = (FABRIC_MAX_OUTWARD_ERROR + 2e-4) ** 2
        if not _point_within_union(v_new.mean(axis=0), members, src_hulls, pre_tol2, hint_k=members[0]):
            rejects += 1
            continue
        n_a = len(na.verts)
        pre_ok = True
        for i0, i1, i2 in hull.simplices:
            s0, s1, s2 = i0 < n_a, i1 < n_a, i2 < n_a
            if s0 == s1 == s2:
                continue
            fc = (pts_all[i0] + pts_all[i1] + pts_all[i2]) / 3.0
            if not _point_within_union(fc, members, src_hulls, pre_tol2, hint_k=members[0]):
                pre_ok = False
                break
            a_i, b_i = (i0, i1) if s0 != s1 else (i1, i2)
            mid = 0.5 * (pts_all[a_i] + pts_all[b_i])
            if not _point_within_union(mid, members, src_hulls, pre_tol2, hint_k=members[0]):
                pre_ok = False
                break
        if not pre_ok:
            rejects += 1
            continue
        built = _build_contained_f32_hull(v_new, [src_hulls[k].raw_verts for k in members])
        if built is None:
            rejects += 1
            continue
        vf, ff, _, vol_f32 = built
        if not _certify_hull_within_tolerance(vf, ff, members, src_hulls, FABRIC_MAX_OUTWARD_ERROR):
            rejects += 1
            continue
        nid = len(nodes)
        bmin_n, bmax_n = v_new.min(axis=0), v_new.max(axis=0)
        nodes.append(_HullCluster(v_new, vf, ff, vol_f32, members, bmin_n, bmax_n))
        raw_nbrs = [k for k in (adj[ia] | adj[ib]) - {ia, ib} if nodes[k] is not None]
        if len(raw_nbrs) > FABRIC_MAX_NEIGHBORS_PER_HULL:
            raw_nbrs.sort(key=lambda k: _aabb_bloat(bmin_n, bmax_n, nodes[k].aabb_min, nodes[k].aabb_max))
            kept_nbrs = set(raw_nbrs[:FABRIC_MAX_NEIGHBORS_PER_HULL])
            for k in raw_nbrs[FABRIC_MAX_NEIGHBORS_PER_HULL:]:
                adj[k].discard(ia)
                adj[k].discard(ib)
        else:
            kept_nbrs = set(raw_nbrs)
        adj[ia].clear()
        adj[ib].clear()
        nodes[ia] = None
        nodes[ib] = None
        active_count -= 1
        adj.append(kept_nbrs)
        for k in kept_nbrs:
            adj[k].discard(ia)
            adj[k].discard(ib)
            if len(adj[k]) < FABRIC_MAX_NEIGHBORS_PER_HULL:
                adj[k].add(nid)
                nk = nodes[k]
                heapq.heappush(heap, (_aabb_bloat(bmin_n, bmax_n, nk.aabb_min, nk.aabb_max), 0, k, nid))
            else:
                kept_nbrs.discard(k)

    if active_count >= n:
        return None

    result = []
    for cluster in nodes:
        if cluster is None:
            continue
        source_verts_list = [src_hulls[k].raw_verts for k in cluster.members]
        if cluster.verts_f32 is not None and cluster.faces_f32 is not None:
            try:
                base_vf, base_ff, base_eqs, _ = _oriented_convex_hull_f32(cluster.verts_f32)
            except QhullError:
                base_vf = None
            if (
                base_vf is None
                or _max_inward_violation(base_vf, base_ff, base_eqs, source_verts_list)
                > -FABRIC_INWARD_SAFETY_MARGIN
            ):
                built = _build_contained_f32_hull(cluster.verts, source_verts_list)
                if built is None:
                    return None
                base_vf, base_ff, _, _ = built
                if not _certify_hull_within_tolerance(
                    base_vf, base_ff, cluster.members, src_hulls, FABRIC_MAX_OUTWARD_ERROR
                ):
                    return None
        else:
            built = _build_contained_f32_hull(cluster.verts, source_verts_list)
            if built is None:
                return None
            base_vf, base_ff, _, _ = built
            if not _certify_hull_within_tolerance(
                base_vf, base_ff, cluster.members, src_hulls, FABRIC_MAX_OUTWARD_ERROR
            ):
                return None
        vf, ff = _outer_hull_envelope(cluster.verts, base_vf, base_ff, cluster.members, src_hulls)
        result.append((vf, ff, cluster.members))
    return tuple(result)


def _compound_cache_key(hull_points_list) -> tuple[tuple[int, ...], bytes]:
    """Encode exact per-hull vertex counts and unrounded float64 coordinate bytes."""
    counts = tuple(len(pts) for pts in hull_points_list)
    if not hull_points_list:
        return counts, b""
    stacked = np.ascontiguousarray(np.vstack(hull_points_list), dtype=np.float64)
    return counts, stacked.tobytes()


def _cached_merge_convex_compound(
    hull_points_list, counts: tuple[int, ...], coords_bytes: bytes, digest: bytes | None = None
):
    cache = _hull_cache()
    key_digest = _compound_digest(counts, coords_bytes) if digest is None else digest
    hit, cached = cache.get(counts, coords_bytes, digest=key_digest)
    if hit:
        return cached
    result = _merge_convex_compound(hull_points_list)
    cache.put(counts, coords_bytes, result, digest=key_digest)
    return result


def _consolidate_fabric_convex_shapes(model, fabric_model, collision_model):
    """Replace over-decomposed CONVEX_MESH compounds with certified watertight hulls for fabric contact."""
    if not model.shape_count:
        return None
    flags = model.shape_flags.numpy()
    types = model.shape_type.numpy()
    bodies = model.shape_body.numpy()
    worlds = model.shape_world.numpy()
    mus = model.shape_material_mu.numpy()
    margins = model.shape_margin.numpy()
    gaps = model.shape_gap.numpy()
    labels = getattr(model, "shape_label", None)

    collide_bit = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    convex_kind = int(newton.GeoType.CONVEX_MESH)
    tagged = []
    for sid in range(model.shape_count):
        if (int(flags[sid]) & collide_bit) == 0 or int(types[sid]) != convex_kind:
            continue
        src = model.shape_source[sid]
        if src is None or not hasattr(src, "vertices") or len(src.vertices) < 4:
            continue
        body = int(bodies[sid])
        if body >= 0:
            static_group = ""
        elif labels is not None and sid < len(labels) and _CONVEX_SUFFIX.search(labels[sid]):
            static_group = _CONVEX_SUFFIX.sub("", labels[sid])
        else:
            continue
        mu = float(mus[sid])
        margin = float(margins[sid])
        gap = float(gaps[sid])
        if not (math.isfinite(mu) and math.isfinite(margin) and math.isfinite(gap)):
            continue
        key = (body, int(worlds[sid]), 0.0 + mu, 0.0 + margin, 0.0 + gap, static_group)
        tagged.append((key, sid))

    tagged.sort(key=lambda item: item[0])
    dense = []
    for _, items in groupby(tagged, key=lambda item: item[0]):
        sids = tuple(sid for _, sid in items)
        if len(sids) > FABRIC_BODY_HULL_LIMIT:
            dense.append(sids)
    if not dense:
        return None

    xforms = model.shape_transform.numpy()
    scales = model.shape_scale.numpy()
    new_flags = flags.copy()
    new_xforms = xforms.copy()
    new_scales = scales.copy()
    new_source = list(model.shape_source)
    new_ptrs = model.shape_source_ptr.numpy().copy()
    new_props = model._shape_mesh_properties.numpy().copy()
    new_low = model.shape_collision_aabb_lower.numpy().copy()
    new_high = model.shape_collision_aabb_upper.numpy().copy()
    new_radius = model.shape_collision_radius.numpy().copy()
    watertight = int(MeshProperties.WATERTIGHT)
    identity_xform = np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), dtype=np.float32)
    unit_scale = np.array((1.0, 1.0, 1.0), dtype=np.float32)

    retained: list[newton.Mesh] = []
    consolidated_groups: list[_ConsolidatedGroup] = []
    mask = np.zeros(model.shape_count, dtype=bool)

    def _install_group(sids, raw_verts_list, meshes, ptrs, local_members):
        if len(meshes) >= len(sids):
            return
        active_slots = sids[: len(meshes)]
        disabled_slots = sids[len(meshes) :]
        cluster_members = tuple(tuple(sids[m] for m in lm) for lm in local_members)
        for k, (nmesh, ptr) in enumerate(zip(meshes, ptrs, strict=True)):
            slot = active_slots[k]
            verts = np.asarray(nmesh.vertices, dtype=np.float32)
            new_source[slot] = nmesh
            new_ptrs[slot] = ptr
            new_props[slot] = watertight
            new_xforms[slot] = identity_xform
            new_scales[slot] = unit_scale
            new_low[slot] = verts.min(axis=0)
            new_high[slot] = verts.max(axis=0)
            new_radius[slot] = float(np.linalg.norm(verts, axis=1).max())
        for slot in disabled_slots:
            new_flags[slot] &= ~collide_bit
        sid_idx = np.asarray(sids, dtype=np.intp)
        mask[sid_idx] = True
        src_local_low = np.asarray([raw_v.min(axis=0) for raw_v in raw_verts_list], dtype=np.float64)
        src_local_high = np.asarray([raw_v.max(axis=0) for raw_v in raw_verts_list], dtype=np.float64)
        consolidated_groups.append(
            _ConsolidatedGroup(
                sids=sids,
                active_slots=active_slots,
                disabled_slots=disabled_slots,
                cluster_members=cluster_members,
                orig_flags=flags[sid_idx].copy(),
                orig_xforms=xforms[sid_idx].copy(),
                orig_scales=scales[sid_idx].copy(),
                orig_mus=mus[sid_idx].copy(),
                orig_margins=margins[sid_idx].copy(),
                orig_gaps=gaps[sid_idx].copy(),
                src_local_low=src_local_low,
                src_local_high=src_local_high,
            )
        )

    def _group_points(sids):
        raw_verts_list = [np.asarray(model.shape_source[sid].vertices, dtype=np.float64) for sid in sids]
        pts_list = [
            _transform_shape_points(raw_v, scales[sid], xforms[sid])
            for raw_v, sid in zip(raw_verts_list, sids, strict=True)
        ]
        return raw_verts_list, pts_list

    if len(dense) == 1:
        sids = dense[0]
        raw_verts_list, pts_list = _group_points(sids)
        if all(np.isfinite(pts).all() for pts in pts_list):
            counts, coords_bytes = _compound_cache_key(pts_list)
            hull_data = _cached_merge_convex_compound(pts_list, counts, coords_bytes)
            if hull_data is not None and len(hull_data) < len(sids):
                meshes = tuple(newton.Mesh(vf, ff.ravel()) for vf, ff, _ in hull_data)
                ptrs = tuple(nmesh.finalize(device=model.device) for nmesh in meshes)
                local_members = tuple(members for _, _, members in hull_data)
                retained.extend(meshes)
                _install_group(sids, raw_verts_list, meshes, ptrs, local_members)
    else:
        # Sort lightweight digest keys in O(G log G) so identical compounds share meshes without O(G^2) scans.
        indexed_keys = []
        for g_idx, sids in enumerate(dense):
            _, pts_list = _group_points(sids)
            if not all(np.isfinite(pts).all() for pts in pts_list):
                continue
            counts, coords_bytes = _compound_cache_key(pts_list)
            digest = _compound_digest(counts, coords_bytes)
            indexed_keys.append((digest, len(coords_bytes), counts, g_idx))
        indexed_keys.sort()
        for (digest, coords_len, counts), bucket_iter in groupby(
            indexed_keys, key=lambda item: (item[0], item[1], item[2])
        ):
            bucket_entries: list[_MeshPoolEntry] = []
            for _, _, _, g_idx in bucket_iter:
                sids = dense[g_idx]
                raw_verts_list, pts_list = _group_points(sids)
                _, coords_bytes = _compound_cache_key(pts_list)
                pool_hit = None
                for entry in bucket_entries:
                    if (
                        entry.coords_len == coords_len
                        and entry.counts == counts
                        and entry.coords_bytes == coords_bytes
                    ):
                        pool_hit = entry
                        break
                if pool_hit is None:
                    hull_data = _cached_merge_convex_compound(pts_list, counts, coords_bytes, digest=digest)
                    if hull_data is None or len(hull_data) >= len(sids):
                        continue
                    meshes = tuple(newton.Mesh(vf, ff.ravel()) for vf, ff, _ in hull_data)
                    ptrs = tuple(nmesh.finalize(device=model.device) for nmesh in meshes)
                    local_members = tuple(members for _, _, members in hull_data)
                    pool_hit = _MeshPoolEntry(counts, coords_len, coords_bytes, meshes, ptrs, local_members)
                    bucket_entries.append(pool_hit)
                    retained.extend(meshes)
                _install_group(sids, raw_verts_list, pool_hit.meshes, pool_hit.ptrs, pool_hit.local_members)
        consolidated_groups.sort(key=lambda group: group.sids[0])

    if not consolidated_groups:
        return None

    overrides = (
        ("shape_flags", wp.array(new_flags, dtype=model.shape_flags.dtype, device=model.device)),
        ("shape_transform", wp.array(new_xforms, dtype=wp.transform, device=model.device)),
        ("shape_scale", wp.array(new_scales, dtype=wp.vec3, device=model.device)),
        ("shape_source", new_source),
        ("shape_source_ptr", wp.array(new_ptrs, dtype=wp.uint64, device=model.device)),
        ("_shape_mesh_properties", wp.array(new_props, dtype=wp.int32, device=model.device)),
        ("shape_collision_aabb_lower", wp.array(new_low, dtype=wp.vec3, device=model.device)),
        ("shape_collision_aabb_upper", wp.array(new_high, dtype=wp.vec3, device=model.device)),
        ("shape_collision_radius", wp.array(new_radius, dtype=float, device=model.device)),
    )
    for name, value in overrides:
        setattr(fabric_model, name, value)
        setattr(collision_model, name, value)
    return _ConsolidationState(meshes=tuple(retained), groups=tuple(consolidated_groups), mask=mask)
