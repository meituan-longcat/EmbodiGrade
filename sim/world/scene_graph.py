"""Measure scene relations and plan mobile-base routes over the measured tree.

Relations and trees are ground truth for trusted scoring, layout and authoring code.
They must never be exposed through observations or tools for agents under evaluation.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from math import ceil
from typing import Literal

import newton
import numpy as np
import shapely as shp
import warp as wp
import yaml
from pxr import Sdf, Usd, UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shapely.affinity import rotate, translate
from shapely.geometry import MultiPoint, Point

from sim.objects.materials.cloth import ClothSurface, cloth_surface
from sim.objects.materials.particles import ParticlePopulation, particle_population
from sim.physics.contacts import RigidContacts, active_weld_pairs, contact_records, rigid_contact_midpoints
from sim.physics.usd import Floor, compose_room, prim_name, reference_stage, room_floors, stage_surfaces
from sim.robots import Robot
from sim.robots.kinematics import (
    ORIENTATION_TOLERANCE,
    POSITION_TOLERANCE,
    PoseIK,
    chassis_bounds,
    docking_bodies,
    pose_ik,
    positioned_base,
    robot_envelope,
)
from sim.utils import SETTLE_SECONDS, get, plain
from sim.utils.geometry import (
    IDENTITY,
    MARGIN_M,
    PRECISION_M,
    Connection,
    Navigation,
    Obstacle,
    Overlap,
    Pose,
    ReservedSpace,
    RobotEnvelope,
    RouteTarget,
    Surface,
    collision_mesh,
    docking_spaces,
    geometry_parts,
    ground_approach_space,
    inside_bounds,
    inverse_transform_points,
    project_obstacles,
    projected_outline,
    quat_matrix,
    region_geometry,
    reserved_overlaps,
    reservoir_mesh,
    route_connections,
    slab_projections,
    slab_ray_hits,
    transform_points,
    unit,
    xy_distance,
)
from sim.world.privileged import (
    body_positions,
    bounds_centre_world,
    collision_surfaces,
    finger_contacts,
    grip_load,
    object_body_ids,
    robot_arms,
)

# The entry floors match released_on_support and held_by. The 2:1 bands tolerate
# oscillations in solver load near the cutoff without turning zero load into support.
SUPPORT_N = (0.01, 0.005)
SUPPORT_WEIGHT_FRACTION = (0.01, 0.005)
GRIP_N = (0.05, 0.025)
# Reject heavy single-finger pushing or wedging during release while tolerating light grazing.
SINGLE_FINGER_RELEASE_N = 1.0
# The rigid collision pipeline uses a 2 mm detection gap. Allow one further gap on exit.
BOUNDARY_M = (0.002, 0.004)
# The legacy hook predicate uses 3 mm for fit and 5 mm at the segment ends.
HOOK_FIT_M = (0.003, 0.005)
HOOK_END_M = (0.005, 0.007)
# At most one open side of a bin on entry, and two additional missing rays on exit.
CAVITY_RAYS = 16
CAVITY_COVER = (12, 10)
# Reject surface corrugations on the order of the contact gap and require immersion
# below the rim. Long items such as pens may protrude from their container.
CAVITY_DEPTH_M = (0.010, 0.008)
CAVITY_IMMERSION = (0.20, 0.15)
# A particle group represents one object only while most of its samples share a parent.
PARTICLE_FRACTION = (0.95, 0.90)
# At 5 degrees off vertical a shaft shifts by about one collision gap per 23 mm.
INSERT_EXIT_DEG = 5.0

POSITION_TOLERANCE_M = MARGIN_M / 3
YAW_TOLERANCE_RAD = 0.02
DOCKING_BAND_M = 0.05
STATION_STEP_M = 0.10
STATION_YAW_STEP_DEG = 10
PLANAR_TILT_TOLERANCE_RAD = 0.002
SETTLED_LINEAR_MPS = 0.01
SETTLED_YAW_RADPS = 0.02

type XYZ = tuple[float, float, float]
type Kind = Literal["on", "in", "hang", "insert", "held", "attached", "retained"]
type NodeType = Literal["world", "room", "entity", "link"]


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned lower and upper XYZ in metres in the parent site or parent frame."""

    lower: XYZ
    upper: XYZ


@dataclass(frozen=True)
class PlacementBounds:
    """A box for the child bounds centre with an optional separate bottom-height band.

    With a bottom band, the box bounds apply in XY and height is measured at the
    lowest child bounds corner in the parent frame. All distances are in metres.
    """

    bounds: Bounds
    bottom_m: tuple[float, float] | None = None


@dataclass(frozen=True)
class PlacementCylinder:
    """A parent-local cylinder in metres, sampling the child root or its bounds centre."""

    center_xy_m: tuple[float, float]
    radius_m: float
    height_m: tuple[float, float]
    bounds_centre: bool = False
    parent_link: str | None = None


@dataclass(frozen=True)
class ProjectedBox:
    """World-XY projection of authored parent corners in its local frame, in metres.

    With child corners, test the entire projected child box and its world-Z span.
    Otherwise, test the child root against the footprint and the open lower face.
    """

    parent_corners: tuple[XYZ, ...]
    child_corners: tuple[XYZ, ...] | None = None
    floor_z_m: float = -np.inf
    rim_z_m: float = np.inf
    bottom_above_floor_m: tuple[float, float] = (-np.inf, np.inf)
    height_tolerance_m: float = 0.0


@dataclass(frozen=True)
class Hang:
    """Hook segment and radius in the parent site, circular hole geometry in the child site."""

    segment: tuple[XYZ, XYZ]
    radius_m: float
    hole_center: XYZ
    hole_axis: XYZ
    hole_radius_m: float
    hole_thickness_m: float


@dataclass(frozen=True)
class Insert:
    """Cylindrical slot starting at mouth_m in the parent site, with the axis pointing inward.

    Tip and axis are in the child site, with the axis pointing from the shaft toward the tip.
    Lengths are in metres and tilt is in degrees.
    """

    axis: XYZ
    radius_m: float
    depth_m: tuple[float, float]
    tip_m: XYZ
    tip_axis: XYZ
    shaft_length_m: float
    tilt_deg: float
    mouth_m: XYZ = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Stationary:
    """Maximum world linear speed (m/s) and angular speed (rad/s) of the child."""

    linear_mps: float
    angular_radps: float


@dataclass(frozen=True)
class PoseTolerance:
    """Target child frame pose in the parent frame, with limits in metres and radians."""

    pose: Pose
    position_m: float
    angle_rad: float


@dataclass(frozen=True)
class RelationThresholds:
    """Entry and retention thresholds for the evidence used by an edge."""

    support_n: tuple[float, float] | None = None
    grip_n: tuple[float, float] = GRIP_N
    release_n: tuple[float, float] = (GRIP_N[0], GRIP_N[0])
    boundary_m: tuple[float, float] = BOUNDARY_M
    support_gap_m: tuple[float, float] = BOUNDARY_M
    hook_fit_m: tuple[float, float] = HOOK_FIT_M
    hook_end_m: tuple[float, float] = HOOK_END_M
    site_contact_m: tuple[float, float] = (0.004, 0.006)
    insert_margin_m: tuple[float, float] = (0.0, BOUNDARY_M[1])
    insert_margin_deg: tuple[float, float] = (0.0, INSERT_EXIT_DEG)
    cavity_cover: tuple[int, int] = CAVITY_COVER
    cavity_depth_m: tuple[float, float] = CAVITY_DEPTH_M
    cavity_immersion: tuple[float, float] = CAVITY_IMMERSION
    sample_fraction: tuple[float, float] = PARTICLE_FRACTION


@dataclass(frozen=True)
class Relation:
    """One edge predicate. Sites are relative to the respective USD default prim."""

    child: str
    kind: Kind
    parent: str
    site: str | None = None
    child_site: str | None = None
    geometry: Bounds | PlacementBounds | PlacementCylinder | ProjectedBox | Hang | Insert | None = None
    through: tuple[str, ...] = ()
    released: bool | None = None
    stationary: Stationary | None = None
    pose_tolerance: PoseTolerance | None = None
    thresholds: RelationThresholds = RelationThresholds()

    def __post_init__(self):
        match self.kind:
            case "on":
                if self.geometry is not None and not isinstance(self.geometry, Bounds):
                    raise ValueError(f"{self.kind} requires Bounds geometry")
            case "in":
                if isinstance(self.geometry, (PlacementBounds, PlacementCylinder, ProjectedBox)):
                    if self.site is not None or self.child_site is not None:
                        raise ValueError("Placement volumes use the object frames")
                elif self.geometry is not None and not isinstance(self.geometry, Bounds):
                    raise ValueError(f"{self.kind} requires Bounds or placement volume geometry")
            case "hang" | "insert":
                geometry_type = Hang if self.kind == "hang" else Insert
                if self.site is None or not isinstance(self.geometry, geometry_type):
                    raise ValueError(
                        f"{self.kind} requires a parent site and {geometry_type.__name__} geometry"
                    )
            case "held" | "attached":
                if self.geometry is not None:
                    raise ValueError(f"{self.kind} does not accept geometry")
            case "retained":
                if self.geometry is not None or self.site is not None or self.child_site is not None:
                    raise ValueError("retained uses the physical endpoints of the active attachment")
            case _:
                raise ValueError(f"Unknown relation kind: {self.kind!r}")
        if self.through and self.kind != "on":
            raise ValueError("through is only valid for on")
        if self.parent == "@surface" and (
            self.kind != "on"
            or self.site is not None
            or self.geometry is not None
            or self.pose_tolerance is not None
        ):
            raise ValueError("@surface selects environment support for on without a parent frame")


@dataclass(frozen=True)
class RelationNode:
    """A node identified by its scene ID."""

    id: str
    type: NodeType
    state: NodeState | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "state": None if self.state is None else self.state.to_dict(),
        }


@dataclass(frozen=True)
class BehaviorReading:
    """The asset's published mechanism fields and current named states."""

    fields: tuple[tuple[str, object], ...]
    named: tuple[tuple[str, str], ...]

    def is_current(self, group: str, value: str) -> bool:
        return (group, value) in self.named

    def to_dict(self) -> dict:
        return {"fields": {name: plain(value) for name, value in self.fields}, "named": dict(self.named)}


@dataclass(frozen=True)
class NodeState:
    """The measurable object state associated with one scene node."""

    behavior: BehaviorReading | None = None
    cloth: ClothSurface | None = None
    particles: ParticlePopulation | None = None

    def to_dict(self) -> dict:
        return {
            name: reading.to_dict()
            for name, reading in (
                ("behavior", self.behavior),
                ("cloth", self.cloth),
                ("particles", self.particles),
            )
            if reading is not None
        }


@dataclass(frozen=True)
class JointReading:
    """Newton joint coordinates and velocities in SI units and XYZW order."""

    name: str
    kind: str
    position: tuple[float, ...]
    velocity: tuple[float, ...]

    @property
    def scalar(self) -> tuple[float, float]:
        """Return the position and speed of a one-coordinate joint."""
        (position,), (velocity,) = self.position, self.velocity
        return position, velocity


@dataclass(frozen=True)
class JointThresholds:
    """Maximum target error and speed in the joint's native SI units."""

    position: float = 0.02
    speed: float = 0.25

    def at_target(self, reading: JointReading, target: float) -> bool:
        position, speed = reading.scalar
        return abs(position - target) <= self.position and abs(speed) <= self.speed


@dataclass(frozen=True)
class JointTravel:
    """Coordinates, lower limits and travels in authored order for bounded scalar joints."""

    coordinates: tuple[int, ...]
    lower: np.ndarray
    travel: np.ndarray


@dataclass(frozen=True)
class SceneEdge:
    """A relation and optional XYZ+XYZW transform in its parent node or pose-site frame."""

    child: str
    parent: str
    kind: Kind | None = None
    site: str | None = None
    child_site: str | None = None
    fixed: bool = False
    pose: Pose | None = None
    pose_in_site: bool = False
    load: float | None = None
    joints: tuple[JointReading, ...] = ()
    contact_prims: tuple[str, ...] = ()
    joint_positions: tuple[tuple[str, float], ...] | None = None
    robot_qpos: tuple[tuple[str, tuple[float, ...]], ...] = ()

    def bind(self, sites: tuple[Relation, ...]) -> Relation:
        """Build the physical predicate, using the registered fixture for hang and insert."""
        if self.kind is None:
            raise ValueError(f"{self.child}: a pose-only edge has no relation predicate.")
        if self.kind not in ("hang", "insert"):
            return Relation(self.child, self.kind, self.parent, site=self.site, child_site=self.child_site)
        key = relation_site_key(self)
        for fixture in sites:
            if relation_site_key(fixture) == key:
                return fixture
        raise ValueError(f"{self.child}: missing success.params.relation_sites geometry for {key[1:]}.")

    def to_dict(self) -> dict:
        result = {
            "child": self.child,
            "kind": self.kind,
            "parent": self.parent,
            "site": self.site,
            "child_site": self.child_site,
            "fixed": self.fixed,
            "pose": None if self.pose is None else list(self.pose),
            "load": self.load,
        }
        if self.pose_in_site:
            result["pose_in_site"] = True
        if self.joints:
            result["joints"] = [
                {
                    "name": joint.name,
                    "kind": joint.kind,
                    "position": list(joint.position),
                    "velocity": list(joint.velocity),
                }
                for joint in self.joints
            ]
        if self.contact_prims:
            result["contact_prims"] = list(self.contact_prims)
        if self.joint_positions is not None:
            result["joint_positions"] = dict(self.joint_positions)
        if self.robot_qpos:
            result["robot_qpos"] = {name: list(values) for name, values in self.robot_qpos}
        return result


@dataclass(frozen=True)
class LeaningContact:
    """Secondary loaded node pair, oriented once per contact pair."""

    child: str
    parent: str
    load: float | None
    contact_prims: tuple[str, ...]


@dataclass(frozen=True)
class RigidContactLoad:
    """One directly owned parent contact, with signed upward and total normal load in newtons."""

    parent: str
    upward: float
    normal: float
    prims: tuple[str, ...]


@dataclass(frozen=True)
class SpanSpec:
    """Select the geometry of one scene node for a spatial order constraint."""

    node: str
    grasp: str | None = None
    links: tuple[str, ...] = ()
    fingers: bool = False


@dataclass(frozen=True)
class OrderSpec:
    """Order projected node spans in a frame and require a gap in metres."""

    frame: str
    axis: str
    clearance_m: float
    spans: tuple[SpanSpec, ...]

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(span.node for span in self.spans)


@dataclass(frozen=True)
class SceneGraph:
    """Scene nodes, primary edges, optional measured contacts and spatial order constraints."""

    nodes: tuple[RelationNode, ...] = ()
    edges: tuple[SceneEdge, ...] = ()
    leans_on: tuple[LeaningContact, ...] = ()
    order: tuple[OrderSpec, ...] = ()

    def changed(self, before: SceneGraph) -> tuple[SceneEdge, ...]:
        """Return edges introduced or updated since the previous graph."""
        previous = set(before.edges)
        return tuple(edge for edge in self.edges if edge not in previous)

    def to_dict(self) -> dict:
        """Return JSON-ready node, tree edge and secondary contact records."""
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "leans_on": [
                {
                    "child": contact.child,
                    "parent": contact.parent,
                    "load": contact.load,
                    "contact_prims": list(contact.contact_prims),
                }
                for contact in self.leans_on
            ],
        }


@dataclass(frozen=True)
class WorkSurface:
    source: str
    height: float
    footprint: shp.Geometry
    stand: shp.Geometry
    joint: str | None = None


@dataclass(frozen=True)
class ParentSupport:
    parent: str
    site: str | None
    contact_prims: tuple[str, ...]
    colliders: tuple[Surface, ...]
    height: float
    footprint: shp.Geometry


@dataclass(frozen=True)
class BaseTrajectory:
    """The connected free space and waypoints consumed by the base controller."""

    component: shp.Geometry
    stand: shp.Geometry
    path: shp.LineString
    goal_pose: np.ndarray

    def to_dict(self):
        return {
            "component": shp.to_wkb(self.component, hex=True),
            "stand": shp.to_wkb(self.stand, hex=True),
            "path": list(self.path.coords),
            "goal_pose": self.goal_pose,
        }

    @classmethod
    def from_dict(cls, record):
        return cls(
            shp.from_wkb(record["component"]),
            shp.from_wkb(record["stand"]),
            shp.LineString(record["path"]),
            np.asarray(record["goal_pose"]),
        )


@dataclass(frozen=True)
class StationGoal:
    arm: str
    tool_pose: np.ndarray
    approach_pose: np.ndarray | None = None
    jaw_resolution_m: float | None = None


@dataclass(frozen=True)
class DockingReading:
    space: ReservedSpace
    overlaps: tuple[Overlap, ...]


@dataclass(frozen=True)
class Station:
    pose: np.ndarray
    clearance_m: float
    path: shp.LineString
    trials: tuple[PoseIK, ...]
    approaches: tuple[PoseIK, ...]
    docking: tuple[DockingReading, ...]
    ground: DockingReading | None


@dataclass(frozen=True)
class StationSearch:
    station: Station | None
    tested: int
    reason: str | None = None
    best_ik: tuple[PoseIK, ...] = ()


@dataclass(frozen=True)
class PayloadEnvelope:
    nodes: frozenset[str]
    half_width_m: float


@dataclass(frozen=True)
class NavigationPlan:
    floor: Floor
    robot: RobotEnvelope
    obstacles: tuple[Obstacle, ...]
    navigation: Navigation
    stand: shp.Geometry
    path: shp.LineString
    start_pose: np.ndarray
    goal_pose: np.ndarray | None
    carry_half_width_m: float

    @property
    def connection(self):
        return self.navigation.connections[0]

    @property
    def trajectory(self):
        if self.goal_pose is not None:
            return BaseTrajectory(
                self.navigation.components[self.connection.component], self.stand, self.path, self.goal_pose
            )
        return None


@dataclass(frozen=True)
class NavigationResult:
    reached: bool
    final_pose: tuple[float, ...]
    elapsed_s: float


class NavigationError(ValueError):
    """A target or robot configuration cannot be used for navigation."""


@dataclass(frozen=True)
class RouteGeometry:
    floor: Floor
    robot: RobotEnvelope
    obstacles: tuple[Obstacle, ...]
    rigid: dict[int, Surface]
    cloth: dict[str, Surface]

    @property
    def surfaces(self):
        return (*self.rigid.values(), *self.cloth.values())

    def node_surfaces(self, env, node):
        if node in self.cloth:
            return (self.cloth[node],)
        indices = node_collision_shapes(env, node)
        return tuple(self.rigid[i] for i in indices if i in self.rigid)

    def outline(self, env, node):
        parts = self.node_surfaces(env, node)
        if parts:
            points = np.concatenate([part.points[np.unique(part.faces)] for part in parts])
        elif node in {group.name for group in (*env.task.groups, *env.task.liquids)}:
            points = env.particle_positions(node)
        else:
            points = env.bounds_corners_world(node)
        return (
            shp.multipoints(points[:, :2]).convex_hull,
            float(points[:, 2].min()),
            float(points[:, 2].max()),
        )


@dataclass(frozen=True)
class _Endpoint:
    parent: str
    shapes: tuple[int, ...]
    frame: int = -1


@dataclass(frozen=True)
class _Attachment:
    parent: str
    joints: tuple[int, ...]
    fixed: bool


@dataclass(frozen=True)
class _Source:
    owner: str
    frame: int = -1


@dataclass(frozen=True)
class _Topology:
    sources: dict[str, _Source]
    frames: dict[int, str]
    attachments: dict[str, _Attachment]


@dataclass(frozen=True)
class _Contacts:
    pair: np.ndarray
    normal: np.ndarray
    force: np.ndarray

    @cached_property
    def vertical(self):
        """Return the vertical contact reaction, including friction."""
        return self.force[:, 2]

    def counterparts(self, shapes):
        first, second = self.pair.T
        front, back = np.isin(first, shapes), np.isin(second, shapes)
        return np.concatenate((second[front & ~back], first[back & ~front]))

    def oriented(self, sources, targets):
        front = np.isin(self.pair[:, 0], sources) & np.isin(self.pair[:, 1], targets)
        back = np.isin(self.pair[:, 1], sources) & np.isin(self.pair[:, 0], targets)
        return front.astype(np.int8) - back


@dataclass(frozen=True)
class _Cavity:
    endpoint: _Endpoint
    mesh: wp.Mesh
    lower: np.ndarray
    upper: np.ndarray

    @property
    def volume(self):
        return float(np.prod(self.upper - self.lower))


class _Scene:
    def __init__(self, physics):
        self.physics = physics
        self.model = physics.model
        self.labels = tuple("/" + label.lstrip("/") for label in self.model.shape_label)
        self.task = physics.task
        self.objects = {obj.name: obj for obj in self.task.all_objects}
        self.shapes = {name: shapes for name, _, _, shapes in physics.objects}
        self.rigid_names = frozenset(
            name for name, obj in self.objects.items() if obj.kind not in ("rod", "deformable")
        )
        self.groups = dict(self.task.rigid_groups)
        self.cloths = dict(physics.cloths) if physics.cloth_contact else {}
        self.particles = tuple(group.name for group in (*self.task.groups, *self.task.liquids))
        self.unloaded_samples = frozenset(self.particles) | (self.objects.keys() - self.rigid_names)
        self.site = lru_cache(maxsize=None)(self._site)
        self.endpoint = lru_cache(maxsize=None)(self._endpoint)
        self.bearing_shapes = lru_cache(maxsize=None)(self._bearing_shapes)
        self.parts = lru_cache(maxsize=None)(self._parts)
        self.cavity = lru_cache(maxsize=None)(self._cavity)
        self.reservoir = lru_cache(maxsize=None)(self._reservoir)
        self.mesh = lru_cache(maxsize=None)(self._mesh)
        self.shape_mesh = lru_cache(maxsize=None)(self._shape_mesh)
        self.support_loads = lru_cache(maxsize=None)(self._support_loads)
        self.inactive_components = physics.inactive_components()
        self.inactive_bodies = physics.inactive_bodies()
        self.contact_pose = None
        self.geometry_pose = None

    @cached_property
    def active_components(self):
        """Free rigid components that are currently live in the simulation."""
        if not self.inactive_components:
            return self.physics.free_components
        return {
            node: entry
            for node, entry in self.physics.free_components.items()
            if node not in self.inactive_components
        }

    @cached_property
    def joints(self):
        return tuple(
            zip(
                map(int, self.model.joint_parent.numpy()),
                map(int, self.model.joint_child.numpy()),
                map(newton.JointType, map(int, self.model.joint_type.numpy())),
                strict=True,
            )
        )

    @cached_property
    def incoming(self):
        articulation = self.model.joint_articulation.numpy()
        return {child: index for index, (_, child, _) in enumerate(self.joints) if articulation[index] >= 0}

    @cached_property
    def shape_bounds(self):
        return self.model.shape_collision_aabb_lower.numpy(), self.model.shape_collision_aabb_upper.numpy()

    @cached_property
    def joint_starts(self):
        return self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()

    @cached_property
    def planar_base_joints(self):
        binding = self.physics.base_binding
        if binding is None:
            return ()
        starts = self.joint_starts[1]
        return tuple(
            index
            for index in self.incoming.values()
            if starts[index] < starts[index + 1] and starts[index] in binding.dofs
        )

    @cached_property
    def bodies(self):
        return self.model.shape_body.numpy()

    @cached_property
    def body_weights(self):
        return self.model.body_mass.numpy() * -self.model.gravity.numpy()[0, 2]

    def _support_loads(self, name):
        """Return the minimum vertical reactions for contact support in newtons."""
        source = self.topology.sources[name]
        if source.owner in self.rigid_names:
            bodies = tuple(b for b in self.physics.bodies(name) if b not in self.inactive_bodies)
            if not bodies and 0 <= source.frame < self.model.body_count:
                bodies = (source.frame,)
            weight = float(self.body_weights[list(bodies)].sum())
            if weight > 0:
                enter, retain = SUPPORT_WEIGHT_FRACTION
                return weight * enter, weight * retain
        return SUPPORT_N

    @cached_property
    def types(self):
        return self.model.shape_type.numpy()

    @cached_property
    def flags(self):
        return self.model.shape_flags.numpy()

    @cached_property
    def transforms(self):
        return self.model.shape_transform.numpy()

    @cached_property
    def scales(self):
        return self.model.shape_scale.numpy()

    @cached_property
    def room_stage(self):
        stage = Usd.Stage.CreateInMemory()
        compose_room(
            stage, self.task.scene_usd, self.task.scene_prim, self.task.scene_shared, self.task.room_variants
        )
        return stage

    @cached_property
    def furniture(self):
        if self.task.scene_usd is None:
            return {}
        scope = self.room_stage.GetPrimAtPath(self.task.scene_prim + "/furniture")
        return (
            {f"room/{prim.GetName()}": str(prim.GetPath()) for prim in scope.GetChildren()} if scope else {}
        )

    @cached_property
    def work_surfaces(self):
        if self.task.scene_usd is None:
            return ()
        regions = self.task.scene_usd.with_name("regions.yaml")
        if not regions.is_file():
            return ()
        data = yaml.safe_load(regions.read_text())
        return tuple(
            (row["surface"]["source"], tuple(row["surface"]["collision_sources"]))
            for row in data["manipulable"]["surfaces"]
        )

    def support_site(self, parent, prims):
        owner = self.topology.sources[parent].owner
        if owner not in self.furniture or not prims:
            return None
        prefix = self.furniture[owner] + "/"
        matches = {
            source.removeprefix(prefix)
            for source, colliders in self.work_surfaces
            if source.startswith(prefix)
            and all(
                any(path == collider or path.startswith(collider + "_convex_") for collider in colliders)
                for path in prims
            )
        }
        return matches.pop() if len(matches) == 1 else None

    @cached_property
    def topology(self):
        robot = ("robot",) if self.physics.robot_bodies else ()
        names = ("world", "room", *robot, *self.furniture, *self.objects, *self.particles, *self.groups)
        duplicates = [name for name, count in Counter(names).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate relation node IDs: {duplicates}")
        sources = {name: _Source(name) for name in names}
        labels = self.physics.rigid_labels
        frame_owners = {}
        attachments = {}
        for node, (body, _) in self.physics.free_components.items():
            if node in sources:
                raise ValueError(f"Duplicate relation node ID: {node!r}")
            sources[node] = _Source(node.partition("/")[0], body)
            frame_owners[body] = node
        for name, path in self.furniture.items():
            frames = tuple(
                i for i, label in enumerate(labels) if label == path or label.startswith(path + "/")
            )
            roots = tuple(i for i in frames if self._parent_body(i) not in frames)
            sources[name] = _Source(name, roots[0] if len(roots) == 1 else -1)
            self._add_links(name, frames, roots, sources, frame_owners, attachments)
        for name, obj in self.objects.items():
            if obj.kind != "articulation":
                continue
            frames = self.physics.rigid_links(name)
            roots = tuple(i for i in frames if self._parent_body(i) not in frames)
            self._add_links(name, frames, roots, sources, frame_owners, attachments)
        if robot:
            self._add_robot(sources, frame_owners, attachments)
        return _Topology(sources, frame_owners, attachments)

    @cached_property
    def owned_components(self):
        grouped = {}
        for node in self.active_components:
            grouped.setdefault(self.topology.sources[node].owner, []).append(node)
        return {owner: tuple(nodes) for owner, nodes in grouped.items()}

    @cached_property
    def body_nodes(self):
        owners = {body: name for name, bodies, _, _ in self.physics.objects for body in bodies}
        return owners | self.topology.frames

    def component_attachments(self, loads):
        """Read rigid component groups and fixed joints to their object's other links."""
        components = self.active_components
        if not components:
            return {}, {}
        bodies = {body: node for node, (body, _) in components.items()}
        neighbors = {node: [] for node in components}
        articulation = self.model.joint_articulation.numpy()
        enabled = self.model.joint_enabled.numpy()
        native_joints = tuple(
            (index, parent, child)
            for index, (parent, child, kind) in enumerate(self.joints)
            if articulation[index] < 0 and enabled[index] and kind == newton.JointType.FIXED
        )
        native = tuple((parent, child) for _, parent, child in native_joints)
        native_children = set()
        for first, second in (*native, *active_weld_pairs(self.model.mujoco)):
            if (
                first in bodies
                and second in bodies
                and self.topology.sources[bodies[first]].owner == self.topology.sources[bodies[second]].owner
            ):
                neighbors[bodies[first]].append(bodies[second])
                neighbors[bodies[second]].append(bodies[first])
                if (first, second) in native:
                    native_children.add(bodies[second])
        attachments = {}
        visited = set()
        for node in components:
            if node in visited:
                continue
            connected = [node]
            visited.add(node)
            for member in connected:
                for neighbor in neighbors[member]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        connected.append(neighbor)
            owner = self.topology.sources[node].owner
            owned = self.owned_components[owner]
            anchor = (
                owner
                if set(owned) == set(connected)
                else max(connected, key=lambda p: (p not in native_children, _total_upward(loads[p])))
            )
            attachments.update((part, _Attachment(anchor, (), True)) for part in connected if part != anchor)
        return attachments, self._component_link_attachments(native_joints, bodies)

    def _component_link_attachments(self, native_joints, bodies):
        """Find fixed joints from free components to other links of the same object."""
        sources = self.topology.sources
        anchors = {}
        for index, first, second in native_joints:
            if (first in bodies) == (second in bodies):
                continue
            component, link = (first, second) if first in bodies else (second, first)
            node = bodies[component]
            parent = self.body_nodes.get(link)
            if parent is not None and parent != node and sources[parent].owner == sources[node].owner:
                anchors.setdefault(node, []).append(_Attachment(parent, (index,), True))
        return anchors

    def _parent_body(self, frame):
        joint = self.incoming.get(frame)
        return -1 if joint is None else self.joints[joint][0]

    def _add_links(self, name, frames, roots, sources, owners, attachments):
        labels = self.physics.rigid_labels
        for frame in frames:
            if frame in roots:
                owners.setdefault(frame, name)
            else:
                link = f"{name}/{labels[frame].rsplit('/', 1)[-1]}"
                if link in sources:
                    raise ValueError(f"Duplicate relation node ID: {link!r}")
                sources[link] = _Source(name, frame)
                owners[frame] = link
        for frame in frames:
            if frame not in roots:
                index = self.incoming[frame]
                parent, _, kind = self.joints[index]
                attachments[owners[frame]] = _Attachment(
                    owners[parent], (index,), kind == newton.JointType.FIXED
                )

    def _add_robot(self, sources, owners, attachments):
        robot = self.task.robot
        robot_frames = set(self.physics.robot_bodies)
        for frame in robot_frames:
            owners[frame] = "robot"
        dofs = self.model.joint_qd_start.numpy()
        joint_by_dof = {
            int(dofs[index]): index
            for index, (_, child, _) in enumerate(self.joints)
            if child in robot_frames and dofs[index] < dofs[index + 1]
        }
        parts = tuple(
            part
            for part in robot.parts
            if part.kind != "base"
            and part.name in self.physics.bindings
            and self.physics.bindings[part.name].bodies
        )
        part_joints = {
            part.name: tuple(joint_by_dof[dof] for dof in self.physics.bindings[part.name].dofs)
            for part in parts
        }
        scopes = Counter(
            body
            for part in parts
            if part.kind != "gripper"
            for body in self.physics.bindings[part.name].bodies
        )
        # A shared rig can bind the same body set to several preset parts.
        # The nearest driven ancestor owns each shape on that rig.
        controlled = {
            self.joints[index][1]: f"robot/{part.name}" for part in parts for index in part_joints[part.name]
        }
        exclusive = {
            body: f"robot/{part.name}"
            for part in parts
            if part.kind != "gripper"
            for body in self.physics.bindings[part.name].bodies
            if scopes[body] == 1 and self._parent_body(body) >= 0
        }
        for body in robot_frames:
            ancestor = body
            while ancestor in robot_frames and ancestor not in controlled:
                ancestor = self._parent_body(ancestor)
            owners[body] = controlled.get(ancestor, exclusive.get(body, "robot"))
        for part in parts:
            name = f"robot/{part.name}"
            indices = part_joints[part.name]
            binding = self.physics.bindings[part.name]
            first = self.joints[indices[0]][1] if indices else binding.bodies[0]
            frame = first
            if part.kind == "arm":
                frame = next(
                    body
                    for body in binding.bodies
                    if self.physics.rigid_labels[body].endswith("/" + part.eef)
                )
            sources[name] = _Source("robot", frame)
        for part in parts:
            name = f"robot/{part.name}"
            indices = part_joints[part.name]
            roots = tuple(
                frame
                for frame in self.physics.bindings[part.name].bodies
                if owners[frame] == name and owners.get(self._parent_body(frame)) != name
            )
            mounts = tuple(self.incoming[frame] for frame in roots if frame in self.incoming)
            parent = (
                f"robot/{part.parent}"
                if part.parent
                else (owners.get(self._parent_body(roots[0]), "robot") if roots else "robot")
            )
            reading = tuple(dict.fromkeys((*mounts, *indices)))
            attachments[name] = _Attachment(
                parent, reading, all(self.joints[i][2] == newton.JointType.FIXED for i in reading)
            )

    @cached_property
    def direct(self):
        topology = self.topology
        scope = self.task.scene_prim + "/furniture/" if self.task.scene_prim else ""
        by_shape = ["room"] * len(self.labels)
        robot_frames = frozenset(self.physics.robot_bodies)
        for i, label in enumerate(self.labels):
            frame = int(self.bodies[i])
            if frame in robot_frames:
                by_shape[i] = topology.frames[frame]
            elif scope and label.startswith(scope):
                name = "room/" + label[len(scope) :].partition("/")[0]
                if name in self.furniture:
                    node = topology.frames.get(frame, name)
                    by_shape[i] = node if topology.sources[node].owner == name else name
        for name, shapes in self.shapes.items():
            for i in shapes:
                node = topology.frames.get(int(self.bodies[i]), name)
                by_shape[i] = node if topology.sources[node].owner == name else name
        return tuple(by_shape)

    @cached_property
    def colliders(self):
        return self._colliders(newton.ShapeFlags.COLLIDE_SHAPES)

    @cached_property
    def mpm_colliders(self):
        return self._colliders(newton.ShapeFlags.COLLIDE_PARTICLES)

    def _colliders(self, flag):
        grouped = {name: [] for name in self.topology.sources}
        inactive = self.inactive_bodies
        for i, name in enumerate(self.direct):
            if (self.flags[i] & int(flag)) and int(self.bodies[i]) not in inactive:
                grouped[name].append(i)
        return {name: tuple(shapes) for name, shapes in grouped.items()}

    @cached_property
    def particle_colliders(self):
        """Map authored rigid shapes to the equivalent live particle contact shapes."""
        particle_flag = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        by_label = {
            (owner, label): i
            for i, (owner, label) in enumerate(zip(self.direct, self.labels, strict=True))
            if self.flags[i] & particle_flag
        }
        return tuple(
            i if self.flags[i] & particle_flag else by_label.get((owner, f"{label}/cloth_support"), -1)
            for i, (owner, label) in enumerate(zip(self.direct, self.labels, strict=True))
        )

    @cached_property
    def fixed_bodies(self):
        """Find bodies rigidly connected to the world or a kinematic base."""
        world_fixed = {-1}
        body_flags = self.model.body_flags.numpy()
        world_fixed.update(np.flatnonzero(body_flags & int(newton.BodyFlags.KINEMATIC)))
        enabled = self.model.joint_enabled.numpy()
        fixed_joints = tuple(
            (parent, child)
            for index, (parent, child, kind) in enumerate(self.joints)
            if enabled[index] and kind == newton.JointType.FIXED
        )
        while True:
            connected = {
                body
                for parent, child in fixed_joints
                if parent in world_fixed or child in world_fixed
                for body in (parent, child)
            }
            if connected <= world_fixed:
                return frozenset(world_fixed)
            world_fixed.update(connected)

    @cached_property
    def fixed(self):
        world_fixed = self.fixed_bodies
        anchored = set()
        for name, frames, _, _ in self.physics.objects:
            # The entity follows the same root as Physics.root_pose. A mechanism
            # can also have a disconnected free component, such as a removable lid.
            if name in self.rigid_names and (not frames or frames[0] in world_fixed):
                anchored.add(name)
        # Render-only scene markers can have an authored anchor and no model body.
        anchored.update(name for name in self.rigid_names - self.shapes.keys() if self.objects[name].fixed)
        for name in self.furniture:
            frame = self.topology.sources[name].frame
            if frame in world_fixed:
                anchored.add(name)
        if self.physics.robot_bodies and not self.task.robot.mobile:
            anchored.add("robot")
        return frozenset(anchored)

    @cached_property
    def surfaces(self):
        fixtures = {obj.name for obj in self.task.fixtures}
        return frozenset(("room", *self.furniture)) | (self.fixed & fixtures)

    @cached_property
    def surface_shapes(self):
        sources = self.topology.sources
        return tuple(
            i
            for name, shapes in self.colliders.items()
            if sources[name].owner in self.surfaces
            for i in shapes
        )

    def _endpoint(self, name, *, mpm=False):
        sources = self.topology.sources
        if name not in sources:
            raise ValueError(f"Unknown relation node: {name!r}")
        source = sources[name]
        colliders = self.mpm_colliders if mpm else self.colliders
        shapes = colliders[name]
        if source.owner == name:
            shapes += tuple(
                i
                for link, info in sources.items()
                if link != name and info.owner == name
                for i in colliders[link]
            )
        if name in self.groups:
            shapes = tuple(i for member in self.groups[name] for i in self.endpoint(member, mpm=mpm).shapes)
        return _Endpoint(name, shapes, source.frame)

    def _bearing_shapes(self, endpoint, site):
        """Resolve a named bearing surface to its registered or enclosing USD colliders."""
        owner = self.topology.sources[endpoint.parent].owner
        root = Sdf.Path(self.furniture.get(owner, f"/{prim_name(owner)}"))
        path = root.AppendPath(site)

        def colliders(paths):
            return tuple(
                i
                for i in endpoint.shapes
                if any(
                    _under_prim(self.labels[i], part) or self.labels[i].startswith(part + "_convex_")
                    for part in paths
                )
            )

        for surface, paths in self.work_surfaces:
            if path == Sdf.Path(surface):
                return colliders(paths)
        # Empty operation frames belong to their nearest enclosing collision subtree.
        while path.HasPrefix(root):
            shapes = colliders((str(path),))
            if shapes:
                return shapes
            path = path.GetParentPath()
        return ()

    def _parts(self, name, *, mpm=False):
        return _split_frames(self, name, self.endpoint(name, mpm=mpm).shapes)

    def environment_parents(self, contacts, child):
        touching = {self.direct[i] for i in contacts.counterparts(child.shapes) if i >= 0}
        return tuple(
            _Endpoint(name, self.colliders[name])
            for name in sorted(touching)
            if self.topology.sources[name].owner in self.surfaces
        )

    def contacts(self, env):
        if self.contact_pose is not env.body_q:
            if env.forces is None:
                empty = np.empty((0, 3))
                self.contact_rows = _Contacts(np.empty((0, 2), dtype=int), empty, empty)
            else:
                observables = self.physics.rigid_observables
                rows = RigidContacts(observables.contacts)
                _, _, normal, friction = contact_records(env)
                self.contact_rows = _Contacts(rows.pair, normal, normal + friction)
            self.contact_pose = env.body_q
        return self.contact_rows

    def geometry(self, env):
        if self.geometry_pose is not env.body_q:
            self.shape_poses = _ShapePoses(env, self)
            self.geometry_pose = env.body_q
        return self.shape_poses

    def _site(self, name, path):
        if name in self.furniture:
            stage = self.room_stage
            root_prim = stage.GetPrimAtPath(self.furniture[name])
            links = tuple(
                i
                for i, label in enumerate(self.physics.rigid_labels)
                if label == self.furniture[name] or label.startswith(self.furniture[name] + "/")
            )
        else:
            obj = self.objects[name]
            stage = reference_stage(
                prim_name(name),
                obj.usd_path,
                obj.pose,
                obj.scale,
                actor_pose=True,
                invisible_prims=obj.invisible_prims,
            )
            root_prim = stage.GetDefaultPrim()
            links = self.physics.rigid_links(name)
        prim = root_prim if path == "." else stage.GetPrimAtPath(root_prim.GetPath().AppendPath(path))
        if not prim:
            raise ValueError(f"{name}: unknown USD site {path!r}")
        paths = tuple((self.physics.rigid_labels[i], i) for i in links)
        ancestors = prim.GetPath().GetPrefixes()
        matches = tuple((label, i) for label, i in paths if any(str(p) == label for p in ancestors))
        cache = UsdGeom.XformCache()
        matrix = cache.GetLocalToWorldTransform(prim)
        if not links:
            return -1, _usd_pose(matrix)
        # A site above the authored rigid body follows the asset's root body.
        label, frame = max(matches, key=lambda match: len(match[0])) if matches else paths[0]
        frame_prim = stage.GetPrimAtPath(label)
        if not frame_prim:
            raise ValueError(f"{name}: no authored USD frame for {label}")
        local = matrix * cache.GetLocalToWorldTransform(frame_prim).RemoveScaleShear().GetInverse()
        return frame, _usd_pose(local)

    def _cavity(self, endpoint):
        shapes = tuple(i for i in endpoint.shapes if self.types[i] != newton.GeoType.PLANE)
        if not shapes:
            return None
        points, faces, offset = [], [], 0
        for i in shapes:
            vertices, triangles = self.mesh(i)
            points.append(vertices)
            faces.append(triangles + offset)
            offset += len(vertices)
        vertices = np.concatenate(points)
        mesh = wp.Mesh(
            points=wp.array(vertices, dtype=wp.vec3, device=self.model.device),
            indices=wp.array(np.concatenate(faces).ravel(), dtype=int, device=self.model.device),
        )
        return _Cavity(endpoint, mesh, vertices.min(axis=0), vertices.max(axis=0))

    def _reservoir(self, endpoint):
        surfaces = [
            Surface(self.labels[i], None, *self.mesh(i), convex=self.types[i] == newton.GeoType.CONVEX_MESH)
            for i in endpoint.shapes
            if self.types[i] != newton.GeoType.PLANE
        ]
        return reservoir_mesh(surfaces)

    def _shape_mesh(self, index):
        if self.types[index] == newton.GeoType.PLANE:
            return None
        vertices, triangles = self.mesh(index)
        return wp.Mesh(
            points=wp.array(vertices, dtype=wp.vec3, device=self.model.device),
            indices=wp.array(triangles.ravel(), dtype=int, device=self.model.device),
        )

    def _mesh(self, i):
        kind = newton.GeoType(int(self.types[i]))
        if kind == newton.GeoType.CONVEX_MESH:
            cooked = self.model.shape_source[i]
            vertices = np.asarray(cooked.vertices) * self.scales[i]
            triangles = np.asarray(cooked.indices).reshape(-1, 3)
        else:
            vertices, triangles = collision_mesh(self.model, i, kind, self.scales[i])
        return transform_points(self.transforms[i], vertices), triangles


class _ShapePoses:
    """Collider poses and broad-phase bounds for this control frame."""

    def __init__(self, env, scene):
        self.scene = scene
        self.poses = np.vstack((env.body_q, IDENTITY))
        lower, upper = scene.shape_bounds
        local_center = (lower + upper) / 2
        local_half = (upper - lower) / 2
        local_rotation = quat_matrix(scene.transforms[:, 3:])
        body_poses = self.poses[scene.bodies]
        body_rotation = quat_matrix(body_poses[:, 3:])
        rotations = body_rotation @ local_rotation
        centers = (
            (body_rotation @ scene.transforms[:, :3, None])[:, :, 0]
            + body_poses[:, :3]
            + (rotations @ local_center[:, :, None])[:, :, 0]
        )
        half = (np.abs(rotations) @ local_half[:, :, None])[:, :, 0]
        self.lower = centers - half
        self.upper = centers + half
        self.results = {}
        self.collider_bounds = {}
        self.cloth_meshes = {}

    def supports(self, env, child, previous, targets=None, gaps=BOUNDARY_M):
        key = child, previous, targets, gaps
        if key not in self.results:
            self.results[key] = _geometric_supports(env, self.scene, self, child, previous, targets, gaps)
        return self.results[key]

    def cloth_bearing(self, env, child, parent, tolerance):
        """Count live cloth vertices within VBD bearing response distance above parent."""
        key = child, parent, tolerance
        if key not in self.results:
            first, points, lower, upper, first_margin = self._cloth_mesh(env, child)
            second, other, other_lower, other_upper, second_margin = self._cloth_mesh(env, parent)
            margin = min(tolerance, (first_margin + second_margin) * 0.5)
            bound = margin + PRECISION_M
            child_points = points[
                ((other_lower - bound <= points) & (points <= other_upper + bound)).all(axis=1)
            ]
            parent_points = other[((lower - bound <= other) & (other <= upper + bound)).all(axis=1)]
            count = 0
            device = self.scene.model.device
            for mesh, samples, sign in (
                (second.id, child_points, 1.0),
                (first.id, parent_points, -1.0),
            ):
                if not len(samples):
                    continue
                hits = wp.empty(len(samples), dtype=int, device=device)
                wp.launch(
                    _cloth_bearing_points,
                    len(samples),
                    inputs=[
                        mesh,
                        wp.array(samples, dtype=wp.vec3, device=device),
                        float(bound),
                        float(margin),
                        PRECISION_M,
                        float(sign),
                    ],
                    outputs=[hits],
                    device=device,
                )
                count += int(hits.numpy().sum())
            self.results[key] = count
        return self.results[key]

    def _cloth_mesh(self, env, name):
        if name not in self.cloth_meshes:
            span, _, triangles = self.scene.cloths[name]
            points = env.cloth_positions(name)
            model = self.scene.model
            margin = self.scene.physics.cloth_contact[0]
            if model.particle_contact_material_id is not None:
                material = int(model.particle_contact_material_id[span.start : span.start + 1].numpy()[0])
                if material >= 0:
                    margin = float(model.particle_contact_material_properties.numpy()[material, 2])
            mesh = wp.Mesh(
                points=wp.array(points, dtype=wp.vec3, device=model.device),
                indices=wp.array(triangles.ravel(), dtype=int, device=model.device),
            )
            self.cloth_meshes[name] = mesh, points, points.min(axis=0), points.max(axis=0), margin
        return self.cloth_meshes[name]

    def collision_bounds(self, shapes):
        """Project live collider vertices onto the world axes for a sample inside a cavity."""
        if shapes not in self.collider_bounds:
            points = tuple(
                transform_points(self.poses[self.scene.bodies[i]], self.scene.mesh(i)[0])
                for i in shapes
                if self.scene.types[i] != newton.GeoType.PLANE
            )
            if points:
                vertices = np.concatenate(points)
                self.collider_bounds[shapes] = vertices.min(axis=0), vertices.max(axis=0)
            else:
                self.collider_bounds[shapes] = None
        return self.collider_bounds[shapes]

    def mesh_inputs(self, indices, points, direction):
        frames = self.scene.bodies[indices]
        poses = self.poses[frames]
        rotation = quat_matrix(poses[:, 3:])
        origins = (rotation.transpose(0, 2, 1) @ (points - poses[:, :3])[:, :, None])[:, :, 0]
        directions = rotation[:, 2, :] * direction
        meshes = [0 if (mesh := self.scene.shape_mesh(int(index))) is None else mesh.id for index in indices]
        planes = self.scene.types[indices] == newton.GeoType.PLANE
        transforms = self.scene.transforms[indices]
        return meshes, origins, directions, planes, transforms


def holds(env, edge: Relation, *, was_true: bool = False) -> bool:
    """Evaluate the edge and all its instantaneous conditions on one control frame."""
    if isinstance(edge.geometry, (PlacementBounds, PlacementCylinder, ProjectedBox)):
        return _placement_volume(env, edge, was_true) and (
            not (edge.released or edge.stationary is not None or edge.pose_tolerance is not None)
            or _conditions_hold(env, _scene(env), edge, was_true)
        )
    scene = _scene(env)
    match edge.kind:
        case "on":
            present = _relation_on(env, scene, edge, was_true)
        case "in":
            present = _relation_in(env, scene, edge, was_true)
        case "hang" | "insert":
            present = _relation_at_site(env, scene, edge, was_true)
        case "held":
            present = _held_force(env, scene, edge, was_true) is not None
        case "attached":
            present = _attached(env, scene, edge)
        case "retained":
            present = any(
                _matches_parent(scene, edge.child, child) and _matches_parent(scene, edge.parent, parent)
                for child, parent in _body_relation_pairs(scene, env.physics.active_attachment_pairs())
            )
    return present and _conditions_hold(env, scene, edge, was_true)


def held_by(env, subject: str, selector: str, threshold_n: float = GRIP_N[0]) -> bool:
    """Check complete-finger grasps, with a per-finger force threshold in N."""
    arms = (
        robot_arms(env)
        if selector in ("either", "both")
        else (f"{selector}_arm" if selector in ("left", "right") else selector,)
    )
    held = (grip_load(finger_contacts(env, arm, subject), threshold_n) is not None for arm in arms)
    return all(held) if selector == "both" else any(held)


def is_released(
    env,
    subject: str,
    threshold_n: float = RelationThresholds().release_n[0],
    *,
    single_finger_n: float | None = None,
) -> bool:
    """Check that no arm holds the object across all fingers or pushes it heavily with one finger (N)."""
    limit_n = max(SINGLE_FINGER_RELEASE_N if single_finger_n is None else single_finger_n, threshold_n)
    for arm in robot_arms(env):
        forces = finger_contacts(env, arm, subject)
        if grip_load(forces, threshold_n) is not None or any(force > limit_n for force in forces):
            return False
    return True


def node_state(env, subject: str, *, containers: tuple[Relation, ...] = ()) -> NodeState:
    """Read one object's state, optionally measuring material in the supplied containers."""
    parents = ()
    if containers:
        scene = _scene(env)
        points = _child_samples(env, scene, subject, False, CAVITY_IMMERSION[0])
        assigned = np.full(len(points), None, dtype=object)
        claimed = np.zeros(len(points), dtype=bool)
        material = subject in scene.particles
        for edge in containers:
            if edge.geometry is None:
                inside = np.zeros(len(points), dtype=bool)
                for piece in _cavity_parts(env, scene, edge, mpm=material):
                    inside |= _cavity_mask(
                        env,
                        scene,
                        scene.cavity(piece),
                        points,
                        edge.thresholds,
                        False,
                        material=material,
                    )
            else:
                inside, _ = _bounds_mask(env, scene, edge, points, False)
            assigned[inside & ~claimed] = edge.parent
            claimed |= inside
        parents = tuple(assigned)
    return _node_state(env, subject, parents)


def behavior_field(env, subject: str, field: str):
    """Read one recording field of a node's behavior in its original value type."""
    declaration = env.task.object(subject).behavior_type
    if field not in declaration.recording_fields:
        raise ValueError(f"Behavior node {subject!r} does not publish recording field {field!r}")
    return getattr(env.behavior(subject), field)


def behavior_in_state(env, subject: str, group: str, value: str) -> bool:
    """Check a node's declared discrete state without reading its other fields."""
    return (group, value) in env.behavior(subject).named_states(env.physics)


def behavior_sample(env, subject: str, field: str):
    """Read a process measurement explicitly preserved by the asset's snapshot declaration."""
    declaration = env.task.object(subject).behavior_type
    if field not in declaration.snapshot_fields:
        raise ValueError(f"Behavior node {subject!r} does not preserve sample {field!r}")
    return getattr(env.behavior(subject), field)


def edge_joint_readings(env, child: str) -> tuple[JointReading, ...]:
    """Read the joints on a link's parent edge without measuring the tree."""
    scene = _scene(env)
    return _joint_readings(env, scene, scene.topology.attachments[child].joints)


def joint_reading(env, subject: str, joint: str) -> JointReading:
    """Read an entity's named joint edge, including authored locked scalar joints."""
    if (position := get(env.task.object(subject).locked_joint_positions, joint)) is not None:
        return JointReading(joint, "locked", (position,), (0.0,))
    index, coordinate, dof = env.joint_indices(subject, joint)
    model = env.physics.model
    kind = newton.JointType(int(model.joint_type.numpy()[index])).name.lower()
    return _joint_sample(
        env,
        joint,
        kind,
        slice(coordinate, int(model.joint_q_start.numpy()[index + 1])),
        slice(dof, int(model.joint_qd_start.numpy()[index + 1])),
    )


def joint_position(env, subject: str, joint: str) -> float:
    """Read a scalar joint position at the current physics substep."""
    return env.physics.joint(subject, joint)


def joint_target(env, subject: str, joint: str) -> float:
    """Read a scalar joint's applied drive position target at the current substep."""
    return env.physics.joint_target(subject, joint)


def joint_indices(env, subject: str, joint: str) -> tuple[int, int, int]:
    """Return the Newton joint, coordinate, and DOF indices of an authored joint."""
    return env.joint_indices(subject, joint)


def joint_child_body(env, subject: str, joint: str) -> int:
    """Return the Newton body index on the child side of an authored joint edge."""
    index, _, _ = joint_indices(env, subject, joint)
    physics = env.physics
    if hasattr(type(physics), "substep_joint_q"):
        return int(physics.joint_child[index])
    return int(physics.model.joint_child.numpy()[index])


def joint_coordinate(env, subject: str, joint: str):
    """Read the published scalar coordinate in Newton's native array precision."""
    _, coordinate, _ = joint_indices(env, subject, joint)
    return env.joint_q[coordinate]


def joint_limits(env, subject: str, joint: str):
    """Return Newton's lower and upper limits for an authored scalar joint."""
    _, _, dof = joint_indices(env, subject, joint)
    model = env.physics.model
    return tuple(array.numpy()[dof] for array in (model.joint_limit_lower, model.joint_limit_upper))


def joint_positions(env, entity: str, names: str | tuple[str, ...]) -> np.ndarray:
    """Read the published scalar coordinates in the requested joint order."""
    names = (names,) if isinstance(names, str) else names
    return env.joint_q[[joint_indices(env, entity, name)[1] for name in names]]


def gripper_coordinates(env, arm: str, *, substep: bool = False) -> np.ndarray:
    """Read the gripper's coordinates at the requested physical sample."""
    if substep:
        physics = env.physics
        positions = (
            physics.substep_joint_q()
            if hasattr(type(physics), "substep_joint_q")
            else physics.state_0.joint_q.numpy()
        )
    else:
        positions = env.joint_q
    return positions[list(env.binding(env.gripper(arm).name).coordinates)]


def mean_gripper_travel(env, arm: str):
    """Read the mean gripper coordinate as a fraction of the first finger joint's travel."""
    gripper = env.gripper(arm)
    return (gripper_coordinates(env, arm).mean() - gripper.closed[0]) / (gripper.open[0] - gripper.closed[0])


def bind_joint_travel(env, label: str, names: str | tuple[str, ...]) -> JointTravel:
    """Bind the available travel of the named joints to their Newton coordinates."""
    names = (names,) if isinstance(names, str) else names
    coordinates, minima, ranges = [], [], []
    for name in names:
        lower, upper = joint_limits(env, label, name)
        if lower != upper:
            coordinates.append(joint_indices(env, label, name)[1])
            minima.append(lower)
            ranges.append(upper - lower)
    if not coordinates:
        raise ValueError(f"No bounded joints for {label!r}: {names}")
    return JointTravel(tuple(coordinates), np.asarray(minima), np.asarray(ranges))


def joint_travel_fractions(env, binding: JointTravel, *, substep: bool = False) -> np.ndarray:
    """Measure each bound coordinate as a fraction of its travel at the requested sample."""
    if substep:
        physics = env.physics
        positions = (
            physics.substep_joint_q()
            if hasattr(type(physics), "substep_joint_q")
            else physics.state_0.joint_q.numpy()
        )
    else:
        positions = env.joint_q
    return (positions[list(binding.coordinates)] - binding.lower) / binding.travel


def node_collision_shapes(env, node: str) -> tuple[int, ...]:
    """Return a node's collision shape indices in this model, including its links for an entity."""
    return _scene(env).endpoint(node).shapes


def fixed_body_ids(env) -> frozenset[int]:
    """Return the model body IDs rigidly attached to the world or a kinematic base."""
    return _scene(env).fixed_bodies - {-1}


def furniture_prim_path(scene_prim: str | None, node: str) -> str | None:
    """Return the owning furniture prim path for a furniture entity or link ID."""
    owner, _, _ = node.removeprefix("room/").partition("/")
    return f"{scene_prim}/furniture/{owner}" if node.startswith("room/") else None


def rigid_contact_loads(env, node: str) -> tuple[RigidContactLoad, ...]:
    """Return raw current-frame rigid contact loads by direct parent node ID."""
    scene = _scene(env)
    scene.endpoint(node)  # Use the same node validation as the other relation queries.
    return tuple(_node_loads(scene, scene.contacts(env))[node])


def box_footprint(points):
    """Return the convex world-XY footprint and world-Z bounds of a box in metres."""
    return MultiPoint(points[:, :2]).convex_hull.buffer(0), points[:, 2].min(), points[:, 2].max()


def measure_relation_graph(
    env,
    *,
    sites: tuple[Relation, ...] = (),
    previous: SceneGraph | None = None,
    include_retention: bool = False,
    allow_unparented: bool = False,
) -> SceneGraph:
    """Measure relations and optionally retain nodes without a measured parent."""
    return _measure_tree(env, _scene(env), sites, previous, include_retention, allow_unparented)


def export_relation_graph(
    env,
    *,
    sites: tuple[Relation, ...] = (),
    previous: SceneGraph | None = None,
    allow_unparented: bool = False,
) -> dict:
    """Measure the tree and return a payload directly accepted by json.dumps()."""
    return measure_relation_graph(
        env, sites=sites, previous=previous, allow_unparented=allow_unparented
    ).to_dict()


def relation_subtree(graph: dict, node: str) -> list[str]:
    """Return the node and its descendants in breadth-first tree order."""
    children = {record["id"]: [] for record in graph["nodes"]}
    for edge in graph["edges"]:
        children[edge["parent"]].append(edge["child"])
    subtree = [node]
    for child in subtree:
        subtree.extend(children[child])
    return subtree


def relation_ancestors(graph: dict, node: str) -> list[str]:
    """Return ancestors from the immediate parent through world, excluding node."""
    parents = {record["id"]: None for record in graph["nodes"]}
    parents.update((edge["child"], edge["parent"]) for edge in graph["edges"])
    chain = []
    while (node := parents[node]) is not None:
        chain.append(node)
    return chain


def changed_relation_parents(before: dict, after: dict) -> list[str]:
    """Return sorted IDs present in both trees whose parent changed."""
    old_parents = {edge["child"]: edge["parent"] for edge in before["edges"]}
    return sorted(
        edge["child"]
        for edge in after["edges"]
        if edge["child"] in old_parents and edge["parent"] != old_parents[edge["child"]]
    )


def world_poses(graph: SceneGraph, *, root_pose: Pose = IDENTITY) -> tuple[tuple[str, Pose | None], ...]:
    """Compose parent-relative poses from world, returning (ID, pose) in graph node order.

    A missing edge pose propagates to descendants. Sites and secondary contacts do not
    affect composition because edge poses must be resolved into the parent node frame.
    """
    children = {node.id: [] for node in graph.nodes}
    for edge in graph.edges:
        if edge.pose_in_site:
            raise ValueError(f"{edge.child}: resolve the pose site before composing world poses.")
        children[edge.parent].append(edge)
    poses = {"world": root_pose}
    pending = ["world"]
    for parent in pending:
        for edge in children[parent]:
            parent_pose = poses[parent]
            poses[edge.child] = (
                _compose(parent_pose, edge.pose)
                if parent_pose is not None and edge.pose is not None
                else None
            )
            pending.append(edge.child)
    return tuple((node.id, poses[node.id]) for node in graph.nodes)


def carried_envelope(env, graph, measured, roots):
    """Measure the shared navigation half-width of the carried relation subtrees."""
    nodes = frozenset(node for root in roots for node in relation_subtree(graph, root))
    payload = shp.union_all([measured.outline(env, node)[0] for node in sorted(nodes)])
    return PayloadEnvelope(nodes, float(shp.minimum_bounding_radius(payload)))


def plan_base_route(floor, robot, obstacles, start, goal, name, *, carry_half_width_m=0.0):
    """Plan a route between measured base poses in the specified scene or scene intersection."""
    origin, destination = shp.Point(start[:2]), shp.Point(goal[:2])
    navigation = route_connections(
        floor.geometry,
        obstacles,
        origin,
        (RouteTarget(name, destination),),
        robot.radius_m + MARGIN_M + carry_half_width_m,
    )
    return _navigation_plan(floor, robot, obstacles, navigation, destination, start, goal, carry_half_width_m)


def docking_readings(env, measured):
    """Measure reserved docking slices at the current base pose."""
    surfaces = collision_surfaces(env, robot_bodies=docking_bodies(env))
    return tuple(
        DockingReading(space, reserved_overlaps(space, measured.surfaces))
        for space in docking_spaces(surfaces, measured.floor.height, DOCKING_BAND_M)
    )


def ground_approach_reading(target, support, measured, pose, movable, *, body):
    """Read the ground reservation using the already resolved bearing geometry."""
    excluded = {(part.shape_index, part.name) for part in support.colliders}
    colliders = (part for part in movable if (part.shape_index, part.name) not in excluded)
    space = ground_approach_space(
        measured.robot,
        pose,
        target.geometry,
        measured.floor.height,
        support.footprint,
        body,
        support.height,
        target.name.partition("/")[0],
    )
    return DockingReading(space, reserved_overlaps(space, colliders))


def station_ik(env, base, goals, *, collision=None):
    """Read discrete end-effector and pre-approach IK at one base pose."""
    trials, approaches = [], []
    if goals:
        # Keep scene colliders at their settled frame while testing many moving bases.
        frames = tuple(env.ik_chain(goal.arm).root_pose() for goal in goals)
        with positioned_base(env, base):
            for goal, frame in zip(goals, frames, strict=True):
                trial, approach = _station_goal_ik(env, goal, frame, collision)
                trials.append(trial)
                if approach is not None:
                    approaches.append(approach)
    return tuple(trials), tuple(approaches)


def _station_goal_ik(env, goal, frame, collision):
    from sim.utils.tools import grasp_openings  # noqa: PLC0415 Robot tools use the measured scene relations.

    def solve():
        trial = pose_ik(env, goal.arm, goal.tool_pose, collision=collision, collision_frame=frame)
        approach = None
        if trial.joints is not None and goal.approach_pose is not None:
            approach = pose_ik(
                env,
                goal.arm,
                goal.approach_pose,
                seed=trial.joints,
                collision=collision,
                collision_frame=frame,
            )
        return trial, approach

    result = solve()
    trial, approach = result
    if (
        goal.jaw_resolution_m is None
        or (approach is not None and approach.joints is not None)
        or trial.position_error_m > POSITION_TOLERANCE
        or trial.orientation_error > ORIENTATION_TOLERANCE
    ):
        return result

    gripper = env.gripper(goal.arm)
    coordinates = list(env.binding(gripper.name).coordinates)
    cached = env.joint_q[coordinates].copy()
    physical = env.physics.state_0.joint_q
    original = physical.numpy()
    sample = original.copy()
    try:
        for opening in grasp_openings(env, gripper.name, goal.jaw_resolution_m):
            targets = gripper.target(opening)
            if np.array_equal(sample[coordinates], targets.astype(sample.dtype)):
                continue
            sample[coordinates] = targets
            env.joint_q[coordinates] = targets
            physical.assign(sample)
            trial, approach = solve()
            if approach is not None and approach.joints is not None:
                return replace(trial, jaw_opening=opening), replace(approach, jaw_opening=opening)
    finally:
        env.joint_q[coordinates] = cached
        physical.assign(original)
    return result


def search_station(
    env,
    measured,
    target,
    component,
    *,
    goals=(),
    support=None,
    movable_surfaces=(),
    docking,
    collision=None,
):
    """Search reachable positions and planar headings inside a registered stand zone."""
    area = component.intersection(target.stand) if goals else target.zone(component)
    zone = area.buffer(-POSITION_TOLERANCE_M)
    if zone.is_empty:
        return StationSearch(None, 0, "no_clear_zone")
    original = env.robot_base_pose()
    yaw = _yaw(original)
    if support is not None:
        floor = measured.floor.height
        body = projected_outline(support.colliders, floor + PRECISION_M, support.height)
    tested = 0
    best_error = np.inf
    best_ik = ()
    for base in _station_poses(original, target.geometry, zone):
        tested += 1
        point = shp.Point(base[:2])
        clearance = float(component.boundary.distance(point))
        bands = []
        for reading in docking:
            shape = rotate(reading.space.geometry, _yaw(base) - yaw, tuple(original[:2]), use_radians=True)
            offset = base[:2] - original[:2]
            space = replace(reading.space, geometry=translate(shape, *offset))
            overlaps = reserved_overlaps(space, measured.surfaces)
            if any(overlap.depth_m > POSITION_TOLERANCE_M for overlap in overlaps):
                break
            bands.append(DockingReading(space, overlaps))
        else:
            ground = None
            if support is not None:
                ground = ground_approach_reading(target, support, measured, base, movable_surfaces, body=body)
                if any(overlap.depth_m > POSITION_TOLERANCE_M for overlap in ground.overlaps):
                    continue
            trials, approaches = station_ik(env, base, goals, collision=collision)
            ready = {trial.arm for trial in approaches if trial.joints is not None}
            if not goals or any(
                trial.joints is not None and (goal.approach_pose is None or trial.arm in ready)
                for goal, trial in zip(goals, trials, strict=True)
            ):
                path = _base_path(component, shp.Point(original[:2]), point)
                return StationSearch(
                    Station(base, clearance, path, trials, approaches, tuple(bands), ground),
                    tested,
                )
            error = min(
                trial.position_error_m / POSITION_TOLERANCE + trial.orientation_error / ORIENTATION_TOLERANCE
                for trial in trials
            )
            if error < best_error:
                best_error, best_ik = error, trials
    return StationSearch(None, tested, "no_clear_reachable_pose", best_ik)


def plan_navigation(env, target, *, carry=()):
    """Plan from a settled frame to a node ID or a world [x, y, yaw] in metres and radians."""
    if not env.task.robot.planar_base:
        raise NavigationError("Navigation requires a controlled planar base.")
    tree = work_surface_sites(env, measure_relation_graph(env, sites=relation_sites(env.task.params)))
    graph = tree.to_dict()
    edges = {edge["child"]: edge for edge in graph["edges"]}
    measured = route_geometry(env, edges, graph)
    start_pose = np.asarray(edges["robot"]["pose"])
    origin = shp.Point(start_pose[:2])
    floor, robot = measured.floor, measured.robot
    if isinstance(target, str):
        if target not in edges or target == "room" or "robot" in (target, *relation_ancestors(graph, target)):
            raise NavigationError("Expected the ID of a scene entity or link.")
        work = _node_target(env, tree, graph, edges, measured, target)
        yaw = None
        # Keep tracking tolerance available on both sides of a stand-zone boundary.
        stand = work.zone(floor.geometry).buffer(-POSITION_TOLERANCE_M)
        route_target = RouteTarget(target, stand)
    else:
        x, y, yaw = target
        route_target = RouteTarget("base_pose", shp.Point(x, y))
    payload = carried_envelope(
        env, graph, measured, (*carry, *(edge.child for edge in tree.edges if edge.kind == "held"))
    )
    obstacles = tuple(item for item in measured.obstacles if item.name not in payload.nodes)
    radius = robot.radius_m + MARGIN_M + payload.half_width_m
    navigation = route_connections(floor.geometry, obstacles, origin, (route_target,), radius)
    (connection,) = navigation.connections
    stand = shp.Polygon()
    goal = None
    if connection.connected:
        component = navigation.components[connection.component]
        stand = work.zone(component) if yaw is None else route_target.zone(component)
        if yaw is None:
            choice = search_station(
                env, measured, work, component, docking=docking_readings(env, measured)
            ).station
            if choice is not None:
                goal = choice.pose
            else:
                navigation = replace(navigation, connections=(Connection(target, False, ()),))
        else:
            goal = np.r_[x, y, start_pose[2], Rotation.from_euler("z", yaw).as_quat()]
    return _navigation_plan(
        floor, robot, obstacles, navigation, stand, start_pose, goal, payload.half_width_m
    )


def navigation_limits(env):
    """Return the planar speed and acceleration limits from the active robot preset."""
    robot = env.task.robot
    acceleration = robot.base_acceleration
    if acceleration is None:
        raise NavigationError("The robot preset does not declare a planar base acceleration limit.")
    return np.asarray(robot.max_vel), acceleration


def execute_navigation(env, plan, advance_velocity):
    """Track the XY path, turn to the final heading and wait for zero base velocity.

    advance_velocity applies one base-frame [vx, vy, wz] command while holding the other
    robot joints. It returns whether the episode may continue.
    """
    physics = env.physics
    started = physics.sim_time
    if plan is None:
        return NavigationResult(False, tuple(map(float, env.robot_base_pose())), 0.0)
    goal = plan.goal_pose
    limits, acceleration = navigation_limits(env)
    dt = physics.control_dt
    command = np.zeros(3)
    component = plan.component.buffer(POSITION_TOLERANCE_M)
    moves = [(point, None) for point in list(plan.path.coords)[1:]]
    moves.append((goal[:2], _yaw(goal)))
    ramp_s = max(limits) / acceleration
    reached, active = True, True
    for xy, heading in moves:
        pose = env.robot_base_pose()
        angle = 0.0 if heading is None else abs(_angle_error(heading, _yaw(pose)))
        nominal_s = np.linalg.norm(xy - pose[:2]) / min(limits[:2]) + angle / limits[2]
        timeout = ceil((nominal_s + ramp_s + 6 * SETTLE_SECONDS) / dt)
        for _ in range(timeout):
            pose = env.robot_base_pose()
            if not component.covers(shp.Point(pose[:2])):
                break
            yaw = _yaw(pose)
            rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            offset = xy - pose[:2]
            turn = 0.0 if heading is None else _angle_error(heading, yaw)
            near = np.linalg.norm(offset) <= POSITION_TOLERANCE_M and abs(turn) <= YAW_TOLERANCE_RAD
            if near and not command.any() and _base_settled(physics.base_velocity()):
                break
            desired = np.zeros(3) if near else np.r_[rotation.T @ offset, turn] / ramp_s
            # Scaling XY together preserves the direction of the current path segment.
            desired[:2] /= max(1.0, max(np.abs(desired[:2]) / limits[:2]))
            desired[2] = np.clip(desired[2], -limits[2], limits[2])
            command = _base_ramp(command, desired, acceleration * dt)
            active = advance_velocity(command)
            if not active:
                break
        else:
            reached = False
            break
        if not active or not component.covers(shp.Point(env.robot_base_pose()[:2])):
            reached = False
            break
    if active:
        for _ in range(ceil((2 * ramp_s + SETTLE_SECONDS) / dt)):
            command = _base_ramp(command, np.zeros(3), acceleration * dt)
            active = advance_velocity(command)
            if not active or (not command.any() and _base_settled(physics.base_velocity())):
                break
        else:
            reached = False
    final = env.robot_base_pose()
    reached = bool(
        reached
        and active
        and np.linalg.norm(final[:2] - goal[:2]) <= POSITION_TOLERANCE_M
        and abs(_angle_error(_yaw(goal), _yaw(final))) <= YAW_TOLERANCE_RAD
        and component.covers(shp.Point(final[:2]))
        and (plan.stand.geom_type == "Point" or plan.stand.covers(shp.Point(final[:2])))
    )
    return NavigationResult(reached, tuple(map(float, final)), physics.sim_time - started)


def route_geometry(env, edges, graph):
    """Measure the walkable floor, chassis envelope, and posed route obstacles."""
    entities = tuple(node["id"] for node in graph["nodes"] if node["type"] == "entity")
    owners = {index: name for name in ("room", *entities) for index in node_collision_shapes(env, name)}
    rigid = {
        surface.shape_index: replace(surface, owner=owners[surface.shape_index])
        for surface in collision_surfaces(env)
    }
    cloth = {
        name: Surface(name, name, env.cloth_positions(name), np.asarray(triangles).reshape(-1, 3))
        for name, (_, _, triangles) in env.physics.cloths
    }
    surfaces = (*rigid.values(), *cloth.values())
    floor = _scene_floor(env, surfaces)
    robot = robot_envelope(env, floor.height, chassis_bounds(env))
    obstacle_surfaces = [
        surface for surface in surfaces if surface.owner in edges and edges[surface.owner]["parent"] == "room"
    ]
    obstacles = project_obstacles(
        obstacle_surfaces, (floor.height + PRECISION_M, floor.height + robot.height_m)
    )
    return RouteGeometry(floor, robot, obstacles, rigid, cloth)


def work_surfaces(task):
    """Read registered bearing surfaces and joint stand zones from the room package."""
    return tuple(
        WorkSurface(
            row["surface"]["source"],
            row["surface"]["world_z_m"],
            region_geometry(row["surface"]["polygons"]),
            shp.union_all([region_geometry(zone["polygons"]) for zone in row["stand_zones"]]),
            row.get("joint"),
        )
        for row in _work_surface_rows(task, "surfaces", "joints")
    )


def matching_surfaces(edge, regions, scene_prim):
    """Find registered work surfaces for the edge's parent and site."""
    source = furniture_prim_path(scene_prim, edge["parent"])
    if source is None or not edge["site"]:
        return ()
    if edge["site"] != ".":
        source += "/" + edge["site"]
    return tuple(region for region in regions if region.joint is None and region.source == source)


def base_is_supported(edge):
    """Read base support from the measured robot edge, including fixed attachment."""
    return edge["kind"] == "on" or (edge["kind"] == "attached" and edge["fixed"])


def parent_support(env, graph, edges, node, measured, regions):
    """Resolve bearing collision shapes and the working plane from the measured ancestry."""
    floor = measured.floor.height
    chain = tuple(
        edges[child] for child in (node, *relation_ancestors(graph, node)) if child not in ("room", "world")
    )
    colliders = {}
    candidates = []
    for edge in chain:
        if edge["kind"] not in ("on", "in"):
            continue
        parent = edge["parent"]
        prims = tuple(edge.get("contact_prims", ())) or bearing_site_prims(env.task, parent, edge["site"])
        parts = measured.node_surfaces(env, parent)
        bearing = tuple(
            part
            for part in parts
            if any(
                "/" + part.name.lstrip("/") == prim
                or ("/" + part.name.lstrip("/")).startswith(prim + "_convex_")
                for prim in prims
            )
        )
        colliders.update(((part.shape_index, part.name), part) for part in bearing)
        candidates.append((edge, prims, bearing))

    for edge, prims, _ in candidates:
        matches = matching_surfaces(edge, regions, env.task.scene_prim)
        if matches:
            return ParentSupport(
                edge["parent"],
                edge["site"],
                prims,
                tuple(colliders.values()),
                matches[0].height,
                shp.union_all([region.footprint for region in matches]),
            )
    gap = RelationThresholds().site_contact_m[0]
    for edge, prims, bearing in reversed(candidates):
        if bearing:
            top = max(part.bounds[1, 2] for part in bearing)
            if top > floor + gap:
                return ParentSupport(
                    edge["parent"],
                    edge["site"],
                    prims,
                    tuple(colliders.values()),
                    top,
                    projected_outline(bearing, top - gap, top + gap),
                )
    edge = chain[0]
    return ParentSupport(edge["parent"], edge["site"], (), tuple(colliders.values()), floor, shp.Polygon())


def parent_stand(graph, edges, node, regions, scene_prim):
    """Find a registered stand zone along load-bearing edges or a furniture link."""
    chain = (node, *relation_ancestors(graph, node)[:-1])
    for child in chain:
        edge = edges[child]
        matches = matching_surfaces(edge, regions, scene_prim) if edge["kind"] in ("on", "in") else ()
        if edge["kind"] == "attached" and "joints" in edge:
            owner = furniture_prim_path(scene_prim, "/".join(child.split("/")[:2]))
            joints = {joint["name"] for joint in edge["joints"]}
            matches = tuple(
                region
                for region in regions
                if owner and region.joint in joints and _under_prim(region.source, owner)
            )
        if matches:
            return shp.union_all([region.stand for region in matches])
    for child in chain:
        source = furniture_prim_path(scene_prim, child)
        matches = tuple(region for region in regions if source and _under_prim(region.source, source))
        if matches:
            return shp.union_all([region.stand for region in matches])
    return None


def approach_pose(pose, target, zone):
    """Face the target from the nearest point in the stand zone."""
    stand, goal = shp.shortest_line(zone, target).coords
    delta = np.subtract(goal, stand)
    yaw = np.arctan2(delta[1], delta[0])
    return np.r_[stand, pose[2], Rotation.from_euler("z", yaw).as_quat()]


def inside_path(component, source, target):
    """Join the source and target inside their connected free-space polygon."""
    direct = shp.shortest_line(source, target)
    if component.covers(direct):
        return direct
    start, end = direct.coords
    triangles = shp.get_parts(shp.constrained_delaunay_triangles(component))
    tree = shp.STRtree(triangles)
    (origin, *_) = tree.query(shp.Point(start), predicate="covered_by")
    (goal, *_) = tree.query(shp.Point(end), predicate="covered_by")
    adjacency = [[] for _ in triangles]
    edges = {}
    for index, triangle in enumerate(triangles):
        corners = list(triangle.exterior.coords)
        for a, b in zip(corners[:-1], corners[1:], strict=True):
            key = tuple(sorted((a, b)))
            if key in edges:
                other = edges[key]
                midpoint = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
                adjacency[index].append((other, midpoint))
                adjacency[other].append((index, midpoint))
            else:
                edges[key] = index

    pending = deque([origin])
    parents = {origin: (None, start)}
    while goal not in parents:
        index = pending.popleft()
        for neighbor, midpoint in adjacency[index]:
            if neighbor not in parents:
                parents[neighbor] = index, midpoint
                pending.append(neighbor)
    path = [end]
    while goal is not None:
        goal, point = parents[goal]
        path.append(point)
    return shp.LineString(path[::-1])


def relation_sites(params) -> tuple[Relation, ...]:
    """Read the authored hang and insert fixtures from immutable Task or Scoring params."""
    geometries = {"hang": Hang, "insert": Insert}
    sites = []
    keys = set()
    for fields in get(params, "relation_sites", ()):
        entry = dict(fields)
        geometry_type = geometries[entry["kind"]]
        geometry = geometry_type(**dict(entry.pop("geometry")))
        site = Relation(**entry, geometry=geometry)
        key = relation_site_key(site)
        if key in keys:
            raise ValueError(f"Duplicate relation_sites entry for {key}.")
        keys.add(key)
        sites.append(site)
    return tuple(sites)


def relation_site_key(site):
    """Identify an authored fixture by its relation endpoints and frames."""
    return site.child, site.kind, site.parent, site.site, site.child_site


def bearing_site_prims(task, parent, site):
    """Return the registered bearing collision prims for a furniture work surface."""
    prefix = furniture_prim_path(task.scene_prim, parent)
    if site is None or prefix is None:
        return ()
    path = f"{prefix}/{site}" if site != "." else prefix
    return tuple(
        prim
        for row in _work_surface_rows(task)
        if row["surface"]["source"] == path
        for prim in row["surface"]["collision_sources"]
    )


def work_surface_sites(env, tree):
    """Label an existing furniture edge with the room's work-surface metadata."""
    surfaces = tuple(row["surface"] for row in _work_surface_rows(env.task))
    if not surfaces:
        return tree
    gap = RelationThresholds().site_contact_m[0]
    measured = None
    edges = []
    for edge in tree.edges:
        owner = furniture_prim_path(env.task.scene_prim, edge.parent)
        if owner and edge.kind in ("on", "in") and edge.contact_prims:
            candidates = tuple(
                row
                for row in surfaces
                if _under_prim(row["source"], owner)
                and all(
                    any(
                        prim == part or prim.startswith(part + "_convex_")
                        for part in row["collision_sources"]
                    )
                    for prim in edge.contact_prims
                )
            )
            site = None
            if candidates:
                if measured is None:
                    measured = collision_surfaces(env)
                if edge.child == "robot":
                    child = collision_surfaces(env, robot_bodies=env.physics.robot_bodies)
                else:
                    indices = set(node_collision_shapes(env, edge.child))
                    child = tuple(shape for shape in measured if shape.shape_index in indices)
                matches = {
                    row["source"].removeprefix(owner).lstrip("/") or "."
                    for row in candidates
                    if _overlaps_surface_height(child, row, gap)
                }
                if len(matches) == 1:
                    site = matches.pop()
            edge = replace(edge, site=site)
        edges.append(edge)
    return replace(tree, edges=tuple(edges))


def _navigation_plan(floor, robot, obstacles, navigation, stand, start, goal, half_width):
    (connection,) = navigation.connections
    path = shp.LineString()
    if connection.connected and goal is not None:
        component = navigation.components[connection.component]
        path = _base_path(component, shp.Point(start[:2]), shp.Point(goal[:2]))
    return NavigationPlan(
        floor,
        robot,
        obstacles,
        navigation,
        stand,
        path,
        start,
        goal if connection.connected else None,
        half_width,
    )


def _base_path(component, source, target):
    return shp.LineString(_navigation_waypoints(inside_path(component, source, target), component))


def _station_poses(base, target, zone):
    candidates = []
    for part in geometry_parts(zone, "Polygon"):
        near = shp.shortest_line(part, target).coords[0]
        center = shp.maximum_inscribed_circle(part).coords[0]
        lower, upper = np.asarray(part.bounds).reshape(2, 2)
        x, y = (np.arange(lo, hi, STATION_STEP_M) for lo, hi in zip(lower, upper, strict=True))
        grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        inside = shp.covers(part, shp.points(grid))
        candidates.extend(dict.fromkeys((near, center, *map(tuple, grid[inside]))))
    candidates.sort(key=lambda point: target.distance(shp.Point(point)))
    for point in candidates:
        facing = _yaw(approach_pose(base, target, shp.Point(point)))
        offsets = (
            0,
            *(sign * i for i in range(STATION_YAW_STEP_DEG, 180, STATION_YAW_STEP_DEG) for sign in (1, -1)),
            180,
        )
        for angle in offsets:
            yaw = facing + np.deg2rad(angle)
            yield np.r_[point, base[2], Rotation.from_euler("z", yaw).as_quat()]


def _node_target(env, tree, graph, edges, measured, node):
    regions = work_surfaces(env.task)
    scene_prim = env.task.scene_prim
    stand = parent_stand(graph, edges, node, regions, scene_prim)
    floor, robot = measured.floor, measured.robot
    record = next(record for record in tree.nodes if record.id == node)
    if record.type == "link" and not measured.node_surfaces(env, node):
        pose = dict(world_poses(tree))[node]
        footprint, height = shp.Point(pose[:2]), pose[2]
    else:
        footprint, _, height = measured.outline(env, node)
    reach = float(robot.reach_at(height - floor.height))
    return RouteTarget(node, footprint, reach, shp.Polygon() if stand is None else stand)


def _navigation_waypoints(path, component):
    points = list(path.coords)
    start = 0
    yield points[start]
    while start < len(points) - 1:
        start = next(
            end
            for end in range(len(points) - 1, start, -1)
            if component.covers(shp.LineString([points[start], points[end]]))
        )
        yield points[start]


def _yaw(pose):
    x, y, z, w = pose[3:]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _angle_error(goal, current):
    return (goal - current + np.pi) % (2 * np.pi) - np.pi


def _base_settled(velocity):
    return np.linalg.norm(velocity[:2]) <= SETTLED_LINEAR_MPS and abs(velocity[2]) <= SETTLED_YAW_RADPS


def _base_ramp(command, desired, change):
    delta = desired - command
    xy_norm = np.linalg.norm(delta[:2])
    if xy_norm > change:
        desired[:2] = command[:2] + delta[:2] * (change / xy_norm)
    if abs(delta[2]) > change:
        desired[2] = command[2] + np.copysign(change, delta[2])
    return desired


def _scene_floor(env, surfaces):
    task = env.task
    if task.scene_usd is not None:
        stage = Usd.Stage.CreateInMemory()
        compose_room(stage, task.scene_usd, task.scene_prim, task.scene_shared, task.room_variants)
        visual, _ = stage_surfaces(stage)
        floors = room_floors(stage, visual)
        if floors:
            nominal = Robot.load(task.robot.id, package=task.robot.package).base[2]
            ground_z = env.robot_base_pose()[2] - nominal
            return min(floors, key=lambda floor: abs(floor.height - ground_z))

    # A ground-only layout declares its walkable polygon through the ground collider.
    (ground,) = (surface for surface in surfaces if surface.name == "ground")
    height = float(ground.bounds[1, 2])
    (projection,) = project_obstacles((ground,), (height, height))
    return Floor(height, projection.geometry)


def _work_surface_rows(task, *kinds):
    if task.scene_usd is None:
        return ()
    scene_usd = task.scene_usd
    room = next((path for path in scene_usd.parents if (path / "room.yaml").is_file()), scene_usd.parent)
    regions = room / "regions.yaml"
    if not regions.is_file():
        return ()
    data = yaml.safe_load(regions.read_bytes())
    return tuple(
        row
        for level in (data, *data.get("other_levels", ()))
        for kind in kinds or ("surfaces",)
        for row in level["manipulable"][kind]
    )


def _under_prim(path, root):
    return path == root or path.startswith(root + "/")


def _overlaps_surface_height(colliders, surface, gap):
    """Match the child underside against the polygon and height of a registered surface."""
    patch = region_geometry(surface["polygons"])
    height = surface["world_z_m"]
    for collider in colliders:
        tri = collider.triangles
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        underside = replace(collider, faces=collider.faces[normals[:, 2] < 0.0])
        for points in slab_projections(underside, height - gap, height + gap):
            if points.shape[1] >= 3:
                polygons = shp.polygons(points)
                if np.any(shp.area(shp.intersection(polygons[shp.area(polygons) > 0], patch)) > 0):
                    return True
    return False


def _scene(env):
    physics = env.physics
    if not hasattr(physics, "_relation_scene"):
        physics._relation_scene = _Scene(physics)
    return physics._relation_scene


def _usd_pose(matrix):
    rotation = matrix.RemoveScaleShear().ExtractRotationQuat()
    return (*matrix.ExtractTranslation(), *rotation.GetImaginary(), rotation.GetReal())


def _compose(parent: Pose, local: Pose) -> Pose:
    rotation = Rotation.from_quat(parent[3:])
    xyz = np.asarray(parent[:3]) + rotation.apply(local[:3])
    quat = (rotation * Rotation.from_quat(local[3:])).as_quat()
    return tuple(map(float, (*xyz, *quat)))


def _relative(first, second):
    xyz = inverse_transform_points(first, second[:3])
    quat = (Rotation.from_quat(first[3:]).inv() * Rotation.from_quat(second[3:])).as_quat()
    return tuple(map(float, (*xyz, *quat)))


def _endpoint_pose(env, scene, endpoint):
    name = endpoint.parent
    if name in ("world", "room"):
        return IDENTITY
    if name == "robot":
        return env.robot_base_pose()
    source = scene.topology.sources[name]
    if source.owner != name:
        return env.rigid_pose(source.frame)
    if name in scene.furniture:
        frame, pose = scene.site(name, ".")
        return env.attached_body_pose(frame, pose) if frame >= 0 else pose
    return env.root_pose(name)


def _relation_frame(env, scene, endpoint, site):
    name = scene.topology.sources[endpoint.parent].owner
    if site is None or (site == "." and name in ("world", "room", "robot")):
        return _endpoint_pose(env, scene, endpoint), endpoint
    frame, local = scene.site(name, site)
    if frame < 0:
        return local, endpoint
    if name != endpoint.parent and endpoint.frame != frame:
        raise ValueError(f"{name}/{site} is not on {endpoint.parent}")
    shapes = tuple(i for i in endpoint.shapes if scene.physics.shape_frames[i] == frame)
    return env.attached_body_pose(frame, local), replace(endpoint, frame=frame, shapes=shapes)


def _child_point(env, scene, relation):
    if relation.child_site is None:
        if relation.child in scene.owned_components:
            samples = _child_samples(env, scene, relation.child, True, 0.5)
            return (samples.min(axis=0) + samples.max(axis=0)) / 2
        if relation.child in scene.objects:
            return bounds_centre_world(env, relation.child)
        return _entity_samples(env, scene, relation.child, 0.5)[0]
    pose, _ = _relation_frame(env, scene, scene.endpoint(relation.child), relation.child_site)
    return pose[:3]


def _bounds(bounds, margin, was_true):
    if not was_true:
        margin = -margin
    return np.asarray(bounds.lower) - margin, np.asarray(bounds.upper) + margin


def _rigid(scene, name, endpoint):
    return name in scene.rigid_names and bool(endpoint.shapes)


def _upward(contacts, child, parent):
    return float(contacts.oriented(child.shapes, parent.shapes) @ contacts.vertical)


def _relation_on(env, scene, edge, was_true):
    child = scene.endpoint(edge.child)
    if (members := scene.groups.get(edge.child)) is not None:
        return bool(members) and (
            sum(holds(env, replace(edge, child=name), was_true=was_true) for name in members) / len(members)
            >= edge.thresholds.sample_fraction[was_true]
        )
    if edge.parent == "@surface":
        target = edge.parent
    else:
        target = scene.endpoint(edge.parent)
        if edge.parent in scene.cloths and edge.site not in (None, "."):
            return False
        if edge.site is not None or edge.geometry is not None:
            pose, target = _relation_frame(env, scene, target, edge.site)
            if edge.site not in (None, "."):
                target = replace(target, shapes=scene.bearing_shapes(target, edge.site))
            if edge.geometry is not None:
                point = _child_point(env, scene, edge)
                lo, hi = _bounds(edge.geometry, edge.thresholds.boundary_m[was_true], was_true)
                if not inside_bounds(inverse_transform_points(pose, point)[:2], lo[:2], hi[:2]):
                    return False
    return _on(scene, env, child, target, edge.through, edge.thresholds, was_true)


def _on(scene, env, child, target, through, thresholds, was_true):
    def supported(item, parent):
        if isinstance(parent, _Endpoint) and parent.parent in scene.cloths:
            return (
                item.parent in scene.cloths
                and item.parent != parent.parent
                and thresholds.support_n is None
                and scene.geometry(env).cloth_bearing(
                    env, item.parent, parent.parent, thresholds.support_gap_m[was_true]
                )
                > 0
            )
        if (
            item.parent == "robot"
            and (parent == "@surface" or parent.parent == "room")
            and _planar_support(env, scene, thresholds.support_gap_m[was_true])
        ):
            return True
        minimum = (thresholds.support_n or scene.support_loads(item.parent))[was_true]
        contacts = scene.contacts(env)
        if item.parent in scene.fixed or (
            item.parent in scene.unloaded_samples
            and not any(load.upward > minimum for load in _node_loads(scene, contacts)[item.parent])
        ):
            shapes = parent.shapes if isinstance(parent, _Endpoint) else scene.surface_shapes
            prior = frozenset(scene.direct[i] for i in shapes) if was_true else frozenset()
            return bool(
                _bearing_candidates(
                    env,
                    scene,
                    item.parent,
                    prior,
                    shapes,
                    thresholds.support_gap_m,
                    thresholds.support_n or SUPPORT_N,
                )
            )
        targets = (parent,) if isinstance(parent, _Endpoint) else scene.environment_parents(contacts, item)
        return any(_upward(contacts, item, parent) > minimum for parent in targets)

    if not through:
        return supported(child, target)
    pending = [child]
    intermediates = tuple(scene.endpoint(name) for name in through if name != child.parent)
    visited = {child.parent}
    for item in pending:
        if supported(item, target):
            return True
        for candidate in intermediates:
            if candidate.parent not in visited and supported(item, candidate):
                visited.add(candidate.parent)
                pending.append(candidate)
    return False


def _planar_support(env, scene, height_tolerance):
    """Check the enabled planar joints and the base pose relative to their mounting plane."""
    joints = scene.planar_base_joints
    if not joints or not scene.model.joint_enabled.numpy()[list(joints)].all():
        return False
    pose, reference = env.robot_base_pose(), scene.task.robot.base
    # World yaw leaves the vertical direction expressed in the base frame unchanged.
    vertical = quat_matrix(pose[3:])[2]
    nominal_vertical = quat_matrix(reference[3:])[2]
    return bool(
        abs(pose[2] - reference[2]) <= height_tolerance
        and np.linalg.norm(vertical - nominal_vertical) <= 2 * np.sin(PLANAR_TILT_TOLERANCE_RAD / 2)
    )


def _relation_at_site(env, scene, edge, was_true):
    child = scene.endpoint(edge.child)
    if not _rigid(scene, edge.child, child):
        return False
    parent_pose, parent = _relation_frame(env, scene, scene.endpoint(edge.parent), edge.site)
    child_pose, child = _relation_frame(env, scene, child, edge.child_site)
    geometry = edge.geometry
    thresholds = edge.thresholds
    test = _threaded if edge.kind == "hang" else _inserted
    return test(parent_pose, child_pose, geometry, thresholds, was_true) and _site_load(
        env,
        scene.contacts(env),
        child,
        parent,
        parent_pose,
        child_pose,
        geometry,
        thresholds.site_contact_m[was_true],
        (thresholds.support_n or SUPPORT_N)[was_true],
    )


def _conditions_hold(env, scene, edge, was_true):
    # Support for a rigid group evaluates the entire edge on each member.
    if edge.kind == "on" and edge.child in scene.groups:
        return True
    released = edge.released if edge.released is not None else edge.kind in ("hang", "insert")
    if released and not _released(env, scene, edge.child, edge.thresholds.release_n[was_true]):
        return False
    if edge.stationary is not None and not _stationary(env, scene, edge.child, edge.stationary):
        return False
    if edge.pose_tolerance is None:
        return True
    parent_pose, _ = _relation_frame(env, scene, scene.endpoint(edge.parent), edge.site)
    child_pose, _ = _relation_frame(env, scene, scene.endpoint(edge.child), edge.child_site)
    pose = _relative(parent_pose, child_pose)
    tolerance = edge.pose_tolerance
    delta = np.asarray(pose[:3]) - tolerance.pose[:3]
    angle = (Rotation.from_quat(tolerance.pose[3:]).inv() * Rotation.from_quat(pose[3:])).magnitude()
    return bool(np.linalg.norm(delta) <= tolerance.position_m and angle <= tolerance.angle_rad)


def _released(env, scene, name, threshold):
    if name in scene.groups:
        return all(_released(env, scene, member, threshold) for member in scene.groups[name])
    return is_released(env, name, threshold)


def _stationary(env, scene, name, limits):
    if members := scene.groups.get(name):
        return all(_stationary(env, scene, member, limits) for member in members)
    if name in ("world", "room"):
        return True
    if name == "robot" and env.physics.chassis_body is None:
        velocity = env.physics.base_velocity()
        return bool(
            np.linalg.norm(velocity[:2]) <= limits.linear_mps and abs(velocity[2]) <= limits.angular_radps
        )
    if name in scene.particles:
        linear = env.particle_velocities(name)
        if any(group.name == name for group in env.task.liquids):
            linear = linear[env.physics.liquid_activity(name)]
    elif name in scene.objects and scene.objects[name].kind == "deformable":
        linear = env.physics.cloth(name)[1].numpy()
    else:
        source = scene.topology.sources[name]
        if name == "robot":
            frames = (env.physics.chassis_body,)
        elif source.owner != name or name in scene.furniture:
            frames = (source.frame,) if source.frame >= 0 else ()
        else:
            frames = tuple(b for b in env.rigid_links(name) if b not in scene.inactive_bodies)
        velocities = np.asarray([env.rigid_velocity(frame) for frame in frames]).reshape(-1, 6)
        if np.any(np.linalg.norm(velocities[:, 3:], axis=1) > limits.angular_radps):
            return False
        linear = velocities[:, :3]
    return bool(np.all(np.linalg.norm(linear, axis=1) <= limits.linear_mps))


def _attached(env, scene, edge):
    if edge.child == "room":
        return edge.parent == "world"
    if edge.child in scene.topology.attachments:
        return scene.topology.attachments[edge.child].parent == edge.parent
    if edge.child in scene.active_components:
        attachments, component_links = scene.component_attachments(_node_loads(scene, scene.contacts(env)))
        attachment = attachments.get(edge.child)
        if attachment is not None and attachment.parent == edge.parent:
            return True
        return any(link.parent == edge.parent for link in component_links.get(edge.child, ()))
    return edge.parent == "room" and edge.child in scene.fixed


def _threaded(parent_pose, child_pose, geometry, thresholds, was_true):
    segment = inverse_transform_points(child_pose, transform_points(parent_pose, geometry.segment))
    start, end = segment - np.asarray(geometry.hole_center)
    axis = unit(geometry.hole_axis)
    direction = end - start
    length = np.linalg.norm(direction)
    denominator = direction @ axis
    if abs(denominator) <= 1e-8:
        return False
    faces = np.asarray((-0.5, 0.5)) * geometry.hole_thickness_m
    fractions = (faces - start @ axis) / denominator
    crossings = start + fractions[:, None] * direction - faces[:, None] * axis
    radius = geometry.radius_m * length / abs(denominator)
    ends = np.maximum(-fractions, fractions - 1) * length
    return bool(
        (
            np.linalg.norm(crossings, axis=1) + radius
            <= geometry.hole_radius_m + thresholds.hook_fit_m[was_true]
        ).all()
        and (ends <= thresholds.hook_end_m[was_true]).all()
    )


def _inserted(parent_pose, child_pose, geometry, thresholds, was_true):
    axis = unit(geometry.axis)
    tip = (
        inverse_transform_points(parent_pose, transform_points(child_pose, geometry.tip_m)) - geometry.mouth_m
    )
    direction = quat_matrix(parent_pose[3:]).T @ quat_matrix(child_pose[3:]) @ unit(geometry.tip_axis)
    cosine = direction @ axis
    tilt = geometry.tilt_deg + thresholds.insert_margin_deg[was_true]
    depth = tip @ axis
    lo, hi = geometry.depth_m
    tolerance = thresholds.insert_margin_m[was_true]
    if cosine <= 0 or cosine < np.cos(np.deg2rad(tilt)) or not lo - tolerance <= depth <= hi + tolerance:
        return False
    # Check both the tip and the part of the finite shaft at the slot mouth.
    entrance = tip - min(depth / cosine, geometry.shaft_length_m) * direction
    points = np.stack((tip, entrance))
    radial = points - (points @ axis)[:, None] * axis
    return bool((np.linalg.norm(radial, axis=1) <= geometry.radius_m + tolerance).all())


def _near_segment(points, segment, radius, tolerance):
    a, b = np.asarray(segment)
    direction = unit(b - a)
    offset = points - a
    projection = offset @ direction
    radial = offset - projection[:, None] * direction
    return (
        (-tolerance <= projection)
        & (projection <= np.linalg.norm(b - a) + tolerance)
        & (np.linalg.norm(radial, axis=1) <= radius + tolerance)
    )


def _site_load(env, contacts, child, target, parent_pose, child_pose, geometry, tolerance, minimum):
    orientation = contacts.oriented(child.shapes, target.shapes)
    selected = np.flatnonzero(orientation)
    if not len(selected):
        return False
    midpoints = rigid_contact_midpoints(env, selected)
    target_points = inverse_transform_points(parent_pose, midpoints)
    child_points = inverse_transform_points(child_pose, midpoints)
    if isinstance(geometry, Hang):
        center = np.asarray(geometry.hole_center)
        axis = unit(geometry.hole_axis)
        offsets = child_points - center
        depth = offsets @ axis
        radial = np.linalg.norm(offsets - depth[:, None] * axis, axis=1)
        near_child = (np.abs(depth) <= geometry.hole_thickness_m / 2 + tolerance) & (
            np.abs(radial - geometry.hole_radius_m) <= tolerance
        )
        near_parent = _near_segment(target_points, geometry.segment, geometry.radius_m, tolerance)
    else:
        mouth = np.asarray(geometry.mouth_m)
        segment = np.asarray((mouth, mouth + unit(geometry.axis) * geometry.depth_m[1]))
        near_parent = _near_segment(target_points, segment, geometry.radius_m, tolerance)
        tip = np.asarray(geometry.tip_m)
        shaft = np.asarray((tip, tip - unit(geometry.tip_axis) * geometry.shaft_length_m))
        near_child = _near_segment(child_points, shaft, geometry.radius_m, tolerance)
    # Include upward friction at the paired sites, e.g. a tapered press fit with loaded walls.
    return (
        float((orientation[selected] * contacts.force[selected, 2])[near_child & near_parent].sum()) > minimum
    )


def _child_samples(env, scene, name, rigid, immersion):
    if rigid:
        if components := scene.owned_components.get(name):
            samples = tuple(_frame_samples(env, scene, part, immersion) for part in components)
            return np.concatenate(samples) if any(len(s) for s in samples) else np.empty((0, 3))
        bounds = scene.geometry(env).collision_bounds(scene.endpoint(name).shapes)
        if bounds is None:
            # An authored render-only body has no collision geometry to sample.
            corners = env.bounds_corners_world(name)
            bounds = corners.min(axis=0), corners.max(axis=0)
        return _bounds_sample(bounds, immersion)
    if scene.groups.get(name) is not None:
        return env.particle_positions(name)
    if any(group.name == name for group in env.task.liquids):
        return env.particle_positions(name)[env.physics.liquid_activity(name)]
    if any(group.name == name for group in env.task.groups):
        return env.particle_positions(name)
    obj = scene.objects[name]
    if obj.kind == "deformable":
        return env.cloth_positions(name)
    if obj.kind == "rod":
        return body_positions(env, object_body_ids(env, name))
    return np.empty((0, 3))


def _relation_in(env, scene, edge, was_true, *, direct=False):
    thresholds = edge.thresholds
    child = scene.endpoint(edge.child)
    if edge.geometry is not None:
        multi_root = edge.child in scene.owned_components and edge.child_site is None
        rigid = (
            (_rigid(scene, edge.child, child) and not multi_root)
            or edge.child in scene.furniture
            or (scene.topology.sources[edge.child].owner != edge.child)
        )
        points = (
            np.atleast_2d(_child_point(env, scene, edge))
            if rigid
            else _child_samples(env, scene, edge.child, True, 0.5)
            if multi_root
            else _entity_samples(env, scene, edge.child, thresholds.cavity_immersion[was_true])
        )
        return bool(
            len(points)
            and _bounds_mask(env, scene, edge, points, was_true)[0].mean()
            >= thresholds.sample_fraction[was_true]
        )
    rigid_child = edge.child_site is None and _rigid(scene, edge.child, child)
    retention_band = was_true and rigid_child
    if edge.child_site is not None:
        samples = np.atleast_2d(_child_point(env, scene, edge))
    elif retention_band:
        # A lower sample can lie inside the supporting floor. Retain containment
        # when either height in the hysteresis band still sees the cavity.
        bands = tuple(
            _child_samples(env, scene, edge.child, True, height) for height in thresholds.cavity_immersion
        )
        samples = np.concatenate(bands)
    else:
        samples = _entity_samples(env, scene, edge.child, thresholds.cavity_immersion[was_true])
    if not len(samples):
        return False
    material = edge.child in scene.particles
    pieces = _cavity_parts(env, scene, edge, direct=direct, mpm=material)
    bottoms = None
    if rigid_child:
        lower = _child_samples(env, scene, edge.child, True, 0.0)
        bottoms = np.tile(lower[:, 2], len(bands)) if retention_band else lower[:, 2]
    masks = (
        _cavity_mask(
            env,
            scene,
            scene.cavity(piece),
            samples,
            thresholds,
            was_true,
            bottoms=bottoms,
            material=material,
        )
        for piece in pieces
    )
    if retention_band:
        count = len(bands[0])
        return any(
            mask.reshape(len(bands), count).any(axis=0).mean() >= thresholds.sample_fraction[was_true]
            for mask in masks
        )
    return any(mask.mean() >= thresholds.sample_fraction[was_true] for mask in masks)


def _cavity_parts(env, scene, edge, *, direct=False, mpm=False):
    if edge.site is not None:
        parent = scene.endpoint(edge.parent, mpm=mpm)
        _, target = _relation_frame(env, scene, parent, edge.site)
        return (target,)
    return _direct_parts(scene, edge.parent, mpm=mpm) if direct else scene.parts(edge.parent, mpm=mpm)


def _bounds_mask(env, scene, edge, samples, was_true):
    pose, _ = _relation_frame(env, scene, scene.endpoint(edge.parent), edge.site)
    lo, hi = _bounds(edge.geometry, edge.thresholds.boundary_m[was_true], was_true)
    return inside_bounds(inverse_transform_points(pose, samples), lo, hi), float(np.prod(hi - lo))


def _placement_volume(env, edge, was_true):
    geometry = edge.geometry
    if isinstance(geometry, ProjectedBox):
        return _projected_box_contains(env, edge)
    margin = edge.thresholds.boundary_m[was_true] * (-1 if was_true else 1)
    if isinstance(geometry, PlacementCylinder):
        pose = (
            env.link_pose(edge.parent, geometry.parent_link)
            if geometry.parent_link is not None
            else IDENTITY
            if edge.parent == "world"
            else env.root_pose(edge.parent)
        )
        world = (
            bounds_centre_world(env, edge.child) if geometry.bounds_centre else env.root_pose(edge.child)[:3]
        )
        local = inverse_transform_points(pose, np.atleast_2d(world))[0]
        lo, hi = geometry.height_m
        return bool(
            xy_distance(local, geometry.center_xy_m) <= geometry.radius_m - margin
            and lo + margin <= local[2] <= hi - margin
        )
    pose = env.root_pose(edge.parent)
    lo, hi = _bounds(geometry.bounds, edge.thresholds.boundary_m[was_true], was_true)
    if geometry.bottom_m is None:
        point = inverse_transform_points(pose, np.atleast_2d(bounds_centre_world(env, edge.child)))[0]
        return bool(inside_bounds(point, lo, hi))
    local = inverse_transform_points(pose, env.bounds_corners_world(edge.child))
    bottom_lo, bottom_hi = geometry.bottom_m
    return bool(
        inside_bounds(local.mean(0)[:2], lo[:2], hi[:2])
        and bottom_lo + margin <= local[:, 2].min() <= bottom_hi - margin
    )


def _projected_box_contains(env, edge):
    geometry = edge.geometry
    parent_pose = np.asarray(env.root_pose(edge.parent), float)
    outer, floor, rim = box_footprint(transform_points(parent_pose, geometry.parent_corners))
    child_pose = np.asarray(env.root_pose(edge.child), float)
    if geometry.child_corners is None:
        return bool(child_pose[2] > floor and outer.contains(Point(child_pose[:2])))
    inner, bottom, top = box_footprint(transform_points(child_pose, geometry.child_corners))
    low, high = geometry.bottom_above_floor_m
    return bool(
        low <= bottom - floor <= high
        and outer.contains(inner)
        and max(floor, geometry.floor_z_m) - geometry.height_tolerance_m
        <= bottom
        <= top
        <= min(rim, geometry.rim_z_m) + geometry.height_tolerance_m
    )


def _cavity_mask(env, scene, cavity, samples, thresholds, was_true, *, bottoms=None, material=False):
    result = np.zeros(len(samples), dtype=bool)
    if cavity is None or not len(samples):
        return result
    frame = cavity.endpoint.frame
    # World-attached collider transforms are already in world coordinates, even when
    # their contacts have a synthetic frame ID.
    if 0 <= frame < scene.model.body_count:
        pose = env.rigid_pose(frame)
        points = inverse_transform_points(pose, samples)
        basis = quat_matrix(pose[3:]).T
    else:
        pose = None
        points = samples
        basis = np.eye(3)
    inside = ((points >= cavity.lower) & (points <= cavity.upper)).all(axis=1)
    if not inside.any():
        return result
    points = points[inside]
    angles = np.linspace(0, 2 * np.pi, CAVITY_RAYS, endpoint=False)
    sides = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    directions = np.vstack(((0, 0, -1), (0, 0, 1), sides)) @ basis.T
    distance = float(np.linalg.norm(cavity.upper - cavity.lower))
    device = scene.model.device
    distances = wp.empty((len(points), len(directions)), dtype=float, device=device)
    wp.launch(
        _cavity_rays,
        distances.shape,
        inputs=(
            cavity.mesh.id,
            wp.array(points, dtype=wp.vec3, device=device),
            wp.array(directions, dtype=wp.vec3, device=device),
            distance,
        ),
        outputs=(distances,),
        device=device,
    )
    down, up, *lateral = distances.numpy().T
    cover = thresholds.cavity_cover[was_true]
    depth = thresholds.cavity_depth_m[was_true]
    open_above_floor = (down >= 0) & (up < 0)
    contained = open_above_floor & (np.count_nonzero(np.asarray(lateral) >= 0, axis=0) >= cover)
    if bottoms is not None:
        # A rigid body can be enclosed by a perforated wall across its occupied height.
        # Check the actual wall geometry above the floor, even when one cross-section sees holes.
        world = samples[inside]
        lower = np.maximum(bottoms[inside], world[:, 2] - down + depth)
        check = np.flatnonzero(open_above_floor & ~contained & (lower < world[:, 2]))
        if len(check):
            vertices = cavity.mesh.points.numpy().astype(float)
            if pose is not None:
                vertices = transform_points(pose, vertices)
            surface = Surface("cavity", None, vertices, cavity.mesh.indices.numpy().reshape(-1, 3))
            for i in check:
                contained[i] = (
                    slab_ray_hits(surface, world[i], sides[:, :2], lower[i], distance).sum() >= cover
                )
    # Check for side walls a fixed height above the hit floor to distinguish a
    # receptacle from the microscopic bevel of a flat support.
    deep = contained & (down >= depth)
    shallow = contained & ~deep
    if shallow.any():
        raised = points[shallow] + (depth - down[shallow, None]) * directions[1]
        readings = wp.empty((len(raised), CAVITY_RAYS), dtype=float, device=device)
        wp.launch(
            _cavity_rays,
            readings.shape,
            inputs=(
                cavity.mesh.id,
                wp.array(raised, dtype=wp.vec3, device=device),
                wp.array(directions[2:], dtype=wp.vec3, device=device),
                distance,
            ),
            outputs=(readings,),
            device=device,
        )
        deep[shallow] = (readings.numpy() >= 0).sum(axis=1) >= cover
    if material:
        # An overhanging wall can cover free space in a vessel as well as solid material or a handle gap.
        covered = up >= 0
        if covered.any() and (reservoir := scene.reservoir(cavity.endpoint)) is not None:
            deep[covered] = reservoir.contains(points[covered])
    result[inside] = deep
    return result


def _retention_neighbors(env, scene):
    """Read bodies coupled by active frame drives without claiming collision support."""
    neighbors = {}
    for a, b in _body_relation_pairs(scene, env.physics.retained_body_pairs()):
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    return neighbors


def _body_relation_pairs(scene, pairs):
    if not pairs:
        return ()
    frames = scene.body_nodes
    return tuple(
        (frames[first], frames[second])
        for first, second in pairs
        if first in frames and second in frames and frames[first] != frames[second]
    )


def _liquid_reactions(env, names):
    """Associate measured MPM reactions with uniquely liquid support neighborhoods."""
    physics = env.physics
    empty = (np.empty(0, dtype=object), np.empty((0, 3)), np.empty(0))
    reactions = physics.fluid_collider_reactions()
    if reactions is None:
        return empty
    labels, points, upward, reach = reactions
    samples = np.concatenate([env.particle_positions(name)[physics.liquid_activity(name)] for name in names])
    if not len(samples):
        return empty
    # An MPM reaction belongs to a grid neighborhood, not to its nearest
    # collision object. Attribute it only where there are active liquid samples
    # and no granular material within one MPM voxel.
    distances, nearest = cKDTree(samples).query(points)
    local = distances <= reach
    if env.task.groups:
        granular = np.concatenate([env.particle_positions(group.name) for group in env.task.groups])
        if len(granular):
            local &= cKDTree(granular).query(points)[0] > reach
    return np.asarray(labels, dtype=object)[local], samples[nearest[local]], upward[local]


def _liquid_supported_edges(env, scene, name, matching, known, reactions):
    """Find a container that holds both the rigid body and its supporting liquid."""
    labels, points, upward = reactions
    body_labels = [
        scene.model.body_label[index]
        for index in scene.physics.bodies(name)
        if index not in scene.inactive_bodies
    ]
    subject = np.isin(labels, body_labels)
    points, upward = points[subject], upward[subject]
    if upward.sum() <= min(SUPPORT_N):
        return ()
    ranked = []
    for parent, source in scene.topology.sources.items():
        if parent in ("world", "room") or source.owner == scene.topology.sources[name].owner:
            continue
        within = Relation(name, "in", parent)
        was_true = _relation_key(within) in known
        if not _relation_in(env, scene, within, was_true, direct=True):
            continue
        # The supporting liquid must also occupy the receptacle, rather than
        # simply touching the solid from elsewhere in the scene.
        bearing = []
        for part in _direct_parts(scene, parent, mpm=True):
            cavity = scene.cavity(part)
            mask = _cavity_mask(env, scene, cavity, points, within.thresholds, was_true, material=True)
            force = float(upward[mask].sum())
            if force > _support_threshold(name, parent, known):
                bearing.append((force, cavity.volume))
        if bearing:
            force, volume = min(bearing, key=lambda entry: (-entry[0], entry[1]))
            relation = next(
                (site for site in matching if site.kind == "in" and site.parent == parent), within
            )
            ranked.append((-force, volume, parent, _edge(env, scene, relation, False)))
    return tuple(entry[-1] for entry in sorted(ranked, key=lambda entry: entry[:3]))


def _measure_tree(env, scene, sites, previous, include_retention, allow_unparented):
    sources, attachments = scene.topology.sources, scene.topology.attachments
    liquid_names = frozenset(group.name for group in env.task.liquids)
    # An emitter can reserve inactive particles before any liquid exists.
    empty_liquids = {name for name in liquid_names if not env.physics.liquid_activity(name).any()}
    active_liquids = tuple(sorted(liquid_names - empty_liquids))
    liquid_reactions = None
    contacts = scene.contacts(env)
    known = frozenset(
        (edge.child, edge.kind, edge.parent, edge.site, edge.child_site)
        for edge in (() if previous is None else previous.edges)
    )
    loads_by_node = _node_loads(scene, contacts)
    components = scene.active_components
    component_groups, component_links = scene.component_attachments(loads_by_node)
    attachments = attachments | component_groups
    options = {"room": (SceneEdge("room", "world", kind="attached", fixed=True, pose=IDENTITY),)}
    native_retention = {}
    for child, parent in _body_relation_pairs(scene, env.physics.active_attachment_pairs()):
        native_retention.setdefault(child, []).append(Relation(child, "retained", parent))
    retained = _retention_neighbors(env, scene) if include_retention else {}
    pending = {}
    remaining = []
    inactive_components = scene.inactive_components
    for name in sources:
        if name in ("world", "room") or name in empty_liquids or name in inactive_components:
            continue
        if name in attachments:
            attachment = attachments[name]
            options[name] = (
                _edge(
                    env,
                    scene,
                    Relation(name, "attached", attachment.parent),
                    attachment.fixed,
                    joints=_joint_readings(env, scene, attachment.joints),
                ),
            )
            continue
        loads = loads_by_node[name]
        total = _total_upward(loads)
        if name in scene.groups:
            remaining.append(name)
            continue
        if name in scene.fixed:
            prior = frozenset(
                parent for child, kind, parent, _, _ in known if child == name and kind in ("on", "in")
            )
            evidence = _bearing_candidates(env, scene, name, prior)
            candidates = []
            for parent, prims in evidence:
                relation = _support_relation(env, scene, name, parent, (), known)
                candidates.append(_edge(env, scene, relation, True, contact_prims=prims))
            # The world anchor remains available if bearing contacts form a cycle.
            candidates.append(_edge(env, scene, Relation(name, "attached", "room"), True))
        elif name == "robot":
            relation = Relation(name, "on", "room")
            candidates = (
                [_loaded_edge(env, scene, relation, loads, total)]
                if holds(env, relation, was_true=_relation_key(relation) in known)
                else []
            )
        else:
            held = (
                _held_relations(env, scene, name, known)
                if name in scene.rigid_names or name in components
                else ()
            )
            matching = tuple(
                bound
                for site in sites
                if site.child == name
                for bound in (_bind_parent(env, scene, site),)
                if holds(env, bound, was_true=_relation_key(bound) in known)
            )
            special = tuple(site for site in matching if site.kind in ("hang", "insert"))
            supported = tuple(
                _support_relation(env, scene, name, load.parent, matching, known)
                for load in sorted(loads, key=lambda load: -load.upward)
                if sources[load.parent].owner != name
                and load.upward > _support_threshold(name, load.parent, known, scene.support_loads(name))
            )
            candidates = [
                *(_loaded_edge(env, scene, relation, loads, total) for relation in held),
                *(_edge(env, scene, relation, False) for relation in native_retention.get(name, ())),
                *(_loaded_edge(env, scene, relation, loads, total) for relation in (*special, *supported)),
            ]
            if (
                not candidates
                and name not in retained
                and active_liquids
                and (name in scene.rigid_names or name in components)
            ):
                if liquid_reactions is None:
                    liquid_reactions = _liquid_reactions(env, active_liquids)
                candidates.extend(
                    _liquid_supported_edges(env, scene, name, matching, known, liquid_reactions)
                )
            # A component can have an independent measured support while its joint remains enabled.
            candidates.extend(
                _edge(
                    env,
                    scene,
                    Relation(name, "attached", attachment.parent),
                    attachment.fixed,
                    joints=_joint_readings(env, scene, attachment.joints),
                )
                for attachment in component_links.get(name, ())
            )
            if not candidates and name in scene.unloaded_samples:
                remaining.append(name)
                continue
        if candidates:
            options[name] = tuple(candidates)
        elif name in retained:
            pending[name] = retained[name]
        elif not allow_unparented:
            raise ValueError(f"No measured parent for relation node {name!r}")

    while pending:
        resolved = {
            child: parent
            for child, neighbors in pending.items()
            if (parent := next((peer for peer in neighbors if peer in options), None)) is not None
        }
        if not resolved:
            if allow_unparented:
                break
            raise ValueError(f"No measured parent for retained relation nodes {sorted(pending)}")
        for child, parent in resolved.items():
            options[child] = (_edge(env, scene, Relation(child, "attached", parent), False),)
            del pending[child]

    edges = _acyclic_edges(options, allow_unparented=allow_unparented)
    parents = {edge.child: edge.parent for edge in edges}
    edges, material_parents = _sampled_edges(
        env, scene, remaining, sites, known, edges, parents, liquid_names, allow_unparented
    )

    nodes = tuple(
        RelationNode(
            name,
            name
            if name in ("world", "room")
            else "link"
            if name in attachments or name in components
            else "entity",
            _node_state(env, name, material_parents.get(name, ()))
            if name in scene.objects or name in scene.particles or name in scene.groups
            else None,
        )
        for name in sources
        if name not in empty_liquids and name not in inactive_components
    )
    return SceneGraph(nodes, tuple(edges), _secondary_contacts(edges, loads_by_node))


def _sampled_edges(env, scene, remaining, sites, known, edges, parents, liquid_names, allow_unparented):
    """Resolve sampled nodes and rank direct deformable bearing above container fallbacks."""
    material_parents = {}
    choices = {}
    for name in remaining:
        if name in scene.groups:
            if allow_unparented and any(member not in parents for member in scene.groups[name]):
                continue
            edge = _group_edge(env, scene, name, edges, parents, allow_unparented=allow_unparented)
        else:
            prior = frozenset(parent for child, kind, parent, _, _ in known if child == name and kind == "on")
            if name in scene.cloths:
                geometry = scene.geometry(env)
                ranked = sorted(
                    (-count, parent)
                    for parent in scene.cloths
                    if parent != name
                    and (count := geometry.cloth_bearing(env, name, parent, BOUNDARY_M[parent in prior]))
                )
                if ranked:
                    choices[name] = tuple(
                        _edge(env, scene, Relation(name, "on", parent), False) for _, parent in ranked
                    )
            samples = _particle_parents(env, scene, name, sites, known, parents)
            if name in scene.particles:
                material_parents[name] = samples
            majority = _majority_parent(samples) if name in liquid_names else None
            if majority is not None:
                edge = _edge(env, scene, Relation(name, "in", majority), False)
            elif samples and sum(sample is not None for sample in samples) >= PARTICLE_FRACTION[0] * len(
                samples
            ):
                parent = _common_parent(name, samples, parents, allow_unparented=allow_unparented)
                edge = _edge(env, scene, Relation(name, "in", parent), False) if parent is not None else None
            else:
                targets = tuple(i for parent in parents for i in scene.colliders[parent])
                evidence = scene.geometry(env).supports(env, name, prior, targets)
                if not evidence:
                    if name in choices or allow_unparented:
                        continue
                    raise ValueError(f"No measured parent for relation node {name!r}")
                parent, prims = evidence[0]
                edge = _edge(env, scene, Relation(name, "on", parent), False, contact_prims=prims)
        if edge is not None:
            edges.append(edge)
            parents[name] = edge.parent
    if choices:
        candidates = {edge.child: (edge,) for edge in edges}
        for name, choices_for_name in choices.items():
            candidates[name] = choices_for_name + candidates.get(name, ())
        edges = _acyclic_edges(candidates, allow_unparented=allow_unparented)
    return edges, material_parents


def _node_state(env, subject, parents):
    if (
        get(env.physics.particle_groups, subject) is not None
        or get(env.task.rigid_groups, subject) is not None
    ):
        return NodeState(particles=particle_population(env, subject, parents))
    obj = next((item for item in env.task.all_objects if item.name == subject), None)
    if obj is None:
        _scene(env).endpoint(subject)
        return NodeState()
    behavior = None
    if obj.behavior_type is not None:
        source = env.behavior(subject)
        behavior = BehaviorReading(source.privileged_state(), source.named_states(env.physics))
    cloth = cloth_surface(env, subject) if get(env.physics.cloths, subject) is not None else None
    return NodeState(behavior=behavior, cloth=cloth)


def _majority_parent(samples):
    counts = Counter(parent for parent in samples if parent is not None)
    return next((parent for parent, count in counts.items() if 2 * count > len(samples)), None)


def _bearing_candidates(env, scene, child, previous, targets=None, gaps=BOUNDARY_M, forces=SUPPORT_N):
    """Require upward normal bearing from a movable candidate beneath a world-fixed child."""
    candidates = scene.geometry(env).supports(env, child, previous, targets, gaps)
    if child not in scene.fixed or not candidates:
        return candidates
    contacts = scene.contacts(env)
    item = scene.endpoint(child)
    bearing = []
    for parent, prims in candidates:
        endpoint = scene.endpoint(parent)
        threshold = forces[parent in previous]
        if _upward(contacts, item, endpoint) < -threshold:
            continue
        support_shapes = tuple(i for i in endpoint.shapes if scene.labels[i] in prims)
        if not any(scene.bodies[i] in scene.fixed_bodies for i in support_shapes):
            normal = contacts.oriented(item.shapes, support_shapes) @ contacts.normal[:, 2]
            if normal <= threshold:
                continue
        bearing.append((parent, prims))
    return tuple(bearing)


def _geometric_supports(env, scene, geometry, name, previous, targets, gaps):
    source = scene.topology.sources
    direct = scene.direct
    children = np.asarray(scene.colliders[name], dtype=int)
    if targets is None:
        targets = (i for shapes in scene.colliders.values() for i in shapes)
    targets = np.asarray([i for i in targets if source[direct[i]].owner != name], dtype=int)
    if not len(targets):
        return ()
    if not len(children):
        if name in scene.unloaded_samples:
            return _sample_supports(env, scene, geometry, name, previous, targets, gaps)
        return ()
    low, high = geometry.lower, geometry.upper
    lo = np.maximum(low[children, None, :2], low[targets, :2])
    hi = np.minimum(high[children, None, :2], high[targets, :2])
    near = (
        (hi > lo).all(axis=2)
        & (low[children, None, 2] <= high[targets, 2] + max(gaps))
        & (high[children, None, 2] >= low[targets, 2] - max(gaps))
    )
    a, b = np.nonzero(near)
    if not len(a):
        return ()
    child, target = children[a], targets[b]
    # Probe each overlapping footprint from both sides, so only the underside
    # of the child and the top of the parent can establish geometric support.
    fractions = np.asarray(tuple(np.ndindex(3, 3)), dtype=float) / 4 + 0.25
    start, end = lo[a, b], hi[a, b]
    spans = end - start
    xy = (start[:, None] + fractions * spans[:, None]).reshape(-1, 2)
    bottom = _vertical_hits(scene, geometry, np.repeat(child, len(fractions)), xy, 1)
    top = _vertical_hits(scene, geometry, np.repeat(target, len(fractions)), xy, -1)
    gap = (bottom - top).reshape(-1, len(fractions))
    parents = tuple(direct[i] for i in targets[b])
    tolerances = np.asarray([gaps[parent in previous] for parent in parents])
    hits = np.abs(gap) <= tolerances[:, None]
    areas = Counter()
    evidence = {}
    for index in np.flatnonzero(hits.any(axis=1)):
        parent = parents[index]
        areas[parent] += float(np.prod(spans[index]) * hits[index].mean())
        evidence.setdefault(parent, set()).add(scene.labels[target[index]])
    # Narrow feet and skids can miss every interior ray of the broad footprint.
    for index in np.flatnonzero(~hits.any(axis=1)):
        parent = parents[index]
        if _bearing_faces_touch(
            scene, geometry, child[index], target[index], start[index], end[index], tolerances[index]
        ):
            evidence.setdefault(parent, set()).add(scene.labels[target[index]])
    return tuple(
        (parent, tuple(sorted(evidence[parent])))
        for parent in sorted(evidence, key=lambda parent: (-areas[parent], parent))
    )


def _bearing_faces_touch(scene, geometry, child, target, low, high, tolerance):
    """Test near-contact face centers outside the regular footprint samples."""
    points = []
    for shape, other, sign in ((child, target, 1), (target, child, -1)):
        if scene.types[shape] == newton.GeoType.PLANE:
            continue
        vertices, triangles = scene.mesh(int(shape))
        if not len(triangles):
            continue
        centers = transform_points(geometry.poses[scene.bodies[shape]], vertices[triangles].mean(axis=1))
        other_z = geometry.upper[other, 2] if sign > 0 else geometry.lower[other, 2]
        eligible = ((centers[:, :2] > low) & (centers[:, :2] < high)).all(axis=1) & (
            sign * (centers[:, 2] - other_z) <= tolerance
        )
        centers = centers[eligible]
        # Sample the lower child faces and upper parent faces first.
        chosen = np.argsort(sign * centers[:, 2], kind="stable")[:16]
        points.extend(centers[chosen, :2])
    if not points:
        return False
    xy = np.asarray(points)
    bottom = _vertical_hits(scene, geometry, np.full(len(xy), child), xy, 1)
    top = _vertical_hits(scene, geometry, np.full(len(xy), target), xy, -1)
    return bool((np.abs(bottom - top) <= tolerance).any())


def _sample_supports(env, scene, geometry, name, previous, targets, gaps):
    points = _child_samples(env, scene, name, False, CAVITY_IMMERSION[0])
    if name in scene.particles:
        span, _ = get(scene.physics.particle_groups, name)
    else:
        span, _, _ = get(scene.physics.cloths, name)
    radii = scene.model.particle_radius[span].numpy()
    if any(group.name == name for group in env.task.liquids):
        radii = radii[scene.physics.liquid_activity(name)]
    bottom = points[:, 2] - radii
    counts = Counter()
    evidence = {}
    by_parent = {}
    for target in targets:
        collider = scene.particle_colliders[target]
        if collider >= 0:
            by_parent.setdefault(scene.direct[target], []).append(collider)
    for parent, indices in by_parent.items():
        tolerance = gaps[parent in previous]
        low, high = geometry.lower[indices], geometry.upper[indices]
        possible = (
            (points[:, None, :2] >= low[:, :2]).all(axis=2)
            & (points[:, None, :2] <= high[:, :2]).all(axis=2)
            & (bottom[:, None] <= high[:, 2] + tolerance)
            & (points[:, None, 2] >= low[:, 2] - tolerance)
        )
        sample, collider = np.nonzero(possible)
        if not len(sample):
            continue
        shapes = np.asarray(indices)[collider]
        top = _vertical_hits(scene, geometry, shapes, points[sample, :2], -1)
        touching = (top <= points[sample, 2] + tolerance) & (np.abs(top - bottom[sample]) <= tolerance)
        if touching.any():
            counts[parent] = len(np.unique(sample[touching]))
            evidence[parent] = tuple(
                sorted({scene.labels[i].removesuffix("/cloth_support") for i in shapes[touching]})
            )
    return tuple((parent, evidence[parent]) for parent in sorted(evidence, key=lambda p: (-counts[p], p)))


def _vertical_hits(scene, geometry, shapes, xy, sign):
    device = scene.model.device
    # Start outside the bound, including when two authored surfaces share a plane.
    z = (geometry.lower if sign > 0 else geometry.upper)[shapes, 2] - sign * BOUNDARY_M[0]
    extent = geometry.upper[shapes, 2] - geometry.lower[shapes, 2] + 2 * BOUNDARY_M[0]
    meshes, origins, directions, planes, transforms = geometry.mesh_inputs(
        shapes, np.column_stack((xy, z)), sign
    )
    distances = wp.empty(len(shapes), dtype=float, device=device)
    wp.launch(
        _vertical_rays,
        len(shapes),
        inputs=[
            wp.array(meshes, dtype=wp.uint64, device=device),
            wp.array(origins, dtype=wp.vec3, device=device),
            wp.array(directions, dtype=wp.vec3, device=device),
            wp.array(extent, dtype=float, device=device),
            wp.array(planes, dtype=bool, device=device),
            wp.array(transforms, dtype=wp.transform, device=device),
        ],
        outputs=[distances],
        device=device,
    )
    hits = distances.numpy()
    return np.where(hits >= 0, z + sign * hits, np.nan)


def _relation_key(relation):
    return relation.child, relation.kind, relation.parent, relation.site, relation.child_site


def _bind_parent(env, scene, relation):
    if relation.site and relation.parent != "@surface":
        _, bound = _relation_frame(env, scene, scene.endpoint(relation.parent), relation.site)
        owner = scene.topology.frames.get(bound.frame)
        if owner is not None and scene.topology.sources[owner].owner == relation.parent:
            return replace(relation, parent=owner)
    return relation


def _support_threshold(child, parent, known, minima=SUPPORT_N):
    return minima[
        any(
            source == child and target == parent and kind in ("on", "in")
            for source, kind, target, _, _ in known
        )
    ]


def _held_force(env, scene, edge, was_true):
    arm = edge.parent.removeprefix("robot/")
    if edge.parent == arm or arm not in robot_arms(env):
        return None
    if edge.child not in scene.rigid_names and edge.child not in scene.active_components:
        return None
    return grip_load(finger_contacts(env, arm, edge.child), edge.thresholds.grip_n[was_true])


def _held_relations(env, scene, name, known):
    held = []
    for arm in robot_arms(env):
        relation = Relation(name, "held", f"robot/{arm}")
        force = _held_force(env, scene, relation, _relation_key(relation) in known)
        if force is not None:
            held.append((force, relation))
    return tuple(relation for _, relation in sorted(held, key=lambda item: -item[0]))


def _support_relation(env, scene, name, parent, matching, known):
    if parent == "room":
        return Relation(name, "on", parent)
    for relation in matching:
        if relation.kind == "in" and _matches_parent(scene, relation.parent, parent):
            return replace(relation, parent=parent)
    within = Relation(name, "in", parent)
    was_true = any(child == name and kind == "in" and target == parent for child, kind, target, _, _ in known)
    if _relation_in(env, scene, within, was_true, direct=True):
        return within
    for relation in matching:
        if relation.kind == "on" and _matches_parent(scene, relation.parent, parent):
            return replace(relation, parent=parent)
    return Relation(name, "on", parent)


def _entity_samples(env, scene, name, immersion):
    if name in scene.objects or name in scene.groups or name in scene.particles:
        return _child_samples(env, scene, name, name in scene.rigid_names, immersion)
    return _frame_samples(env, scene, name, immersion)


def _frame_samples(env, scene, name, immersion):
    bounds = scene.geometry(env).collision_bounds(scene.colliders[name])
    return _bounds_sample(bounds, immersion) if bounds is not None else np.empty((0, 3))


def _bounds_sample(bounds, immersion):
    lower, upper = bounds
    sample = (lower + upper) / 2
    sample[2] = lower[2] + (upper[2] - lower[2]) * immersion
    return sample[None]


def _direct_parts(scene, parent, *, mpm=False):
    colliders = scene.mpm_colliders if mpm else scene.colliders
    return _split_frames(scene, parent, colliders[parent])


def _split_frames(scene, name, shapes):
    return tuple(
        _Endpoint(name, tuple(i for i in shapes if scene.bodies[i] == frame), frame)
        for frame in sorted({int(scene.bodies[i]) for i in shapes})
    )


def _matches_parent(scene, declared, actual):
    return declared == actual or scene.topology.sources[actual].owner == declared


def _node_loads(scene, contacts):
    loads = {name: [] for name in scene.topology.sources}
    rows = {}
    inactive = scene.inactive_bodies
    for i, (a, b) in enumerate(contacts.pair):
        if a < 0 or b < 0 or int(scene.bodies[a]) in inactive or int(scene.bodies[b]) in inactive:
            continue
        first, second = scene.direct[a], scene.direct[b]
        if first != second:
            rows.setdefault((first, second), []).append(i)
    accum = {}
    for (first, second), indices in rows.items():
        upward = float(contacts.vertical[indices].sum())
        normal = float(np.linalg.norm(contacts.normal[indices], axis=1).sum())
        for child, parent, force, side in ((first, second, upward, 1), (second, first, -upward, 0)):
            old = accum.get((child, parent), RigidContactLoad(parent, 0.0, 0.0, ()))
            labels = {scene.labels[i] for i in contacts.pair[indices, side]}
            accum[child, parent] = RigidContactLoad(
                parent, old.upward + force, old.normal + normal, tuple(sorted(labels.union(old.prims)))
            )
    sources = scene.topology.sources
    for (child, parent), load in tuple(accum.items()):
        if child not in scene.active_components:
            continue
        owner = sources[child].owner
        if sources[parent].owner == owner:
            continue
        previous = accum.get((owner, parent), RigidContactLoad(parent, 0.0, 0.0, ()))
        accum[owner, parent] = RigidContactLoad(
            parent,
            previous.upward + load.upward,
            previous.normal + load.normal,
            tuple(sorted(set(previous.prims).union(load.prims))),
        )
    for (child, _), load in sorted(accum.items()):
        loads[child].append(load)
    return loads


def _total_upward(loads):
    return sum(load.upward for load in loads if load.upward > 0)


def _secondary_contacts(edges, loads_by_node):
    pairs = {frozenset((edge.child, edge.parent)) for edge in edges}
    secondary = []
    for child, loads in loads_by_node.items():
        total = _total_upward(loads)
        secondary.extend((child, load, total) for load in loads if load.normal > SUPPORT_N[0])
    contacts = []
    for child, load, total in sorted(secondary, key=lambda row: -row[1].upward):
        pair = frozenset((child, load.parent))
        if pair not in pairs:
            pairs.add(pair)
            contacts.append(
                LeaningContact(child, load.parent, _load_fraction(load.upward, total), load.prims)
            )
    return tuple(contacts)


def _edge(env, scene, relation, fixed, load=None, joints=(), contact_prims=()):
    pose = None
    name = relation.child
    if name not in (*scene.groups, *scene.particles) and (
        name not in scene.objects or name in scene.rigid_names or name in scene.fixed
    ):
        parent_pose = _endpoint_pose(env, scene, scene.endpoint(relation.parent))
        pose = _relative(parent_pose, _endpoint_pose(env, scene, scene.endpoint(name)))
    site = relation.site
    if site is None and relation.kind in ("on", "in"):
        site = scene.support_site(relation.parent, contact_prims)
    return SceneEdge(
        name,
        relation.parent,
        kind=relation.kind,
        site=site,
        child_site=relation.child_site,
        fixed=fixed,
        pose=pose,
        load=load,
        joints=joints,
        contact_prims=contact_prims,
    )


def _load_fraction(upward, total):
    return max(upward, 0.0) / total if total else None


def _loaded_edge(env, scene, relation, loads, total):
    related = tuple(load for load in loads if _matches_parent(scene, relation.parent, load.parent))
    return _edge(
        env,
        scene,
        relation,
        False,
        _load_fraction(sum(max(0.0, load.upward) for load in related), total),
        contact_prims=tuple(sorted({path for load in related for path in load.prims})),
    )


def _joint_readings(env, scene, indices):
    q_start, qd_start = scene.joint_starts
    return tuple(
        _joint_sample(
            env,
            scene.model.joint_label[index].rsplit("/", 1)[-1],
            scene.joints[index][2].name.lower(),
            slice(*q_start[index : index + 2]),
            slice(*qd_start[index : index + 2]),
        )
        for index in indices
    )


def _joint_sample(env, joint, kind, coordinate, dof):
    return JointReading(
        joint, kind, tuple(map(float, env.joint_q[coordinate])), tuple(map(float, env.joint_qd[dof]))
    )


def _acyclic_edges(options, *, allow_unparented=False):
    choices = {name: deque(edges) for name, edges in options.items()}
    while True:
        selected = {name: edges[0] for name, edges in choices.items()}
        cycle = _parent_cycle(selected, allow_unparented=allow_unparented)
        if not cycle:
            return list(selected.values())
        # Joint edges are structural. At a cycle discard the weakest physical
        # parent and retry that child against its next ranked candidate.
        physical = tuple(name for name in cycle if not selected[name].joints)
        if not physical:
            raise ValueError(f"Joint parent cycle: {cycle}")
        weakest = min(physical, key=lambda name: (selected[name].load or 0.0, name))
        choices[weakest].popleft()
        if not choices[weakest]:
            if not allow_unparented:
                raise ValueError(
                    f"No measured parent for relation node {weakest!r} after breaking cycle {cycle}"
                )
            del choices[weakest]


def _parent_cycle(edges, *, allow_unparented):
    visited = set()
    for child in edges:
        chain = []
        node = child
        while node != "world" and node not in visited:
            if node not in edges:
                if allow_unparented:
                    break
                raise ValueError(f"No measured parent for relation node {node!r}")
            if node in chain:
                return chain[chain.index(node) :]
            chain.append(node)
            node = edges[node].parent
        visited.update(chain)
    return ()


def _group_edge(env, scene, name, edges, parents, *, allow_unparented):
    members = frozenset(scene.groups[name])
    member_edges = {edge.child: edge for edge in edges if edge.child in members}
    direct = []
    for member in scene.groups[name]:
        edge = member_edges[member]
        while edge.parent in members:
            edge = member_edges[edge.parent]
        direct.append(edge)
    parent = _common_parent(
        name, [edge.parent for edge in direct], parents, allow_unparented=allow_unparented
    )
    if parent is None:
        return None
    supported = [edge for edge in direct if edge.parent == parent]
    kind = (
        "on" if sum(edge.kind == "on" for edge in supported) >= PARTICLE_FRACTION[0] * len(direct) else "in"
    )
    return _edge(env, scene, Relation(name, kind, parent), False)


def _particle_parents(env, scene, name, sites, known, tree_parents):
    samples = _child_samples(env, scene, name, False, CAVITY_IMMERSION[0])
    parents = np.full(len(samples), None, dtype=object)
    containers = []
    for relation in sites:
        if relation.child != name or relation.kind != "in" or not isinstance(relation.geometry, Bounds):
            continue
        relation = _bind_parent(env, scene, relation)
        was_true = _relation_key(relation) in known
        mask, volume = _bounds_mask(env, scene, relation, samples, was_true)
        containers.append((relation.parent, volume, mask))
    for parent in tree_parents:
        if parent == "room" or scene.topology.sources[parent].owner == name:
            continue
        edge = Relation(name, "in", parent)
        was_true = _relation_key(edge) in known
        for piece in _direct_parts(scene, parent, mpm=name in scene.particles):
            cavity = scene.cavity(piece)
            mask = _cavity_mask(
                env, scene, cavity, samples, edge.thresholds, was_true, material=name in scene.particles
            )
            if mask.any():
                containers.append((parent, cavity.volume, mask))
    names = {parent for parent, _, _ in containers if parent in tree_parents}
    specificity = {
        parent: len(names.intersection(_ancestor_path(parent, tree_parents)[1:])) for parent in names
    }
    assigned = np.zeros(len(samples), dtype=bool)
    for parent, _, mask in sorted(
        (entry for entry in containers if entry[0] in names),
        key=lambda entry: (-specificity[entry[0]], entry[1], entry[0]),
    ):
        parents[mask & ~assigned] = parent
        assigned |= mask
    return parents.tolist()


def _common_parent(child, samples, parents, *, allow_unparented):
    counts = Counter(sample for sample in samples if sample is not None)
    if not counts or sum(counts.values()) < PARTICLE_FRACTION[0] * len(samples):
        raise ValueError(f"No measured parent for relation node {child!r}")
    node, count = counts.most_common(1)[0]
    if count >= PARTICLE_FRACTION[0] * len(samples):
        return node
    ancestor_paths = [_ancestor_path(parent, parents) for parent in counts]
    common = set(ancestor_paths[0]).intersection(*ancestor_paths[1:])
    parent = next((node for node in ancestor_paths[0] if node in common), None)
    if parent is None and not allow_unparented:
        raise ValueError(f"No common measured parent for relation node {child!r}")
    return parent


def _ancestor_path(node, parents):
    path = [node]
    while path[-1] in parents:
        path.append(parents[path[-1]])
    return path


@wp.kernel
def _vertical_rays(
    meshes: wp.array[wp.uint64],
    origins: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    extents: wp.array[float],
    planes: wp.array[bool],
    transforms: wp.array[wp.transform],
    distances: wp.array[float],
):
    i = wp.tid()
    distances[i] = -1.0
    if planes[i]:
        inverse = wp.transform_inverse(transforms[i])
        origin = wp.transform_point(inverse, origins[i])
        direction = wp.transform_vector(inverse, directions[i])
        if direction[2] != 0.0:
            plane_t = -origin[2] / direction[2]
            if plane_t >= 0.0 and plane_t <= extents[i]:
                distances[i] = plane_t
    else:
        hit = wp.mesh_query_ray(meshes[i], origins[i], directions[i], extents[i])
        if hit.result:
            distances[i] = hit.t


@wp.kernel
def _cloth_bearing_points(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    max_dist: float,
    margin: float,
    precision: float,
    sign: float,
    hits: wp.array[int],
):
    i = wp.tid()
    hit = 0
    p = points[i]
    query = wp.mesh_query_point_no_sign(mesh, p, max_dist)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        delta = (p - closest) * sign
        distance = wp.length(delta)
        if distance <= margin and delta[2] > precision and delta[2] > 0.1 * distance:
            hit = 1
    hits[i] = hit


@wp.kernel
def _cavity_rays(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    depth: float,
    distances: wp.array2d[float],
):
    i, j = wp.tid()
    hit = wp.mesh_query_ray(mesh, points[i], directions[j], depth)
    distances[i, j] = hit.t if hit.result else -1.0
