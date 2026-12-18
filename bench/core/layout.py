"""Read finalized task YAML (bench/suites/<suite>/<name>.yaml) and parse it into Scenes for the runtime.

The single place that validates and writes back authored task configs, producing a Scene with a
ResolvedLayout per layout variant.
"""

from __future__ import annotations

import fcntl
import math
import os
import stat
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from yaml.representer import SafeRepresenter

from bench.core.paths import config_split
from sim.objects.obj import (
    LiquidRegion,
    SceneLiquid,
    SceneObject,
    SceneObjectGroup,
    object_group_poses,
    parse_joint_limits,
)
from sim.objects.registry import (
    OBJECTS,
    asset_id_version,
    asset_relative_path,
    former_asset_path,
    parse_joint_properties,
)
from sim.physics.solvers.fluid import validate_mpm_config
from sim.physics.usd import compose_room, reference_stage
from sim.robots import Robot
from sim.robots.dynamics import ArmReferenceSettings, WholeBodySettings, controller_settings
from sim.utils import REPO
from sim.utils.geometry import IDENTITY, Pose
from sim.world.scene_graph import (
    RelationNode,
    SceneEdge,
    SceneGraph,
    _compose,
    _relative,
    _usd_pose,
    world_poses,
)

__all__ = ["DEFAULT_CONTROL_HZ", "DEFAULT_PHYSICS_HZ", "Layout"]

DEFAULT_CONTROL_HZ = 30.0
DEFAULT_PHYSICS_HZ = 480.0
DEFORMABLE_SOLVERS = ("vbd", "nedo")
MUJOCO_SOLVERS = ("cg", "newton", "pgs")


# Block containers in the authored Layout schema. "*" denotes a sequence item.
# Everything else is an entry rendered in flow style, including object/light items,
# per-instance values, and the values of success parameters. Empty containers use {} or [].
_BLOCK_CONFIG_PATHS = {
    (),
    ("scenes",),
    ("scenes", "*"),
    ("scenes", "*", "objects"),
    ("scenes", "*", "releases"),
    ("scenes", "*", "object_groups"),
    ("scenes", "*", "liquids"),
    ("scenes", "*", "metadata"),
    ("tasks",),
    ("tasks", "*"),
    ("tasks", "*", "metadata"),
    ("tasks", "*", "success"),
    ("tasks", "*", "success", "params"),
    ("tasks", "*", "layouts"),
    ("tasks", "*", "layouts", "*"),
    *(
        ("tasks", "*", "layouts", "*", field)
        for field in (
            "poses",
            "edges",
            "groups",
            "liquids",
            "joint_positions",
            "nodal_positions_w",
            "robot_qpos",
            "object_scope",
            "fixed_overrides",
        )
    ),
    ("tasks", "*", "layouts", "*", "witness"),
    ("tasks", "*", "layouts", "*", "witness", "state"),
    ("tasks", "*", "layouts", "*", "witness", "state", "edges"),
    ("witness",),
    ("witness", "state"),
    ("witness", "state", "edges"),
    ("tasks", "*", "layouts", "*", "witness", "state", "poses"),
    ("tasks", "*", "layouts", "*", "witness", "state", "joint_positions"),
    ("metadata",),
    *(
        scope + ("environment",) + field
        for scope in ((), ("scenes", "*"))
        for field in ((), ("objects",), ("lights",), ("camera_overrides",), ("eval_perturbations",))
    ),
}


@dataclass(frozen=True)
class ObjectScope:
    name: str
    fixed: bool
    reasons: tuple[str, ...]


class LayoutFrames:
    """USD frames that are intrinsic to the room or an entity's asset."""

    def __init__(self, environment, objects):
        self.environment = environment
        self.objects = {obj.instance_id: obj for obj in objects}

    @cached_property
    def room_stage(self):
        env = self.environment
        if "scene_usd" not in env:
            return None
        stage = Usd.Stage.CreateInMemory()
        compose_room(
            stage,
            env["scene_usd"],
            env["scene_prim"],
            env.get("scene_shared", ()),
            room_behavior_variants(env),
        )
        return stage

    @cached_property
    def furniture(self):
        if self.room_stage is None:
            return {}
        scope = self.room_stage.GetPrimAtPath(self.environment["scene_prim"] + "/furniture")
        return {prim.GetName(): prim for prim in scope.GetChildren()} if scope else {}

    def furniture_pose(self, name):
        """Read a room-owned piece of furniture in world coordinates."""
        return _usd_pose(UsdGeom.XformCache().GetLocalToWorldTransform(self.furniture[name]))

    def site_pose(self, parent, site):
        """Return the asset site pose in its owning parent node's frame."""
        owner, _, link = parent.partition("/")
        if owner in ("world", "room", "robot") and site == ".":
            return IDENTITY
        if owner in self.objects:
            obj = self.objects[owner]
            asset = OBJECTS.get(obj.asset_id, path=obj.asset_path)
            stage = reference_stage(
                "Asset", obj.asset_path or asset.usd_path, IDENTITY, obj.scale or asset.scale, actor_pose=True
            )
            root = stage.GetDefaultPrim()
            origin = IDENTITY
        else:
            root = self.furniture[owner]
            stage = root.GetStage()
            origin = self.furniture_pose(owner)
        prim = root if site == "." else stage.GetPrimAtPath(root.GetPath().AppendPath(site))
        if not prim or not prim.IsActive() or not UsdGeom.Xformable(prim):
            raise ValueError(f"{parent}: unknown USD site {site!r}")
        cache = UsdGeom.XformCache()
        if link:
            (body,) = (
                item
                for item in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if item.GetName() == link and item.HasAPI(UsdPhysics.RigidBodyAPI)
            )
            if not prim.GetPath().HasPrefix(body.GetPath()):
                raise ValueError(f"{parent}: site {site!r} is outside the link")
            origin = _usd_pose(cache.GetLocalToWorldTransform(body))
        return _relative(origin, _usd_pose(cache.GetLocalToWorldTransform(prim)))


@dataclass(frozen=True, init=False)
class ResolvedLayout:
    """Physical state resolved for one configured layout variant.

    Args:
        graph: Layout tree including room-owned anchors and normalized root poses.
        frames: USD context for resolving parent sites.
        object_ids: Scene objects in their authored order.
        object_groups: Group definitions carrying their resolved member poses.
        liquids: Liquid definitions carrying this variant's initial fill boxes.
        nodal_positions_w: Recorded deformable nodes keyed by scene object ID.
        recorded_initial_state: Whether reset restores an already settled recording.
        uid: Stable layout identifier shared with the taskset data index.
        cloth_solver: Cloth integration method used by this layout.
    """

    graph: SceneGraph
    frames: LayoutFrames = field(repr=False, compare=False)
    object_ids: tuple[str, ...]
    object_groups: tuple[SceneObjectGroup, ...]
    liquids: tuple[SceneLiquid, ...] = ()
    nodal_positions_w: dict[str, tuple[tuple[float, float, float], ...]] = field(default_factory=dict)
    recorded_initial_state: bool = False
    object_scope: tuple[ObjectScope, ...] = ()
    fixed_overrides: tuple[tuple[str, bool], ...] = ()
    uid: str | None = None
    cloth_solver: str = "vbd"

    def __init__(
        self,
        graph,
        frames,
        object_ids,
        object_groups,
        liquids=(),
        nodal_positions_w=None,
        recorded_initial_state=False,
        object_scope=(),
        fixed_overrides=(),
        uid=None,
        cloth_solver="vbd",
        *,
        object_poses=None,
        robot_qpos=None,
    ):
        object.__setattr__(self, "graph", graph)
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "object_ids", object_ids)
        object.__setattr__(self, "object_groups", object_groups)
        object.__setattr__(self, "liquids", liquids)
        object.__setattr__(self, "nodal_positions_w", {} if nodal_positions_w is None else nodal_positions_w)
        object.__setattr__(self, "recorded_initial_state", recorded_initial_state)
        object.__setattr__(self, "object_scope", object_scope)
        object.__setattr__(self, "fixed_overrides", fixed_overrides)
        object.__setattr__(self, "uid", uid)
        object.__setattr__(self, "cloth_solver", cloth_solver)
        # The editor supplies world-space poses and joint edits. Convert them to edges here.
        if object_poses is not None:
            poses = dict(zip(self.object_ids, object_poses, strict=True))
            if tuple(poses.values()) != self.object_poses:
                graph = self._world_overrides(poses)
        if robot_qpos is not None and robot_qpos != self.robot_qpos:
            positions = dict(robot_qpos)
            parts = {edge.child for edge in graph.edges}
            root = tuple((name, values) for name, values in robot_qpos if f"robot/{name}" not in parts)
            edges = tuple(
                replace(edge, robot_qpos=root)
                if edge.child == "robot"
                else replace(
                    edge,
                    robot_qpos=tuple(
                        (name, positions[name])
                        for name in (edge.child.removeprefix("robot/"),)
                        if name in positions
                    ),
                )
                if edge.child.startswith("robot/")
                else edge
                for edge in graph.edges
            )
            graph = replace(graph, edges=edges)
        object.__setattr__(self, "graph", graph)

    @property
    def world(self) -> dict[str, Pose | None]:
        """Project the layout tree to world poses for scene construction."""
        return self._world(self.graph)

    @property
    def pose_graph(self) -> SceneGraph:
        """Resolve pose-site coordinates into their parent node frames."""
        return self._pose_graph(self.graph)

    def _pose_graph(self, graph):
        if not any(edge.pose_in_site for edge in graph.edges):
            return graph
        return replace(
            graph,
            edges=tuple(
                replace(
                    edge,
                    pose=_compose(self.frames.site_pose(edge.parent, edge.site), edge.pose),
                    pose_in_site=False,
                )
                if edge.pose_in_site
                else edge
                for edge in graph.edges
            ),
        )

    def _world(self, graph):
        graph = self._pose_graph(graph)
        # Preserve the exact components of authored root poses and signed zeros.
        direct = {edge.child: edge.pose for edge in graph.edges if edge.parent == "world"}
        if len(direct) == len(graph.edges):
            return {"world": IDENTITY, **direct}
        return dict(world_poses(graph)) | direct

    def _world_overrides(self, poses):
        return replace(
            self.graph,
            edges=tuple(
                replace(
                    edge, pose=poses[edge.child], parent="world", kind=None, site=None, pose_in_site=False
                )
                if edge.child in poses
                else edge
                for edge in self.graph.edges
            ),
        )

    def with_saved_poses(self, poses, environment_poses):
        """Convert complete Studio world-space edits to the original relative frames."""
        world = self._world(self._world_overrides(poses | environment_poses))
        for edge in self.graph.edges:
            if edge.child not in poses:
                continue
            parent = world[edge.parent]
            if edge.site is not None:
                parent = _compose(parent, self.frames.site_pose(edge.parent, edge.site))
            pose = (
                poses[edge.child]
                if edge.parent == "world" and edge.site is None
                else _relative(parent, poses[edge.child])
            )
            yield replace(edge, pose=pose)

    @property
    def joint_positions(self) -> dict[str, tuple[tuple[str, float], ...]]:
        joints = {}
        for edge in self.graph.edges:
            if edge.joint_positions is not None:
                name = edge.child.partition("/")[0]
                joints[name] = (*joints.get(name, ()), *edge.joint_positions)
        return joints

    @property
    def component_poses(self) -> tuple[tuple[str, Pose], ...]:
        """Project free-body and rod segment placements from their parent edges."""
        components = tuple(edge.child for edge in self.graph.edges if _component_edge(edge, self.object_ids))
        if not components:
            return ()
        world = self.world
        return tuple((name, world[name]) for name in components)

    @property
    def attached_link_poses(self) -> tuple[tuple[str, Pose], ...]:
        """Project attached object links so reset can restore independently posed bodies."""
        links = tuple(
            edge.child
            for edge in self.graph.edges
            if edge.kind == "attached"
            and "/" in edge.child
            and edge.child.partition("/")[0] in self.object_ids
        )
        if not links:
            return ()
        world = self.world
        return tuple((name, world[name]) for name in links)

    @property
    def object_poses(self) -> tuple[Pose, ...]:
        world = self.world
        return tuple(world[name] for name in self.object_ids)

    @property
    def robot_qpos(self) -> tuple[tuple[str, tuple[float, ...]], ...]:
        return tuple(item for edge in self.graph.edges for item in edge.robot_qpos)


@dataclass(frozen=True)
class Scene:
    """One expanded task item bound to a physical scene.

    Args:
        scene_id: Referenced physical-scene identifier.
        task_id: Stable authored task-item identifier.
        objects: Ordered physical scene objects.
        object_groups: Ordered repeated rigid-object groups.
        liquids: Independent PBD particle liquids and their initial fill boxes.
        success: Configured success-term name and parameters.
        environment: Special infrastructure configuration for ground, background, and lights.
        environment_objects: Physical assets declared under ``environment.objects``.
        robot_base: Shared rig pose (XYZW), or None to use the preset's base pose.
        robot_preset: Name of the robot preset.
        robot_mobile: Whether the robot base can move.
        mobile_manipulation: Whether this task requires mobile manipulation.
        robot_controller: Optional controller settings for the task's fixed-base robot.
        prompt: Baked instruction for this scene, or None to fall back to the class prompt.
        layouts: Configured layout variants in file order, at least one.
        selected_layout_index: Cached layout frozen before physics construction, if any.
        max_sim_steps: Resolved task control-step limit; zero disables the limit.
        physics_freq: Configured physics frequency in Hz.
        recorded_initial_state: Whether reset preserves an already settled recording.
        visual_cue: Language marker settings for this task item.
        reference_image: Optional image file accompanying the instruction in evaluation.
    """

    scene_id: str
    task_id: str
    objects: tuple[SceneObject, ...]
    success: dict
    environment: dict
    robot_preset: str
    robot_mobile: bool = False
    environment_objects: tuple[SceneObject, ...] = ()
    object_groups: tuple[SceneObjectGroup, ...] = ()
    liquids: tuple[SceneLiquid, ...] = ()
    robot_base: Pose | None = None
    prompt: str | None = None
    layouts: tuple[ResolvedLayout, ...] = ()
    selected_layout_index: int | None = None
    max_sim_steps: int = 0
    physics_freq: float = DEFAULT_PHYSICS_HZ
    recorded_initial_state: bool = False
    visual_cue: dict | None = None
    reference_image: Path | None = None
    robot_controller: ArmReferenceSettings | WholeBodySettings | None = None
    scoring_path: Path | None = None
    mobile_manipulation: bool = False

    def select_layout(self, layout_index: int) -> Scene:
        """Freeze one configured layout variant before constructing its physics scene.

        Args:
            layout_index: Ordinal index into the configured layout variants.

        Returns:
            Scene carrying that variant's object poses and group definitions.
        """
        layout = self.layouts[layout_index]
        world = layout.world
        joints = layout.joint_positions
        fixed = {edge.child: edge.fixed for edge in layout.graph.edges}
        return replace(
            self,
            objects=tuple(
                replace(
                    obj,
                    pose=world[obj.instance_id],
                    fixed=fixed[obj.instance_id],
                    joint_positions=joints.get(obj.instance_id, obj.joint_positions),
                    nodal_positions_w=layout.nodal_positions_w.get(obj.instance_id, obj.nodal_positions_w),
                )
                for obj in self.objects
            ),
            robot_base=self.robot_base if self.selected_layout_index == layout_index else world["robot"],
            object_groups=layout.object_groups,
            liquids=layout.liquids,
            selected_layout_index=layout_index,
            recorded_initial_state=layout.recorded_initial_state,
        )

    @property
    def entities(self) -> tuple[SceneObject, ...]:
        """Return all physical entities, including environment assets."""
        return self.environment_objects + self.objects

    def entity(self, instance_id: str) -> SceneObject:
        """Resolve one physical entity by its scene-local instance ID."""
        for obj in self.entities:
            if obj.instance_id == instance_id:
                return obj
        raise KeyError(f"Unknown scene entity {instance_id!r}")

    @property
    def requires_gpu_physics(self) -> bool:
        """Whether this scene contains liquids or registered deformable assets."""
        return bool(self.liquids) or any(
            OBJECTS.get(obj.asset_id, path=obj.asset_path).load_type in ("deformable", "rod")
            for obj in (*self.entities, *self.object_groups)
        )


class Layout:
    """Read a finalized layout from its YAML path.

    A YAML file holds reusable ``scenes`` (object layouts), ``tasks`` (a scene
    reference + success function + baked prompt + optional ``layouts`` variants),
    and an optional shared robot-base pose. Poses use the declared +X-forward
    world coordinate frame and are 7-float XYZ+XYZW, matching
    :data:`~sim.utils.geometry.Pose`.

    Args:
        path: Config file path.
    """

    def __init__(
        self,
        path: Path,
        *,
        source=None,
        source_text=None,
        validation_split=None,
        reference_root: Path | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.name = self.path.stem
        self.split = validation_split or config_split(self.path)
        self._reference_root = reference_root
        self._source_text = self.path.read_bytes().decode("utf-8") if source_text is None else source_text
        self._data = source if source is not None else yaml.load(self._source_text, Loader=yaml.CSafeLoader)
        if not isinstance(self._data, dict):
            raise ValueError(f"{self.path} must contain a YAML mapping")
        forbidden = [key for key in ("cameras", "rendering") if key in self._data]
        if forbidden:
            raise ValueError(f"{self.path} stores runtime configuration in task YAML: {', '.join(forbidden)}")
        if "behavior" in self._data:
            raise ValueError(f"{self.path} uses obsolete top-level behavior")
        if "random" in self._data:
            raise ValueError(f"{self.path} uses obsolete top-level random; declare task layouts instead")
        coordinate_frame = self._data.get("coordinate_frame")
        if coordinate_frame != "x_forward_y_left_z_up":
            raise ValueError(
                f"{self.path} uses coordinate_frame={coordinate_frame!r}; expected 'x_forward_y_left_z_up'"
            )
        quaternion_order = self._data.get("quaternion_order")
        if quaternion_order != "xyzw":
            raise ValueError(f"{self.path} uses quaternion_order={quaternion_order!r}; expected 'xyzw'")
        self._asset_id_version = asset_id_version(self._data, self.path)
        self._max_sim_steps = self._read_max_sim_steps()
        self._control_hz = self._read_control_hz()
        self._physics_freq = self._read_physics_freq()
        self._environment = self._read_environment()
        self._environment_objects = self._read_environment_objects()
        (
            self._scene_objects,
            self._scene_object_groups,
            self._scene_environments,
            self._scene_liquids,
        ) = self._read_structure()
        self._robot = self._read_robot(self._data["robot"], "robot") if "robot" in self._data else None

    def is_current(self) -> bool:
        """Check whether the YAML on disk still matches this layout snapshot."""
        try:
            return self.path.read_bytes().decode("utf-8") == self._source_text
        except OSError:
            return False

    @cached_property
    def scenes(self) -> tuple[Scene, ...]:
        """Expand task entries and resolve every configured layout variant.

        Returns:
            Ordered scenes carrying their resolved layout variants.
        """
        robot_base = self.robot_base()
        scoring_path = config_scoring(self._data, self.path.parent)
        bases_by_scene = {
            scene["id"]: _pose_values(scene["robot_base"], f"scene {scene['id']!r}.robot_base")
            for scene in self._data["scenes"]
            if "robot_base" in scene
        }
        releases_by_scene = {
            scene["id"]: scene["releases"] for scene in self._data["scenes"] if "releases" in scene
        }
        scenes = []
        for task in self._data["tasks"]:
            objects = self._scene_objects[task["scene"]]
            releases = releases_by_scene.get(task["scene"])
            frozen_joints = (
                tuple(
                    ObjectScope(obj.instance_id, True, ())
                    for obj in objects
                    if obj.instance_id not in releases
                    and OBJECTS.get(obj.asset_id, path=obj.asset_path).load_type == "articulation"
                )
                if releases is not None
                else None
            )
            groups = self._scene_object_groups[task["scene"]]
            liquids = self._scene_liquids[task["scene"]]
            scene_environment = self._scene_environments[task["scene"]]
            environment_objects = self._objects(scene_environment["objects"], f"{task['scene']}.environment")
            frames = LayoutFrames(scene_environment, (*objects, *environment_objects))
            base = bases_by_scene.get(task["scene"], robot_base)
            task_id = task["id"]
            raw_layouts = task.get("layouts")
            if not isinstance(raw_layouts, list) or not raw_layouts:
                raise ValueError(f"{self.path} task {task_id!r} must define a non-empty layouts sequence")
            robot = (
                self._read_robot(task["robot"], f"task {task_id!r}.robot") if "robot" in task else self._robot
            )
            if robot is None:
                raise ValueError(f"{self.path} task {task_id!r} must define or inherit robot.preset")
            robot_preset, robot_mobile, robot_controller = robot
            reference_image = task.get("reference_image")
            if reference_image is not None:
                reference_image = resolve_config_file(
                    reference_image, self.path.parent, f"{self.path} task {task_id!r}", "reference_image"
                )
            scenes.append(
                Scene(
                    scene_id=task["scene"],
                    task_id=task_id,
                    physics_freq=scene_environment.get("physics_freq", self._physics_freq),
                    max_sim_steps=(task.get("max_sim_steps", self._max_sim_steps) or 0),
                    objects=objects,
                    environment_objects=environment_objects,
                    object_groups=groups,
                    liquids=liquids,
                    success=deepcopy(task.get("success", {})),
                    scoring_path=scoring_path,
                    environment=deepcopy(scene_environment),
                    robot_base=base,
                    robot_preset=robot_preset,
                    robot_mobile=robot_mobile,
                    mobile_manipulation=task.get("mobile_manipulation", False),
                    robot_controller=robot_controller,
                    prompt=task["prompt"],
                    reference_image=reference_image,
                    visual_cue=(
                        task.get("metadata", {}).get("language_generalization", {}).get("visual_cue")
                    ),
                    layouts=tuple(
                        self._resolve_layout(
                            entry,
                            task_id,
                            objects,
                            groups,
                            liquids,
                            frozen_joints,
                            frames,
                            base,
                            robot_mobile,
                        )
                        for entry in raw_layouts
                    ),
                )
            )
        return tuple(scenes)

    def layout_groups(self, task_item_index: int, layout_index: int) -> dict[str, dict]:
        """Return one saved layout variant's group settings.

        Args:
            task_item_index: Ordered entry in the top-level ``tasks`` sequence.
            layout_index: Position of the variant within that task item.

        Returns:
            Group instance IDs mapped to their saved count, center and size.
        """
        layouts = self._data["tasks"][task_item_index].get("layouts", [])
        if layout_index >= len(layouts):
            return {}
        return deepcopy(layouts[layout_index].get("groups", {}))

    def _read_structure(
        self,
    ) -> tuple[
        dict[str, tuple[SceneObject, ...]],
        dict[str, tuple[SceneObjectGroup, ...]],
        dict[str, dict],
        dict[str, tuple[SceneLiquid, ...]],
    ]:
        raw_scenes = self._data.get("scenes")
        if not isinstance(raw_scenes, list):
            raise ValueError(f"{self.path} must define a scenes sequence")
        scenes = {}
        scene_groups = {}
        scene_environments = {}
        scene_liquids = {}
        for raw_scene in raw_scenes:
            scene_id = raw_scene.get("id")
            if not isinstance(scene_id, str) or not scene_id:
                raise ValueError(f"{self.path} contains a scene with an invalid id")
            if scene_id in scenes:
                raise ValueError(f"{self.path} has duplicate scene id {scene_id!r}")
            forbidden = [key for key in ("cameras", "rendering") if key in raw_scene]
            if forbidden:
                raise ValueError(
                    f"{self.path} scene {scene_id!r} stores runtime configuration: {', '.join(forbidden)}"
                )
            raw_objects = raw_scene.get("objects")
            if not isinstance(raw_objects, list):
                raise ValueError(f"{self.path} scene {scene_id!r} must define objects")
            releases = scene_releases(raw_scene) if "releases" in raw_scene else None
            objects = self._objects(raw_objects, scene_id, releases=releases)
            environment = self._scene_environment(raw_scene, scene_id)
            overlap = {obj.instance_id for obj in objects} & {
                obj["instance_id"] for obj in environment["objects"]
            }
            if overlap:
                raise ValueError(
                    f"{self.path} scene {scene_id!r} reuses environment object ids: {sorted(overlap)}"
                )
            raw_groups = raw_scene.get("object_groups", [])
            if not isinstance(raw_groups, list):
                raise ValueError(f"{self.path} scene {scene_id!r} object_groups must be a sequence")
            scenes[scene_id] = objects
            scene_groups[scene_id] = self._object_groups(raw_groups, scene_id, objects)
            scene_liquids[scene_id] = self._liquids(
                raw_scene.get("liquids", []),
                scene_id,
                objects,
                scene_groups[scene_id],
                self._objects(environment["objects"], f"{scene_id}.environment"),
            )
            scene_environments[scene_id] = environment

        raw_tasks = self._data.get("tasks")
        if not isinstance(raw_tasks, list):
            raise ValueError(f"{self.path} must define a tasks sequence")
        task_ids = set()
        for task in raw_tasks:
            task_id = task.get("id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"{self.path} contains a task with an invalid id")
            if task_id in task_ids:
                raise ValueError(f"{self.path} has duplicate task id {task_id!r}")
            task_ids.add(task_id)
            scene_id = task.get("scene")
            if scene_id not in scenes:
                raise ValueError(f"{self.path} task {task_id!r} references unknown scene {scene_id!r}")
            obsolete = [
                key
                for key in (
                    "roles",
                    "parameters",
                    "random",
                    "placement_seeds",
                    "layout_overrides",
                )
                if key in task
            ]
            if obsolete:
                raise ValueError(f"{self.path} task {task_id!r} uses obsolete fields: {', '.join(obsolete)}")
            if "success" in task:
                success = task.get("success")
                if not isinstance(success, dict):
                    raise ValueError(f"{self.path} task {task_id!r} must define success")
                if not isinstance(success.get("func"), str) or not success["func"]:
                    raise ValueError(f"{self.path} task {task_id!r} success.func must be a non-empty string")
                if not isinstance(success.get("params"), dict):
                    raise ValueError(f"{self.path} task {task_id!r} success.params must be a mapping")
            if not isinstance(task.get("prompt"), str):
                raise ValueError(f"{self.path} task {task_id!r} must define a prompt")
            if not isinstance(task.get("mobile_manipulation", False), bool):
                raise ValueError(f"{self.path} task {task_id!r} mobile_manipulation must be a boolean")
        return scenes, scene_groups, scene_environments, scene_liquids

    def _resolve_layout(
        self,
        entry: object,
        task_id: str,
        objects: tuple[SceneObject, ...],
        groups: tuple[SceneObjectGroup, ...],
        liquids: tuple[SceneLiquid, ...],
        frozen_joints: tuple[ObjectScope, ...] | None,
        frames: LayoutFrames,
        base: Pose | None,
        robot_mobile: bool,
    ) -> ResolvedLayout:
        """Resolve one layout entry into object poses and group definitions.

        Args:
            entry: Raw ``layouts`` sequence element; ``groups`` is required exactly
                when the scene registers object groups.
            task_id: Task item identifier used in error messages.
            objects: Registered scene objects, each of which needs an entry.
            groups: Registered scene groups, each of which needs count and box.
            frozen_joints: Joint locks derived from the authored release list, when present.

        Returns:
            The variant's object poses and resolved object groups.
        """
        if (
            not isinstance(entry, dict)
            or ("poses" in entry) == ("edges" in entry)
            or set(entry)
            - {
                "poses",
                "edges",
                "groups",
                "liquids",
                "joint_positions",
                "nodal_positions_w",
                "robot_qpos",
                "recorded_initial_state",
                "witness",
                "object_scope",
                "fixed_overrides",
                "deformable_solver",
                "cloth_solver",
                "uid",
            }
        ):
            raise ValueError(f"{self.path} task {task_id!r} has unsupported layout fields")
        if frozen_joints is not None and entry.keys() & {"object_scope", "fixed_overrides"}:
            raise ValueError(f"{self.path} task {task_id!r} must use scene releases alone.")
        uid = entry.get("uid")
        if uid is not None and (not isinstance(uid, str) or not uid):
            raise ValueError(f"{self.path} task {task_id!r} layout uid must be a non-empty string")
        context = f"{self.path} task {task_id!r} layout"
        deformable_solver = read_deformable_solver(entry, context)
        edges = _layout_edges(entry, objects, frames, base, robot_mobile, context)
        object_ids = {obj.instance_id for obj in objects}

        group_ids = {group.instance_id for group in groups}
        raw_groups = entry.get("groups")
        if group_ids:
            if not isinstance(raw_groups, dict) or set(raw_groups) != group_ids:
                raise ValueError(
                    f"{self.path} task {task_id!r} layout groups must cover every scene object group"
                )
        elif raw_groups is not None:
            raise ValueError(
                f"{self.path} task {task_id!r} layout groups must be omitted for a scene "
                "without object groups"
            )
        resolved_groups = tuple(
            self._layout_group(group, raw_groups[group.instance_id], task_id) for group in groups
        )
        member_ids = {member_id for group in resolved_groups for member_id in group.member_ids}
        conflicts = member_ids & object_ids
        liquid_paths = {
            f"{liquid.instance_id}{suffix}" for liquid in liquids for suffix in ("", "_system", "_material")
        }
        conflicts |= member_ids & liquid_paths
        if conflicts:
            raise ValueError(
                f"{self.path} task {task_id!r} group members shadow scene objects: {sorted(conflicts)}"
            )
        nodal_positions_w = {}
        states = entry.get("nodal_positions_w", {})
        if not isinstance(states, dict) or states.keys() - object_ids:
            raise ValueError(f"{context}: invalid nodal_positions_w")
        for obj in objects:
            if obj.instance_id not in states:
                continue
            if OBJECTS.get(obj.asset_id, path=obj.asset_path).load_type != "deformable":
                raise ValueError(f"{context}: {obj.instance_id!r} is not deformable")
            raw = states[obj.instance_id]
            if not isinstance(raw, list) or not raw:
                raise ValueError(f"{context}: nodal_positions_w requires recorded nodes")
            nodal_positions_w[obj.instance_id] = tuple(
                _box_vector(values, f"{task_id}.{obj.instance_id}.nodal_positions_w") for values in raw
            )
        recorded_initial_state = entry.get("recorded_initial_state", False)
        if not isinstance(recorded_initial_state, bool):
            raise ValueError(f"{self.path} layout recorded_initial_state must be boolean")
        layout = ResolvedLayout(
            uid=uid,
            cloth_solver=deformable_solver,
            object_scope=frozen_joints
            if frozen_joints is not None
            else tuple(
                ObjectScope(name, scope["fixed"], tuple(scope["reasons"]))
                for name, scope in entry.get("object_scope", {}).items()
            ),
            fixed_overrides=tuple(entry.get("fixed_overrides", {}).items()),
            graph=_layout_graph(edges),
            frames=frames,
            object_ids=tuple(obj.instance_id for obj in objects),
            object_groups=resolved_groups,
            liquids=self._layout_liquids(liquids, entry.get("liquids", {})),
            nodal_positions_w=nodal_positions_w,
            recorded_initial_state=recorded_initial_state,
        )
        joints = layout.joint_positions
        for obj in objects:
            if obj.instance_id in joints:
                replace(obj, joint_positions=joints[obj.instance_id])
        poses = layout.world
        return replace(
            layout,
            object_groups=tuple(
                replace(group, member_poses=object_group_poses(group, poses[group.reference]))
                for group in resolved_groups
            ),
        )

    def _layout_group(self, group: SceneObjectGroup, entry: object, task_id: str) -> SceneObjectGroup:
        """Return one registered group carrying a layout entry's count and box.

        Args:
            group: Registered group supplying the identity and reference frame.
            entry: Raw ``groups.<instance_id>`` entry.
            task_id: Task item identifier used in error messages.

        Returns:
            The group definition this layout variant spawns.
        """
        context = f"{self.path} task {task_id!r} group {group.instance_id!r}"
        if (
            not isinstance(entry, dict)
            or not {"count", "center", "size"} <= set(entry)
            or set(entry) - {"count", "center", "size", "member_poses"}
        ):
            raise ValueError(f"{context} requires count, center and size")
        count = entry["count"]
        if type(count) is not int or count <= 0:
            raise ValueError(f"{context} count must be a positive integer")
        raw_poses = entry.get("member_poses", [])
        if not isinstance(raw_poses, list) or (raw_poses and len(raw_poses) != count):
            raise ValueError(f"{context} member_poses must contain exactly count poses")
        return replace(
            group,
            count=count,
            center=_box_vector(entry["center"], f"{context} center"),
            size=_box_vector(entry["size"], f"{context} size", positive=True),
            member_poses=tuple(_pose_values(values, context) for values in raw_poses),
        )

    def _layout_liquids(
        self,
        liquids: tuple[SceneLiquid, ...],
        overrides: object,
    ) -> tuple[SceneLiquid, ...]:
        """Apply optional per-layout fill boxes while keeping physical material settings."""
        if not isinstance(overrides, dict) or set(overrides) - {x.instance_id for x in liquids}:
            raise ValueError(f"{self.path} layout liquids must map registered liquid IDs to boxes")
        result = []
        for liquid in liquids:
            box = overrides.get(liquid.instance_id, {})
            if not isinstance(box, dict) or set(box) - {"center", "size", "radius", "additional_regions"}:
                raise ValueError(f"{self.path} layout liquid has invalid fill override")
            center = _box_vector(box.get("center", liquid.center), "liquid.center")
            size = _box_vector(box.get("size", liquid.size), "liquid.size", positive=True)
            if min(size) < liquid.particle_spacing:
                raise ValueError(f"{self.path} liquid box must fit at least one particle per axis")
            radius = _liquid_radius(box.get("radius", liquid.radius), "liquid.radius", size)
            raw_regions = box.get("additional_regions")
            regions = liquid.additional_regions
            if raw_regions is not None:
                if not isinstance(raw_regions, list) or len(raw_regions) != len(regions):
                    raise ValueError(f"{self.path} layout liquid additional_regions must preserve its count")
                regions = tuple(
                    self._layout_liquid_region(region, raw, liquid.particle_spacing)
                    for region, raw in zip(regions, raw_regions, strict=True)
                )
            result.append(
                replace(liquid, center=center, size=size, radius=radius, additional_regions=regions)
            )
        return tuple(result)

    def _layout_liquid_region(
        self, region: LiquidRegion, raw: object, particle_spacing: float
    ) -> LiquidRegion:
        """Apply a layout variant's center, size, and radius to one region."""
        if not isinstance(raw, dict) or set(raw) - {"center", "size", "radius"}:
            raise ValueError(f"{self.path} layout liquid region has invalid fields")
        center = _box_vector(raw.get("center", region.center), "liquid.region.center")
        size = _box_vector(raw.get("size", region.size), "liquid.region.size", positive=True)
        if min(size) < particle_spacing:
            raise ValueError("liquid.region.size must fit at least one particle per axis")
        radius = _liquid_radius(raw.get("radius", region.radius), "liquid.region.radius", size)
        return replace(region, center=center, size=size, radius=radius)

    def environment(self) -> dict:
        """Return a copy of the shared top-level environment configuration."""
        return deepcopy(self._environment)

    def _read_environment(self) -> dict:
        return self._validate_environment(self._data.get("environment"), "environment")

    def _scene_environment(self, raw_scene: dict, scene_id: str) -> dict:
        """Resolve the physical environment authored for one task scene."""
        raw_environment = raw_scene.get("environment")
        if raw_environment is None:
            return deepcopy(self._environment)
        return self._validate_environment(raw_environment, f"scene {scene_id!r}.environment")

    def _read_environment_objects(self) -> tuple[SceneObject, ...]:
        objects = self._objects(self._environment["objects"], "environment")
        unposed = [obj.instance_id for obj in objects if obj.pose is None]
        if unposed:
            raise ValueError(f"{self.path} environment.objects require a pose: {', '.join(unposed)}")
        return objects

    def _objects(
        self, raw: list[dict], scene_id: str, *, releases: dict | None = None
    ) -> tuple[SceneObject, ...]:
        result = []
        instance_ids = set()
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValueError(f"{self.path} scene {scene_id!r} objects entries must be mappings")
            instance_id = entry.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"{self.path} scene {scene_id!r} has invalid instance_id")
            if instance_id in instance_ids:
                raise ValueError(f"{self.path} scene {scene_id!r} has duplicate instance_id {instance_id!r}")
            instance_ids.add(instance_id)
            asset_id = entry.get("asset_id")
            if not isinstance(asset_id, str):
                raise ValueError(f"{self.path} scene {scene_id!r} object {instance_id!r} requires asset_id")
            asset_path = self._object_asset_path(entry, instance_id)
            asset = OBJECTS.get(asset_id, version=self._asset_id_version, path=asset_path)
            fixed = entry.get("fixed", False)
            if releases is not None:
                if "fixed" in entry:
                    raise ValueError(f"{instance_id}: use scene releases to set mobility.")
                fixed = instance_id not in releases or releases[instance_id].get("joints_only", False)
                if instance_id in releases and fixed and asset.load_type != "articulation":
                    raise ValueError(f"{instance_id}: joints_only requires an articulated asset.")
            if not isinstance(fixed, bool):
                raise ValueError(f"{self.path} object {instance_id!r} fixed must be boolean")
            joint_positions = entry.get("joint_positions", {})
            joint_limits = parse_joint_limits(entry.get("joint_limits", {}))
            if "joint_limits" in entry and asset.load_type != "articulation":
                raise ValueError(f"Rigid object {instance_id!r} cannot define joint_limits")
            if "joint_positions" in entry and asset.load_type != "articulation":
                raise ValueError(f"Rigid object {instance_id!r} cannot define joint_positions")
            if not isinstance(joint_positions, dict) or any(
                not isinstance(name, str)
                or not name
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for name, value in joint_positions.items()
            ):
                raise ValueError(f"Invalid joint_positions for {instance_id!r}")
            raw_pose = entry.get("pose")
            pose = (
                _pose_values(raw_pose, f"{self.path} object {instance_id!r}.pose")
                if raw_pose is not None
                else None
            )
            scale = entry.get("scale")
            if scale is not None:
                if (
                    not isinstance(scale, list)
                    or len(scale) != 3
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value <= 0
                        for value in scale
                    )
                ):
                    raise ValueError(f"{self.path} object {instance_id!r} scale must be positive scale[3]")
                scale = tuple(float(value) for value in scale)
            collision = entry.get("collision", True)
            visible = entry.get("visible", True)
            if not isinstance(collision, bool) or not isinstance(visible, bool):
                raise ValueError(f"{self.path} object {instance_id!r} collision and visible must be boolean")
            material = entry.get("material", {})
            if not isinstance(material, dict):
                raise ValueError(f"{self.path} object {instance_id!r} material must be a mapping")
            color = material.get("color")
            if color is not None:
                if (
                    not isinstance(color, list)
                    or len(color) != 3
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or not 0.0 <= value <= 1.0
                        for value in color
                    )
                ):
                    raise ValueError(
                        f"{self.path} object {instance_id!r} material.color must contain "
                        "three values in [0, 1]"
                    )
                color = tuple(float(value) for value in color)
            roughness = material.get("roughness")
            if roughness is not None:
                if (
                    isinstance(roughness, bool)
                    or not isinstance(roughness, (int, float))
                    or not math.isfinite(roughness)
                    or roughness < 0
                ):
                    raise ValueError(
                        f"{self.path} object {instance_id!r} material.roughness must be "
                        "finite and non-negative"
                    )
                roughness = float(roughness)
            friction = ("static_friction" in material, "dynamic_friction" in material)
            if friction[0] != friction[1]:
                raise ValueError(
                    f"{self.path} object {instance_id!r} material requires "
                    "static_friction and dynamic_friction together"
                )
            static_friction = dynamic_friction = None
            if friction[0]:
                friction_values = (material["static_friction"], material["dynamic_friction"])
                if any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                    for value in friction_values
                ):
                    raise ValueError(
                        f"{self.path} object {instance_id!r} material friction must be "
                        "finite and non-negative"
                    )
                static_friction, dynamic_friction = (float(value) for value in friction_values)
            factory = asset.package(asset_path).behavior
            if "behavior" in entry:
                raise ValueError(f"{instance_id}: declare the behavior in the object's package")
            behavior_params = entry.get("behavior_params", {})
            if not isinstance(behavior_params, dict):
                raise ValueError(f"{self.path} object {instance_id!r} behavior_params must be a mapping")
            if behavior_params and factory is None:
                raise ValueError(f"{self.path} object {instance_id!r} has no stateful behavior")
            if behavior_params:
                behavior_params = behavior_params.copy()
                for name in factory.config_files:
                    if name in behavior_params:
                        behavior_params[name] = str(
                            resolve_config_file(
                                behavior_params[name],
                                self.path.parent,
                                f"{self.path} object {instance_id!r}",
                                f"behavior_params.{name}",
                            )
                        )
            result.append(
                SceneObject(
                    instance_id,
                    asset.asset_id,
                    pose,
                    asset_path=asset_path,
                    joint_positions=tuple(joint_positions.items()),
                    joint_limits=joint_limits,
                    mass=entry.get("mass"),
                    fixed=fixed,
                    scale=scale,
                    collision=collision,
                    visible=visible,
                    material_color=color,
                    material_roughness=roughness,
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                    behavior_params=behavior_params,
                    material_preset=material.get("preset"),
                )
            )
        return tuple(result)

    def _object_groups(
        self,
        raw: list[dict],
        scene_id: str,
        objects: tuple[SceneObject, ...],
    ) -> tuple[SceneObjectGroup, ...]:
        result = []
        object_ids = {obj.instance_id for obj in objects}
        instance_ids = set(object_ids)
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValueError(f"{self.path} scene {scene_id!r} object_groups entries must be mappings")
            instance_id = entry.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"{self.path} scene {scene_id!r} has invalid object group id")
            if instance_id in instance_ids:
                raise ValueError(f"{self.path} scene {scene_id!r} has duplicate instance_id {instance_id!r}")
            asset_id = entry.get("asset_id")
            if not isinstance(asset_id, str):
                raise ValueError(
                    f"{self.path} scene {scene_id!r} object group {instance_id!r} requires asset_id"
                )
            reference = entry.get("reference")
            if reference not in object_ids:
                raise ValueError(
                    f"{self.path} scene {scene_id!r} object group {instance_id!r} "
                    f"references unknown object {reference!r}"
                )
            instance_ids.add(instance_id)
            packing = entry.get("packing", "grid")
            if packing not in ("grid", "sphere_close_packed"):
                raise ValueError(f"{self.path} group {instance_id!r} has invalid packing {packing!r}")
            result.append(
                SceneObjectGroup(
                    instance_id,
                    OBJECTS.get(
                        asset_id,
                        version=self._asset_id_version,
                        path=self._object_asset_path(entry, instance_id),
                    ).asset_id,
                    reference,
                    packing=packing,
                    asset_path=self._object_asset_path(entry, instance_id),
                )
            )
        return tuple(result)

    def _liquids(
        self,
        raw: object,
        scene_id: str,
        objects: tuple[SceneObject, ...],
        groups: tuple[SceneObjectGroup, ...],
        environment_objects: tuple[SceneObject, ...],
    ) -> tuple[SceneLiquid, ...]:
        """Read liquid definitions at the YAML boundary."""
        if not isinstance(raw, list):
            raise ValueError(f"{self.path} scene {scene_id!r} liquids must be a sequence")
        references = {obj.instance_id for obj in objects + environment_objects}
        occupied = references | {group.instance_id for group in groups}
        allowed = set(SceneLiquid.__dataclass_fields__)
        result = []
        for entry in raw:
            if not isinstance(entry, dict) or set(entry) - allowed:
                raise ValueError(f"{self.path} invalid liquid definition: {entry!r}")
            raw_regions = entry.get("additional_regions", [])
            if not isinstance(raw_regions, list):
                raise ValueError(f"{self.path} liquid additional_regions must be a sequence")
            regions = tuple(
                self._liquid_region(
                    region,
                    f"{scene_id}.{entry.get('instance_id')}.additional_regions[{index}]",
                    references,
                )
                for index, region in enumerate(raw_regions)
            )
            liquid = SceneLiquid(**{**entry, "additional_regions": regions})
            identifier = liquid.instance_id
            paths = {identifier, f"{identifier}_system", f"{identifier}_material"}
            if not isinstance(identifier, str) or not Sdf.Path.IsValidIdentifier(identifier):
                raise ValueError(f"{self.path} invalid liquid instance_id {identifier!r}")
            if paths & occupied:
                raise ValueError(f"{self.path} liquid paths collide: {sorted(paths & occupied)}")
            if liquid.reference not in references:
                raise ValueError(f"{self.path} liquid {identifier!r} references unknown object")
            for name in ("particle_spacing", "density", "viscosity", "surface_tension", "cohesion"):
                value = getattr(liquid, name)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"{self.path} liquid {identifier!r} invalid {name}")
            if liquid.particle_spacing == 0 or liquid.density == 0:
                raise ValueError(f"{self.path} liquid spacing and density must be positive")
            if type(liquid.initial_settle_steps) is not int or liquid.initial_settle_steps < 0:
                raise ValueError(
                    f"{self.path} liquid {identifier!r} initial_settle_steps must be non-negative"
                )
            center = _box_vector(liquid.center, f"{identifier}.center")
            size = _box_vector(liquid.size, f"{identifier}.size", positive=True)
            if min(size) < liquid.particle_spacing:
                raise ValueError(f"{self.path} liquid box must fit at least one particle per axis")
            radius = _liquid_radius(liquid.radius, f"{identifier}.radius", size)
            samples_path = None
            if "samples_path" in entry:
                value = entry["samples_path"]
                if not isinstance(value, str) or not value or regions or radius is not None:
                    raise ValueError(f"{self.path} liquid {identifier!r} requires one authored sample region")
                samples_path = self._asset_path(value)
                if samples_path.suffix != ".npy" or not samples_path.is_file():
                    raise ValueError(f"{self.path} liquid {identifier!r} requires a local .npy sample file")
            visual_mdl = None
            if "visual_mdl" in entry:
                visual_mdl = self._asset_path(entry["visual_mdl"])
                if visual_mdl.suffix != ".mdl" or not visual_mdl.is_file():
                    raise ValueError(f"{self.path} liquid {identifier!r} requires a local MDL material")
            color = _box_vector(liquid.color, f"{identifier}.color")
            if any(value < 0 or value > 1 for value in color) or type(liquid.isosurface) is not bool:
                raise ValueError(f"{self.path} liquid requires RGB in [0, 1] and boolean isosurface")
            result.append(
                replace(
                    liquid,
                    center=center,
                    size=size,
                    radius=radius,
                    color=color,
                    samples_path=samples_path,
                    visual_mdl=visual_mdl,
                )
            )
            occupied.update(paths)
        return tuple(result)

    def _liquid_region(self, raw: object, context: str, references: set[str]) -> LiquidRegion:
        """Parse one additional liquid fill region at the YAML boundary."""
        if not isinstance(raw, dict) or set(raw) - {"reference", "center", "size", "radius"}:
            raise ValueError(f"{self.path} liquid region {context} is invalid")
        reference = raw.get("reference")
        if reference not in references:
            raise ValueError(f"{self.path} liquid region {context} has an unknown reference")
        center = _box_vector(raw.get("center"), f"{context}.center")
        size = _box_vector(raw.get("size"), f"{context}.size", positive=True)
        radius = _liquid_radius(raw.get("radius"), f"{context}.radius", size)
        return LiquidRegion(reference, center, size, radius)

    def _object_asset_path(self, entry: dict, instance_id: str) -> Path | None:
        """Resolve an optional scene asset override at the YAML boundary."""
        if "asset_path" not in entry:
            return None
        value = entry["asset_path"]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{self.path} object {instance_id!r} asset_path must be a path")
        path = self._asset_path(value, asset_id=entry["asset_id"])
        if not path.is_file():
            raise ValueError(f"{self.path} object asset does not exist: {path}")
        return path

    def _asset_path(self, value: str, *, asset_id: str | None = None) -> Path:
        return resolve_asset_path(
            value,
            self.path,
            asset_id=asset_id,
            version=self._asset_id_version,
            reference_root=self._reference_root,
        )

    def robot_base(self) -> Pose | None:
        """Return the shared robot rig base pose (XYZW), or None if unset."""
        robot_base = self._data.get("robot_base")
        if robot_base is None:
            return None
        if not isinstance(robot_base, list) or len(robot_base) != 7:
            raise ValueError(f"{self.path} robot_base must be a pose[7]")
        return tuple(map(float, robot_base))

    def _read_robot(
        self, raw: object, label: str
    ) -> tuple[str, bool, ArmReferenceSettings | WholeBodySettings | None]:
        """Resolve the robot preset, base mobility and optional controller settings."""
        if (
            not isinstance(raw, dict)
            or "preset" not in raw
            or raw.keys() - {"preset", "mobile", "controller"}
        ):
            raise ValueError(f"{self.path} {label} must define preset and may define mobile and controller")
        name = raw["preset"]
        if not isinstance(name, str) or not name.replace("-", "_").isidentifier():
            raise ValueError(f"{self.path} {label}.preset must name a robot preset")
        mobile = raw.get("mobile", False)
        if not isinstance(mobile, bool):
            raise ValueError(f"{self.path} {label}.mobile must be a boolean")
        preset = Robot.load(name, mobile=mobile)
        controller = None
        if "controller" in raw:
            config = raw["controller"]
            defaults = preset.controller if isinstance(preset.controller, WholeBodySettings) else None
            expected = "whole_body" if defaults is not None else "arm_reference"
            if (
                (preset.controller is not None and defaults is None)
                or not isinstance(config, dict)
                or config.get("type") != expected
            ):
                raise ValueError(
                    f"{self.path} {label}.controller requires a joint_pd preset and arm_reference "
                    "or a whole_body preset and whole_body"
                )
            try:
                controller = controller_settings(config, whole_body_defaults=defaults)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{self.path} {label}.controller: {error}") from error
        return preset.id, mobile, controller

    @property
    def max_sim_steps(self) -> int:
        """Return the split-validated evaluation control-step limit."""
        return self._max_sim_steps

    def _read_max_sim_steps(self) -> int:
        evaluation = self._data.get("evaluation", {})
        if not isinstance(evaluation, dict) or ("max_sim_steps" not in evaluation and self.split != "train"):
            raise ValueError(f"{self.path} must define evaluation.max_sim_steps")
        return evaluation.get("max_sim_steps", 0) or 0

    @property
    def control_hz(self) -> float:
        """Return the policy control frequency declared by the task config."""
        return self._control_hz

    def _read_control_hz(self) -> float:
        evaluation = self._data.get("evaluation", {})
        value = evaluation.get("control_hz", DEFAULT_CONTROL_HZ)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{self.path} evaluation.control_hz must be a positive number")
        return float(value)

    @property
    def physics_freq(self) -> float:
        """Return the configured integration frequency in Hz."""
        return self._physics_freq

    def _read_physics_freq(self) -> float:
        value = self._data.get("evaluation", {}).get("physics_freq", DEFAULT_PHYSICS_HZ)
        return self._validate_physics_freq(value, "evaluation.physics_freq")

    def _validate_physics_freq(self, value, label) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < self._control_hz
            or not (value / self._control_hz).is_integer()
        ):
            raise ValueError(f"{self.path} {label} must be a positive integer multiple of control_hz")
        return float(value)

    def _validate_environment(self, raw_environment: object, label: str) -> dict:
        if not isinstance(raw_environment, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        required = {"objects", "ground", "background", "lights"}
        missing = required - set(raw_environment)
        if missing:
            raise ValueError(f"{self.path} {label} must define: {', '.join(sorted(missing))}")
        supported = required | {
            "camera_overrides",
            "scene_usd",
            "scene_prim",
            "scene_shared",
            "room_behaviors",
            "robot_material",
            "robot_convex_hull_links",
            "robot_finger_section_z",
            "eval_perturbations",
            "tgs_external_forces_every_iteration",
            "use_mujoco_contacts",
            "prefer_native_mujoco_cpu",
            "mujoco_solver",
            "contact_solref",
            "contact_history_links",
            "ccd_tolerance",
            "enable_sleeping",
            "center_free_joints",
            "cloth_one_way",
            "cloth_iterations",
            "cloth_block_initialization",
            "cloth_self_contact_passes",
            "cloth_self_contact_capacity",
            "cloth_contact_cache",
            "soft_contact_max",
            "physics_freq",
            "mpm_hz",
            "mpm_project_outside",
            "mpm_iterations",
            "mpm_strain_basis",
            "mpm_critical_fraction",
            "mpm_volume_recovery_time",
            "mpm_integration_scheme",
            "cutting",
        }
        unsupported = set(raw_environment) - supported
        if unsupported:
            raise ValueError(
                f"{self.path} {label} contains unsupported fields: {', '.join(sorted(unsupported))}"
            )
        if {"scene_usd", "scene_prim", "scene_shared", "room_behaviors"} & raw_environment.keys():
            path = raw_environment.get("scene_prim")
            if (
                "scene_usd" not in raw_environment
                or not isinstance(path, str)
                or not Sdf.Path(path).IsAbsoluteRootOrPrimPath()
                or path == "/"
            ):
                raise ValueError(f"{self.path} {label} requires scene_usd and an absolute scene_prim")
            shared = raw_environment.get("scene_shared", [])
            if not isinstance(shared, list) or not all(
                isinstance(name, str) and Sdf.Path.IsValidIdentifier(name) for name in shared
            ):
                raise ValueError(f"{self.path} {label}.scene_shared requires sibling prim names")
            _validate_room_behaviors(raw_environment.get("room_behaviors", {}), f"{self.path} {label}")
        if not isinstance(raw_environment["objects"], list):
            raise ValueError(f"{self.path} {label}.objects must be a sequence")
        if not isinstance(raw_environment["lights"], list):
            raise ValueError(f"{self.path} {label}.lights must be a sequence")
        if type(raw_environment.get("tgs_external_forces_every_iteration", False)) is not bool:
            raise ValueError(f"{self.path} {label}.tgs_external_forces_every_iteration must be a boolean")
        if type(raw_environment.get("use_mujoco_contacts", True)) is not bool:
            raise ValueError(f"{self.path} {label}.use_mujoco_contacts must be a boolean")
        for key in (
            "cloth_one_way",
            "cloth_contact_cache",
            "cloth_block_initialization",
            "prefer_native_mujoco_cpu",
        ):
            if type(raw_environment.get(key, False)) is not bool:
                raise ValueError(f"{self.path} {label}.{key} must be a boolean")
        if (mujoco_solver := raw_environment.get("mujoco_solver")) is not None and (
            not isinstance(mujoco_solver, str) or mujoco_solver not in MUJOCO_SOLVERS
        ):
            raise ValueError(f"{self.path} {label}.mujoco_solver must be 'cg', 'newton', or 'pgs'")
        if "cloth_iterations" in raw_environment:
            iterations = raw_environment["cloth_iterations"]
            if type(iterations) is not int or iterations <= 0:
                raise ValueError(f"{self.path} {label}.cloth_iterations must be a positive integer")
        if "soft_contact_max" in raw_environment:
            capacity = raw_environment["soft_contact_max"]
            if type(capacity) is not int or capacity <= 0:
                raise ValueError(f"{self.path} {label}.soft_contact_max must be a positive integer")
        passes = raw_environment.get("cloth_self_contact_passes", 2)
        if type(passes) is not int or passes not in (1, 2):
            raise ValueError(f"{self.path} {label}.cloth_self_contact_passes must be one or two")
        if "cloth_self_contact_capacity" in raw_environment:
            capacity = raw_environment["cloth_self_contact_capacity"]
            if (
                not isinstance(capacity, list)
                or len(capacity) != 2
                or any(type(value) is not int or value <= 0 for value in capacity)
            ):
                raise ValueError(
                    f"{self.path} {label}.cloth_self_contact_capacity requires"
                    " positive vertex and edge capacities"
                )
        if "robot_convex_hull_links" in raw_environment:
            links = raw_environment["robot_convex_hull_links"]
            if not isinstance(links, list) or any(not isinstance(link, str) or not link for link in links):
                raise ValueError(f"{self.path} {label}.robot_convex_hull_links must list body names")
        if "robot_finger_section_z" in raw_environment:
            cuts = raw_environment["robot_finger_section_z"]
            if (
                not isinstance(cuts, list)
                or not cuts
                or any(type(z) not in (int, float) or not math.isfinite(z) for z in cuts)
                or any(a >= b for a, b in zip(cuts[:-1], cuts[1:], strict=True))
            ):
                raise ValueError(f"{self.path} {label}.robot_finger_section_z requires increasing depths")
        physics_freq = self._physics_freq
        if "physics_freq" in raw_environment:
            physics_freq = self._validate_physics_freq(
                raw_environment["physics_freq"], f"{label}.physics_freq"
            )
        self._validate_mpm(raw_environment, label, physics_freq)
        if raw_environment["background"] is not None:
            self._validate_background(raw_environment["background"], f"{label}.background")
        self._validate_ground(raw_environment["ground"], f"{label}.ground")
        self._validate_lights(raw_environment["lights"], f"{label}.lights")
        if "robot_material" in raw_environment:
            self._validate_robot_material(raw_environment["robot_material"], f"{label}.robot_material")
        if "scene_usd" in raw_environment:
            self._validate_usd_path(raw_environment["scene_usd"], f"{label}.scene_usd")
        if "camera_overrides" in raw_environment:
            self._validate_camera_overrides(raw_environment["camera_overrides"], f"{label}.camera_overrides")
        if "eval_perturbations" in raw_environment:
            self._validate_eval_perturbations(
                raw_environment["eval_perturbations"], f"{label}.eval_perturbations"
            )
        environment = deepcopy(raw_environment)
        if environment["background"] is not None:
            environment["background"]["usd_path"] = str(
                self._asset_path(environment["background"]["usd_path"])
            )
        if "scene_usd" in environment:
            environment["scene_usd"] = str(self._asset_path(environment["scene_usd"]))
        return environment

    def _validate_mpm(self, environment: dict, label: str, physics_freq: float | None) -> None:
        mpm_hz = environment.get("mpm_hz")
        if mpm_hz is not None and (
            isinstance(mpm_hz, bool)
            or not isinstance(mpm_hz, (int, float))
            or not math.isfinite(mpm_hz)
            or mpm_hz < self._control_hz
            or not (mpm_hz / self._control_hz).is_integer()
            or (physics_freq and not (physics_freq / mpm_hz).is_integer())
        ):
            raise ValueError(
                f"{self.path} {label}.mpm_hz must divide physics_freq and be a multiple of control_hz"
            )
        if type(environment.get("mpm_project_outside", True)) is not bool:
            raise ValueError(f"{self.path} {label}.mpm_project_outside must be a boolean")
        if (mpm_iterations := environment.get("mpm_iterations")) is not None and (
            type(mpm_iterations) is not int or mpm_iterations < 1 or mpm_hz is None
        ):
            raise ValueError(f"{self.path} {label}.mpm_iterations requires mpm_hz and a positive integer")
        critical_fraction = environment.get("mpm_critical_fraction")
        if isinstance(critical_fraction, bool):
            raise ValueError(f"{self.path} {label}: mpm_critical_fraction must be between 0 and 1")
        validate_mpm_config(
            scheduled=mpm_hz is not None,
            integration_scheme=environment.get("mpm_integration_scheme"),
            strain_basis=environment.get("mpm_strain_basis"),
            critical_fraction=critical_fraction,
            context=f"{self.path} {label}",
        )
        recovery_time = environment.get("mpm_volume_recovery_time")
        if recovery_time is not None and (
            type(recovery_time) not in (int, float) or not math.isfinite(recovery_time) or recovery_time <= 0
        ):
            raise ValueError(f"{self.path} {label}.mpm_volume_recovery_time must be positive and finite")

    def _validate_background(self, background: object, label: str) -> None:
        if not isinstance(background, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        unsupported = set(background) - {"usd_path", "pose", "collision"}
        if unsupported:
            raise ValueError(
                f"{self.path} {label} contains unsupported fields: {', '.join(sorted(unsupported))}"
            )
        usd_path = background.get("usd_path")
        pose = background.get("pose")
        if not isinstance(usd_path, str) or not usd_path or not isinstance(pose, list) or len(pose) != 7:
            raise ValueError(f"{self.path} {label} requires usd_path and pose[7]")
        if "collision" in background and not isinstance(background["collision"], bool):
            raise ValueError(f"{self.path} {label}.collision must be boolean")

    def _validate_camera_overrides(self, overrides: object, label: str) -> None:
        if not isinstance(overrides, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        for camera_name, values in overrides.items():
            if not isinstance(camera_name, str) or not camera_name or not isinstance(values, dict):
                raise ValueError(f"{self.path} {label} entries must be named mappings")
            if not values or set(values) - {"offset_pos", "offset_rot"}:
                raise ValueError(f"{self.path} {label}.{camera_name} supports offset_pos and offset_rot")
            for key, length in (("offset_pos", 3), ("offset_rot", 4)):
                if key not in values:
                    continue
                vector = values[key]
                if (
                    not isinstance(vector, list)
                    or len(vector) != length
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        for value in vector
                    )
                ):
                    raise ValueError(f"{self.path} {label}.{camera_name}.{key} requires {length} numbers")
            quaternion = values.get("offset_rot")
            if quaternion is not None and not math.isclose(
                math.sqrt(sum(value * value for value in quaternion)),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-4,
            ):
                raise ValueError(f"{self.path} {label}.{camera_name}.offset_rot must be normalized")

    def _validate_eval_perturbations(self, values: object, label: str) -> None:
        """Validate policy observation and action perturbations at the YAML boundary."""
        if not isinstance(values, dict) or not values or set(values) - {"action_delay", "state_noise"}:
            raise ValueError(f"{self.path} {label} supports action_delay and state_noise")
        for name, parameters in values.items():
            fields = (
                {"min_steps", "max_steps", "seed"}
                if name == "action_delay"
                else {"joint_sigma_rad", "gripper_sigma_normalized", "seed"}
            )
            if not isinstance(parameters, dict) or set(parameters) != fields:
                raise ValueError(f"{self.path} {label}.{name} requires {sorted(fields)}")
            if type(parameters["seed"]) is not int or parameters["seed"] < 0:
                raise ValueError(f"{self.path} {label}.{name}.seed must be non-negative integer")
            if name == "action_delay":
                low, high = parameters["min_steps"], parameters["max_steps"]
                if type(low) is not int or type(high) is not int or not 0 <= low <= high:
                    raise ValueError(f"{self.path} {label}.{name} requires 0 <= min_steps <= max_steps")
            else:
                for field in ("joint_sigma_rad", "gripper_sigma_normalized"):
                    value = parameters[field]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0
                    ):
                        raise ValueError(f"{self.path} {label}.{name}.{field} must be finite and >= 0")

    def _validate_ground(self, ground: object, label: str) -> None:
        if not isinstance(ground, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        if len(ground.get("size", ())) != 3 or len(ground.get("pose", ())) != 7:
            raise ValueError(f"{self.path} {label} requires size[3] and pose[7]")
        material = ground.get("material")
        if not isinstance(material, dict) or len(material.get("color", ())) != 3:
            raise ValueError(f"{self.path} {label}.material.color must have 3 values")
        if "roughness" not in material or "collision" not in ground:
            raise ValueError(f"{self.path} {label} requires collision and roughness")
        friction = ("static_friction" in material, "dynamic_friction" in material)
        if friction[0] != friction[1]:
            raise ValueError(
                f"{self.path} {label}.material requires static_friction and dynamic_friction together"
            )
        for key in ("static_friction", "dynamic_friction") if friction[0] else ():
            value = material[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{self.path} {label}.material.{key} must be finite and non-negative")
        if "visible" in ground and not isinstance(ground["visible"], bool):
            raise ValueError(f"{self.path} {label}.visible must be boolean")

    def _validate_lights(self, lights: list, label: str) -> None:
        light_ids = set()
        for index, light in enumerate(lights):
            if not isinstance(light, dict):
                raise ValueError(f"{self.path} {label}[{index}] must be a mapping")
            instance_id = light.get("instance_id")
            if (
                not isinstance(instance_id, str)
                or not instance_id
                or not Sdf.Path.IsValidIdentifier(instance_id)
            ):
                raise ValueError(f"{self.path} {label}[{index}] requires a valid USD instance_id")
            if instance_id in light_ids:
                raise ValueError(f"{self.path} {label} has duplicate instance_id {instance_id!r}")
            light_ids.add(instance_id)
            light_type = light.get("type")
            if light_type not in {"dome", "disk"}:
                raise ValueError(f"{self.path} {label} light {instance_id!r} type must be dome or disk")
            supported = {"instance_id", "type", "pose", "color", "intensity", "temperature"}
            if light_type == "disk":
                supported.add("radius")
            unsupported = set(light) - supported
            if unsupported:
                raise ValueError(
                    f"{self.path} {label} light {instance_id!r} contains unsupported fields: "
                    f"{', '.join(sorted(unsupported))}"
                )
            self._validate_light_values(light, label, instance_id, light_type)

    def _validate_light_values(self, light: dict, label: str, instance_id: str, light_type: str) -> None:
        pose = light.get("pose")
        if (
            not isinstance(pose, list)
            or len(pose) != 7
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in pose
            )
            or not math.isclose(
                math.sqrt(sum(value * value for value in pose[3:])),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-4,
            )
        ):
            raise ValueError(f"{self.path} {label} light {instance_id!r} requires a finite pose[7]")
        intensity = light.get("intensity")
        if (
            isinstance(intensity, bool)
            or not isinstance(intensity, (int, float))
            or not math.isfinite(intensity)
            or intensity < 0
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} intensity must be finite and non-negative"
            )
        color = light.get("color")
        if color is not None and (
            not isinstance(color, list)
            or len(color) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                for value in color
            )
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} color must contain three "
                "finite non-negative values"
            )
        if light_type == "dome" and color is None:
            raise ValueError(f"{self.path} {label} light {instance_id!r} dome requires color")
        temperature = light.get("temperature")
        if temperature is not None and (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 1000 <= temperature <= 10000
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} temperature must be within [1000, 10000] K"
            )
        radius = light.get("radius")
        if light_type == "disk" and (
            isinstance(radius, bool)
            or not isinstance(radius, (int, float))
            or not math.isfinite(radius)
            or radius <= 0
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} disk requires a positive finite radius"
            )

    def _validate_robot_material(self, material: object, label: str) -> None:
        if not isinstance(material, dict) or set(material) != {"color", "roughness", "metallic"}:
            raise ValueError(f"{self.path} {label} requires color, roughness, and metallic")
        color = material["color"]
        if (
            not isinstance(color, list)
            or len(color) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
                for value in color
            )
        ):
            raise ValueError(f"{self.path} {label}.color must contain three values in [0, 1]")
        for key in ("roughness", "metallic"):
            value = material[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{self.path} {label}.{key} must be within [0, 1]")

    def _validate_usd_path(self, value: object, label: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{self.path} {label} must be a non-empty path")
        path = self._asset_path(value)
        if not path.is_file():
            raise ValueError(f"{self.path} {label} does not exist: {path}")

    @staticmethod
    def read_prompt(path: Path, task_item_index: int, task_id: str) -> str:
        """Read a task's current authored description, checking its ordered identity."""
        data = yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)
        return _prompt_task(data, task_item_index, task_id)["prompt"]

    def refresh_prompts(self) -> None:
        """Accept description-only edits while preserving the resident layout snapshot."""
        source = self.path.read_bytes().decode("utf-8")
        if source == self._source_text:
            return
        data = yaml.load(source, Loader=yaml.CSafeLoader)
        expected = _expand_yaml_aliases(self._data)
        if isinstance(data, dict) and isinstance(data.get("tasks"), list):
            tasks = data["tasks"]
            if len(tasks) == len(expected["tasks"]):
                for task, current in zip(expected["tasks"], tasks, strict=True):
                    if isinstance(current, dict) and isinstance(current.get("prompt"), str):
                        task["prompt"] = current["prompt"]
        if data != expected:
            raise RuntimeError(f"{self.path} changed on disk; reload the editor before saving")
        self._data, self._source_text = data, source
        self.__dict__.pop("scenes", None)

    @staticmethod
    def save_prompt(
        path: Path, task_item_index: int, task_id: str, expected_prompt: str, prompt: str
    ) -> None:
        """Compare and replace one task description, then save canonical YAML."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Task description cannot be empty")
        if not isinstance(expected_prompt, str):
            raise ValueError("The original task description is missing")
        source = path.read_bytes().decode("utf-8")
        data = parse_task_yaml(source)
        task = _prompt_task(data, task_item_index, task_id)
        if task["prompt"] != expected_prompt:
            raise RuntimeError(
                "Another edit changed the task description. Reopen the editor before saving. "
                "Your current text is preserved."
            )
        task["prompt"] = prompt
        updated = format_task_yaml(data)
        if updated != source:
            _atomic_write_text(path, updated, expected_text=source)

    def save_layout(
        self,
        task_item_index: int,
        layout_index: int,
        poses: dict[str, Pose],
        groups: dict[str, dict],
        fixed_overrides: dict[str, bool],
        environment_poses: dict[str, Pose],
        robot_base: Pose,
        liquids: dict[str, dict] | None = None,
        *,
        scales: dict[str, tuple[float, float, float]] | None = None,
        robot_qpos: dict[str, tuple[float, ...]] | None = None,
    ) -> None:
        """Save one layout variant as a graph, resolving the editor's world poses.

        Args:
            task_item_index: Ordered entry in the top-level ``tasks`` sequence.
            layout_index: Position of the variant; one past the end appends it.
            poses: Pose for every scene object of this variant.
            groups: Count, center and size for every scene object group of this variant.
            fixed_overrides: Explicit fixed choices for objects in this layout.
            environment_poses: Poses for every resolved ``environment.objects`` entity.
            robot_base: Robot rig base pose for this variant.
            liquids: Fill-box overrides; None preserves the saved variant's overrides.
            scales: Changed XYZ scales keyed by scene or environment object ID.
            robot_qpos: Absolute arm and gripper initial positions for this variant.
                None preserves its existing overrides.
        """
        self.refresh_prompts()
        original_source = self._source_text
        data = parse_task_yaml(original_source)
        task = data["tasks"][task_item_index]
        object_ids = {obj.instance_id for obj in self._scene_objects[task["scene"]]}
        group_ids = {group.instance_id for group in self._scene_object_groups[task["scene"]]}
        if set(poses) != object_ids:
            raise ValueError("Layout poses must cover every scene object")
        if set(groups) != group_ids:
            raise ValueError("Layout groups must cover every scene object group")
        unknown_fixed = set(fixed_overrides) - object_ids
        if unknown_fixed:
            raise ValueError(f"Fixed-state updates contain unknown objects: {sorted(unknown_fixed)}")
        if any(type(value) is not bool for value in fixed_overrides.values()):
            raise ValueError("Fixed-state updates must be boolean")
        raw_scene = next(scene for scene in data["scenes"] if scene["id"] == task["scene"])
        raw_environment = raw_scene.get("environment")
        if raw_environment is None:
            raw_environment = data["environment"]
        environment_ids = {obj["instance_id"] for obj in raw_environment["objects"]}
        if set(environment_poses) != environment_ids:
            raise ValueError("Environment poses must contain every resolved environment object")
        scales = scales or {}
        unknown_scales = scales.keys() - (object_ids | environment_ids)
        if unknown_scales:
            raise ValueError(f"Scale updates contain unknown objects: {sorted(unknown_scales)}")

        layouts = task.get("layouts", [])
        if layout_index > len(layouts):
            raise ValueError(f"Layout index {layout_index} skips past the {len(layouts)} saved variants")
        new_layout = layout_index == len(layouts)
        variant = {} if new_layout else layouts[layout_index]
        # An edited layout must be recorded and simplified against its new state.
        for derived_key in ("nodal_positions_w", "recorded_initial_state", "witness", "object_scope"):
            variant.pop(derived_key, None)
        source_index = 0 if new_layout else layout_index
        current = self.scenes[task_item_index].layouts[source_index]
        if robot_qpos is not None:
            current = replace(current, robot_qpos=_robot_qpos(robot_qpos))
        overrides = {
            edge.child: edge
            for edge in current.with_saved_poses(poses | {"robot": robot_base}, environment_poses)
        }
        edges = {edge.child: edge for edge in current.graph.edges} | overrides
        authored = layouts[source_index].get("edges") if layouts else None
        names = tuple(entry["child"] for entry in authored) if authored is not None else tuple(edges)
        variant["edges"] = [
            layout_edge_document(replace(edges[name], fixed=fixed_overrides.get(name, edges[name].fixed)))
            for name in names
        ]
        for key in ("poses", "fixed_overrides", "joint_positions", "robot_qpos"):
            variant.pop(key, None)
        if groups:
            saved_groups = variant.setdefault("groups", {})
            saved_groups.update(
                (
                    name,
                    {"count": entry["count"], "center": list(entry["center"]), "size": list(entry["size"])},
                )
                for name, entry in groups.items()
            )
        if liquids is not None:
            if liquids:
                self._layout_liquids(self._scene_liquids[task["scene"]], liquids)
                variant["liquids"] = liquids
            else:
                variant.pop("liquids", None)
        if new_layout:
            layouts.append(variant)
        task["layouts"] = layouts

        raw_environment_objects = raw_environment["objects"]
        for entry in raw_environment_objects:
            pose = environment_poses[entry["instance_id"]]
            if tuple(entry["pose"]) != tuple(pose):
                entry["pose"] = _pose_values_for_save(pose)
        for entry in (*raw_scene["objects"], *raw_environment_objects):
            instance_id = entry["instance_id"]
            if instance_id in scales:
                entry["scale"] = list(_box_vector(scales[instance_id], f"{instance_id}.scale", positive=True))

        source = format_task_yaml(data)
        _atomic_write_text(self.path, source, expected_text=original_source)
        self._source_text = source
        self._data = yaml.load(source, Loader=yaml.CSafeLoader)
        self.__dict__.pop("scenes", None)
        self._environment = self._read_environment()
        self._environment_objects = self._read_environment_objects()
        (
            self._scene_objects,
            self._scene_object_groups,
            self._scene_environments,
            self._scene_liquids,
        ) = self._read_structure()


class _ConfigRepresenter(SafeRepresenter):
    """Represent each occurrence of an aliased value independently."""

    def ignore_aliases(self, data: object) -> bool:
        return True


class _ConfigLoader(yaml.CSafeLoader):
    """Expand merge keys at their authored position with standard YAML precedence."""

    def flatten_mapping(self, node: MappingNode) -> None:
        merge_tag = "tag:yaml.org,2002:merge"
        if not any(key.tag == merge_tag for key, _ in node.value):
            super().flatten_mapping(node)
            return
        authored = tuple(node.value)
        super().flatten_mapping(node)
        # The safe loader puts the winning value last. Keep it while inserting inherited
        # keys at the merge site, walking each merge sequence in source order.
        resolved = {self.construct_object(key): (key, value) for key, value in node.value}
        explicit = {self.construct_object(key) for key, _ in authored if key.tag != merge_tag}
        ordered = {}
        for key, value in authored:
            if key.tag != merge_tag:
                name = self.construct_object(key)
                ordered[name] = resolved[name]
                continue
            sources = value.value if isinstance(value, SequenceNode) else (value,)
            for source in sources:
                for inherited_key, _ in source.value:
                    name = self.construct_object(inherited_key)
                    if name not in explicit:
                        ordered[name] = resolved[name]
        node.value = list(ordered.values())


def read_deformable_solver(config, context):
    """Read the deformable solver from a layout or packaged scene configuration."""
    solver = config.get("deformable_solver", config.get("cloth_solver", "vbd"))
    if "cloth_solver" in config and config["cloth_solver"] != solver:
        raise ValueError(f"{context} deformable_solver conflicts with cloth_solver")
    if solver not in DEFORMABLE_SOLVERS:
        raise ValueError(f"{context} deformable_solver must be vbd or nedo")
    return solver


def layout_edge_document(edge):
    """Serialize one layout edge."""
    result = {
        "child": edge.child,
        "kind": edge.kind,
        "parent": edge.parent,
        "site": edge.site,
        "pose": list(edge.pose),
        "fixed": edge.fixed,
    }
    if edge.joint_positions is not None:
        result["joint_positions"] = dict(edge.joint_positions)
    if edge.robot_qpos:
        result["robot_qpos"] = {name: list(values) for name, values in edge.robot_qpos}
    return result


def scene_releases(scene: dict) -> dict:
    """Read the authored release map and require one reason per named scene object."""
    releases = scene.get("releases")
    if not isinstance(releases, dict):
        raise ValueError(f"{scene['id']}: declare a releases mapping for scene objects.")
    unknown = releases.keys() - {obj["instance_id"] for obj in scene["objects"]}
    if unknown:
        raise ValueError(f"Releases refer to unknown objects: {', '.join(map(str, unknown))}.")
    for name, release in releases.items():
        if not isinstance(release, dict) or release.keys() - {"reason", "joints_only"}:
            raise ValueError(f"{name}: release requires a reason and accepts optional joints_only.")
        reason = release.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason.splitlines()) != 1:
            raise ValueError(f"{name}: release requires a short nonempty reason.")
        if not isinstance(release.get("joints_only", False), bool):
            raise ValueError(f"{name}: joints_only must be boolean.")
    return releases


def parse_task_yaml(source: str) -> dict:
    """Read a task document with independent values for editing after alias and merge expansion."""
    data = yaml.load(source, Loader=_ConfigLoader)
    if not isinstance(data, dict):
        raise ValueError("Task YAML must contain a mapping")
    return _expand_yaml_aliases(data)


def format_task_yaml(data: dict) -> str:
    """Serialize task data in authored key order using the canonical layout."""
    representer = _ConfigRepresenter(default_flow_style=True, sort_keys=False)
    node = representer.represent_data(data)
    _style_config_node(node, ())
    return yaml.serialize(node, Dumper=yaml.SafeDumper, allow_unicode=True, width=math.inf)


def resolve_asset_path(
    value: str,
    fixture: Path,
    *,
    asset_id: str | None = None,
    version: int = 2,
    reference_root: Path | None = None,
) -> Path:
    """Resolve repository paths and historical members of relocated asset packages."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        if value.startswith("./") or (asset_id is not None and value.startswith("../")):
            return (fixture.parent / path).resolve()
        relative = path
        path = (REPO / relative).resolve()
        if (
            reference_root is not None
            and not path.is_file()
            and relative.parts[:1] == ("assets",)
            and ".." not in relative.parts
        ):
            saved = (reference_root / relative).resolve()
            if saved.is_relative_to(reference_root / "assets") and saved.is_file():
                return saved
    else:
        path = path.resolve()
    if not path.is_file() and (relative := asset_relative_path(path)) is not None:
        if asset_id is None:
            return OBJECTS.former_path(relative, version=version) or path
        asset = OBJECTS.describe(asset_id, version=version)
        return former_asset_path(relative, asset) or path
    return path


def config_scoring(doc: dict, directory: Path) -> Path | None:
    """Resolve the suite's declared scoring source relative to its config."""
    source = doc.get("rubrics_source")
    return (directory / source).resolve() if source is not None else None


def resolve_config_file(value: object, directory: Path, context: str, field: str) -> Path:
    """Resolve a YAML file field relative to its configuration directory."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} {field} must be a non-empty path")
    path = (directory / Path(value).expanduser()).resolve()
    if not path.is_file():
        raise ValueError(f"{context} {field} file does not exist: {path}")
    return path


def room_behavior_variants(environment):
    """Read the USD variant selections declared for room furniture behaviors."""
    return tuple(
        (name, tuple(binding.get("variants", {}).items()))
        for name, binding in environment.get("room_behaviors", {}).items()
    )


def _validate_room_behaviors(bindings, context):
    if not isinstance(bindings, dict):
        raise ValueError(f"{context}.room_behaviors must map furniture names to behavior bindings")
    for name, binding in bindings.items():
        if (
            not isinstance(name, str)
            or not Sdf.Path.IsValidIdentifier(name)
            or not isinstance(binding, dict)
            or binding.keys() - {"asset_id", "behavior_params", "variants", "joint_properties"}
            or not isinstance(binding.get("asset_id"), str)
            or not binding["asset_id"]
            or not isinstance(binding.get("behavior_params", {}), dict)
        ):
            raise ValueError(f"{context}.room_behaviors has an invalid binding for {name!r}")
        variants = binding.get("variants", {})
        if not isinstance(variants, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) or not key or not value
            for key, value in variants.items()
        ):
            raise ValueError(f"{context}.room_behaviors.{name}.variants must map variant sets to selections")
        if "joint_properties" in binding:
            asset = OBJECTS.get(binding["asset_id"])
            parse_joint_properties(
                f"room/{name}",
                asset.load_type,
                binding["joint_properties"],
                location=f"{context}.room_behaviors.{name}.joint_properties",
            )


def _expand_yaml_aliases(value):
    if isinstance(value, dict):
        return {key: _expand_yaml_aliases(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_yaml_aliases(item) for item in value]
    return value


def _style_config_node(node: Node, path: tuple[str, ...] | None) -> None:
    block = path in _BLOCK_CONFIG_PATHS
    if isinstance(node, MappingNode):
        node.flow_style = not block
        for key, value in node.value:
            _style_config_node(key, None)
            _style_config_node(value, (*path, key.value) if block else None)
    elif isinstance(node, SequenceNode):
        node.flow_style = not block
        for item in node.value:
            _style_config_node(item, (*path, "*") if block else None)
    elif isinstance(node, ScalarNode) and node.tag == "tag:yaml.org,2002:str":
        if any(break_char in node.value for break_char in "\r\x85\u2028\u2029"):
            node.style = '"'
        elif "\n" in node.value:
            node.style = "|" if path is not None else '"'


def _pose_values_for_save(pose: Pose) -> list[float]:
    return [round(float(value), 7) for value in pose]


def _read_layout_edge(raw, context):
    """Parse an edge at the YAML boundary."""
    if not isinstance(raw, dict) or raw.keys() - {
        "child",
        "parent",
        "pose",
        "kind",
        "site",
        "fixed",
        "joint_positions",
        "robot_qpos",
    }:
        raise ValueError(f"{context}: invalid layout edge {raw!r}")
    child, parent = raw.get("child"), raw.get("parent")
    if not all(isinstance(name, str) and name for name in (child, parent)):
        raise ValueError(f"{context}: layout edges need child and parent IDs")
    kind, site = raw.get("kind"), raw.get("site")
    if kind not in (None, "on", "in", "hang", "insert", "held", "attached", "retained"):
        raise ValueError(f"{context}: {child} has unknown relation kind {kind!r}")
    if site is not None and (
        not isinstance(site, str)
        or (
            site != "."
            and (
                not Sdf.Path.IsValidPathString(site)
                or ".." in site.split("/")
                or Sdf.Path(site).IsAbsolutePath()
                or not Sdf.Path(site).IsPrimPath()
            )
        )
    ):
        raise ValueError(f"{context}: {child} site must be a relative USD prim path")
    fixed = raw.get("fixed", False)
    if type(fixed) is not bool:
        raise ValueError(f"{context}: {child} fixed must be boolean")
    if kind == "retained" and (site is not None or fixed):
        raise ValueError(f"{context}: {child} retained edge requires a movable child and no site")
    pose = _pose_values(raw.get("pose"), f"{context} {child}.pose")
    return SceneEdge(
        child,
        parent,
        kind=kind,
        site=site,
        fixed=fixed,
        pose=pose,
        pose_in_site=site is not None,
        joint_positions=_joint_positions(raw["joint_positions"], context)
        if "joint_positions" in raw
        else None,
        robot_qpos=_robot_qpos(raw.get("robot_qpos", {})),
    )


def _layout_graph(edges):
    nodes = (
        RelationNode("world", "world"),
        *(
            RelationNode(
                edge.child,
                "room" if edge.child == "room" else "link" if edge.child.startswith("robot/") else "entity",
            )
            for edge in edges
        ),
    )
    return SceneGraph(nodes=nodes, edges=edges)


def _layout_edges(entry, objects, frames, base, robot_mobile, context):
    object_ids = {obj.instance_id for obj in objects}
    if "poses" in entry:
        poses = entry["poses"]
        if not isinstance(poses, dict) or poses.keys() != object_ids:
            raise ValueError(f"{context}: poses must cover every scene object")
        joints = entry.get("joint_positions", {})
        if not isinstance(joints, dict) or joints.keys() - object_ids:
            raise ValueError(f"{context}: invalid joint_positions")
        return (
            *(
                SceneEdge(
                    obj.instance_id,
                    "world",
                    pose=_pose_values(poses[obj.instance_id], context),
                    fixed=obj.fixed,
                    joint_positions=_joint_positions(
                        joints.get(obj.instance_id, dict(obj.joint_positions)), context
                    ),
                )
                for obj in objects
            ),
            SceneEdge(
                "robot",
                "world",
                pose=base,
                fixed=not robot_mobile,
                robot_qpos=_robot_qpos(entry.get("robot_qpos", {})),
            ),
        )
    if entry.keys() & {"joint_positions", "robot_qpos"} or not isinstance(entry["edges"], list):
        raise ValueError(f"{context}: declare poses and joint positions on layout edges")
    authored = tuple(_read_layout_edge(raw, context) for raw in entry["edges"])
    edges = {edge.child: edge for edge in authored}
    if object_ids & {"world", "room", "robot"}:
        raise ValueError(f"{context}: world, room and robot are reserved layout nodes")
    required = object_ids | {"robot"}
    if len(edges) != len(entry["edges"]) or required - edges.keys():
        raise ValueError(f"{context}: need unique edges for every scene object and robot")
    if edges["robot"].fixed == robot_mobile:
        raise ValueError(f"{context}: robot edge fixed must agree with robot.mobile")
    for child, edge in edges.items():
        owner, slash, _ = child.partition("/")
        component = _component_edge(edge, object_ids)
        if child not in required and (
            not slash
            or (not component and (edge.kind != "attached" or edge.parent.partition("/")[0] != owner))
            or (owner not in required and owner not in frames.furniture and owner not in frames.objects)
        ):
            raise ValueError(f"{context}: invalid edge for {child!r}")
        if component and (edge.fixed or edge.joint_positions is not None):
            raise ValueError(f"{context}: {child} must place a free rigid component or rod segment")
        if edge.joint_positions is not None and owner not in object_ids:
            raise ValueError(f"{context}: {child} joint_positions require a scene object")
        if edge.robot_qpos and owner != "robot":
            raise ValueError(f"{context}: {child} robot_qpos requires a robot edge")
    robot_parts = [name for edge in authored for name, _ in edge.robot_qpos]
    if len(robot_parts) != len(set(robot_parts)):
        raise ValueError(f"{context}: a robot part may have only one robot_qpos entry")
    anchors = edges.keys() | {"world"}
    for parent in sorted({edge.parent for edge in edges.values()} - anchors):
        if parent == "room":
            edges[parent] = SceneEdge(parent, "world", kind="attached", pose=IDENTITY, fixed=True)
        elif parent in frames.objects:
            obj = frames.objects[parent]
            edges[parent] = SceneEdge(parent, "world", pose=obj.pose, fixed=obj.fixed)
        elif parent in frames.furniture:
            edges[parent] = SceneEdge(parent, "world", pose=frames.furniture_pose(parent), fixed=True)
        else:
            raise ValueError(f"{context}: unknown parent {parent!r}")
    for child in edges:
        visited = set()
        current = child
        while current != "world":
            if current in visited:
                raise ValueError(f"{context}: layout cycle at {current!r}")
            visited.add(current)
            current = edges[current].parent
    return tuple(edges.values())


def _component_edge(edge, object_ids):
    owner, slash, _ = edge.child.partition("/")
    return bool(slash and owner in object_ids and edge.kind != "attached")


def _joint_positions(raw, context):
    if not isinstance(raw, dict) or any(
        not isinstance(name, str) or not name or type(value) not in (int, float) or not math.isfinite(value)
        for name, value in raw.items()
    ):
        raise ValueError(f"{context}: joint_positions requires named finite joint values")
    return tuple(raw.items())


def _robot_qpos(raw: object) -> tuple[tuple[str, tuple[float, ...]], ...]:
    if not isinstance(raw, dict):
        raise ValueError("layout robot_qpos must map robot part names to initial positions")
    positions = []
    for name, values in raw.items():
        if (
            not isinstance(name, str)
            or not isinstance(values, (list, tuple))
            or not values
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
        ):
            raise ValueError(f"layout robot_qpos requires finite joint values for {name!r}")
        positions.append((name, tuple(map(float, values))))
    return tuple(positions)


def _pose_values(values: object, context: str) -> Pose:
    """Return one authored XYZ+XYZW pose as floats.

    Args:
        values: Raw YAML value expected to be a 7-float pose with a unit quaternion.
        context: Location description used in the error message.

    Returns:
        The pose as a float tuple.
    """
    if (
        not isinstance(values, list)
        or len(values) != 7
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in values
        )
        or not math.isclose(
            math.sqrt(sum(value * value for value in values[3:])),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-4,
        )
    ):
        raise ValueError(f"{context} requires a finite XYZ+XYZW pose[7]")
    return tuple(float(value) for value in values)


def _box_vector(values: object, context: str, *, positive: bool = False) -> tuple[float, float, float]:
    """Return one authored XYZ box vector as floats.

    Args:
        values: Raw YAML value expected to hold three finite numbers.
        context: Location description used in the error message.
        positive: Whether every component must be greater than zero.

    Returns:
        The vector as a float tuple.
    """
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 3
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in values
        )
    ):
        raise ValueError(f"{context} must contain three finite numbers")
    if positive and any(value <= 0 for value in values):
        raise ValueError(f"{context} values must be positive")
    return tuple(float(value) for value in values)


def _liquid_radius(value: object, context: str, size: tuple[float, float, float]) -> float | None:
    """Validate an optional circular XY mask contained by its fill box."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{context} must be a finite positive number or null")
    if value <= 0 or value > min(size[0], size[1]) / 2:
        raise ValueError(f"{context} must fit inside the fill box")
    return float(value)


def _prompt_task(data: object, index: int, task_id: str) -> dict:
    if type(index) is not int or index < 0 or not isinstance(task_id, str) or not task_id:
        raise ValueError("Invalid task index or ID")
    if not isinstance(data, dict):
        raise ValueError("This configuration does not support editing task descriptions")
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or index >= len(tasks):
        raise ValueError("Task not found")
    task = tasks[index]
    if not isinstance(task, dict) or task.get("id") != task_id:
        raise RuntimeError("The task order or ID changed. Reload the configuration.")
    if not isinstance(task.get("prompt"), str):
        raise ValueError("Task description must be text")
    return task


def _replace_text(path: Path, text: str, mode: int) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    try:
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(
    path: Path, text: str, *, expected_text: str | None = None, create: bool = False
) -> None:
    # A stable sidecar lock coordinates gallery and editor writes across atomic replaces.
    locks = Path(__file__).resolve().parents[2] / "temp" / "layout-locks"
    locks.mkdir(parents=True, exist_ok=True)
    key = sha256(str(path.resolve()).encode()).hexdigest()
    with (locks / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if expected_text is not None and path.read_bytes().decode("utf-8") != expected_text:
            raise RuntimeError(f"{path} changed on disk; retry after reloading")
        if create and path.exists():
            raise RuntimeError(f"{path} already exists; retry after reloading")
        mode = 0o644 if create else stat.S_IMODE(path.stat().st_mode)
        _replace_text(path, text, mode)
