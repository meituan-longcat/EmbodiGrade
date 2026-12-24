"""Read finalized task YAML config for runtime scene construction."""

from __future__ import annotations

import gzip
import math
import os
import stat
import tempfile
from collections.abc import Collection
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import yaml
from pxr import Sdf
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from eva_sim.config import config_path, read_config
from eva_sim.content import OBJECTS, ROBOTS
from eva_sim.tasks.base import (
    LiquidRegion,
    Pose,
    ResolvedLayout,
    RobotConfig,
    Scene,
    SceneLiquid,
    SceneObject,
    SceneObjectGroup,
    _object_group_poses,
    parse_joint_limits,
)


class Layout:
    """Read one finalized ``config/<split>/<config_name>.yaml`` task config.

    A YAML file holds reusable ``scenes`` (object layouts), ``tasks`` (a scene
    reference + success function + baked prompt + optional ``layouts`` variants),
    and an optional shared robot-base pose. Poses use the declared +X-forward
    world coordinate frame and are 7-float XYZ+XYZW, matching
    :class:`~eva_sim.tasks.base.Pose`.

    Args:
        config_name: Config file name.
        split: Config subdirectory under ``configs/``.
        task_item_indices: Optional ordered subset for a read-only evaluation worker.
    """

    def __init__(
        self, config_name: str, split: str = "collect", config_root: Path | None = None,
        *, task_item_indices: tuple[int, ...] | None = None,
    ) -> None:
        self.config_name = config_name
        self.split = split
        root = config_root or Path(__file__).resolve().parents[2] / "configs"
        self.path = config_path(root.expanduser() / split / f"{config_name}.yaml")
        self._source_text = read_config(self.path)
        self._data = yaml.load(self._source_text, Loader=yaml.CSafeLoader)
        self._task_item_indices = task_item_indices
        self._checked_assets: set[str] = set()
        if not isinstance(self._data, dict):
            raise ValueError(f"{self.path} must contain a YAML mapping")
        if task_item_indices is not None:
            # Resolve only this worker's scenes. Constructing a SceneObject can
            # already require opening a USD to validate its articulation joints.
            tasks = self._data["tasks"]
            if not task_item_indices or any(i < 0 or i >= len(tasks) for i in task_item_indices):
                raise ValueError(f"Invalid task item selection for {self.path}")
            self._data["tasks"] = [tasks[i] for i in task_item_indices]
            selected = {task["scene"] for task in self._data["tasks"]}
            self._data["scenes"] = [scene for scene in self._data["scenes"] if scene["id"] in selected]
        forbidden = [key for key in ("cameras", "rendering") if key in self._data]
        if forbidden:
            raise ValueError(
                f"{self.path} stores runtime configuration in task YAML: {', '.join(forbidden)}"
            )
        if "behavior" in self._data:
            raise ValueError(f"{self.path} uses obsolete top-level behavior")
        if "random" in self._data:
            raise ValueError(
                f"{self.path} uses obsolete top-level random; declare task layouts instead"
            )
        coordinate_frame = self._data.get("coordinate_frame")
        if coordinate_frame != "x_forward_y_left_z_up":
            raise ValueError(
                f"{self.path} uses coordinate_frame={coordinate_frame!r}; "
                "expected 'x_forward_y_left_z_up'"
            )
        quaternion_order = self._data.get("quaternion_order")
        if quaternion_order != "xyzw":
            raise ValueError(
                f"{self.path} uses quaternion_order={quaternion_order!r}; "
                "expected 'xyzw'"
            )
        self._max_episode_steps = self._read_max_episode_steps()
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
        self._robot_config = self._read_robot_config(
            self._data.get("robot"), "robot", self._environment
        )

    def is_current(self) -> bool:
        """Check whether the YAML on disk still matches this layout snapshot."""
        try:
            return read_config(self.path) == self._source_text
        except OSError:
            return False

    def _read_max_episode_steps(self) -> int:
        if self.split == "train":
            return self._validate_max_episode_steps(
                self._data["evaluation"].get("max_episode_steps", 0),
                "evaluation.max_episode_steps",
            )
        evaluation = self._data.get("evaluation")
        if not isinstance(evaluation, dict) or "max_episode_steps" not in evaluation:
            raise ValueError(f"{self.path} must define evaluation.max_episode_steps")
        return self._validate_max_episode_steps(
            evaluation["max_episode_steps"], "evaluation.max_episode_steps"
        )

    def _validate_max_episode_steps(self, value: object, field: str) -> int:
        if type(value) is not int:
            raise ValueError(f"{self.path} {field} must be an integer")
        if self.split == "collect" and value != 0:
            raise ValueError(f"{self.path} {self.split} {field} must equal 0")
        if self.split == "train" and value < 0:
            raise ValueError(f"{self.path} {self.split} {field} must be nonnegative")
        if self.split == "eval" and value <= 0:
            raise ValueError(f"{self.path} {self.split} {field} must be positive")
        return value

    def max_episode_steps(self) -> int:
        """Return the split-validated evaluation control-step limit."""
        return self._max_episode_steps

    def _read_control_hz(self) -> float:
        evaluation = self._data["evaluation"]
        value = evaluation.get("control_hz")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{self.path} evaluation.control_hz must be a positive number")
        return float(value)

    def control_hz(self) -> float:
        """Return the policy control frequency declared by the task config."""
        return self._control_hz

    def _read_physics_freq(self) -> float:
        if "physics_freq" not in self._data["evaluation"]:
            return 0.0
        value = self._data["evaluation"]["physics_freq"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < self._control_hz
            or not (value / self._control_hz).is_integer()
        ):
            raise ValueError(
                f"{self.path} evaluation.physics_freq must be a positive integer "
                "multiple of control_hz"
            )
        return float(value)

    def _objects(self, raw: list[dict], scene_id: str) -> tuple[SceneObject, ...]:
        result = []
        instance_ids = set()
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValueError(f"{self.path} scene {scene_id!r} objects entries must be mappings")
            instance_id = entry.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"{self.path} scene {scene_id!r} has invalid instance_id")
            if instance_id in instance_ids:
                raise ValueError(
                    f"{self.path} scene {scene_id!r} has duplicate instance_id {instance_id!r}"
                )
            instance_ids.add(instance_id)
            asset_id = entry.get("asset_id")
            if not isinstance(asset_id, str):
                raise ValueError(
                    f"{self.path} scene {scene_id!r} object {instance_id!r} requires asset_id"
                )
            asset = OBJECTS.get(asset_id)
            fixed = entry.get("fixed", False)
            if not isinstance(fixed, bool):
                raise ValueError(f"{self.path} object {instance_id!r} fixed must be boolean")
            joint_positions = entry.get("joint_positions", {})
            joint_limits = parse_joint_limits(entry.get("joint_limits", {}))
            if "joint_limits" in entry and asset.load_type != "articulation":
                raise ValueError(f"Rigid object {instance_id!r} cannot define joint_limits")
            if "joint_positions" in entry and asset.load_type != "articulation":
                raise ValueError(f"Rigid object {instance_id!r} cannot define joint_positions")
            if not isinstance(joint_positions, dict) or any(
                not isinstance(name, str) or not name
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for name, value in joint_positions.items()
            ):
                raise ValueError(f"Invalid joint_positions for {instance_id!r}")
            raw_pose = entry.get("pose")
            pose = (
                Pose(_pose_values(raw_pose, f"{self.path} object {instance_id!r}.pose"))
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
                    raise ValueError(
                        f"{self.path} object {instance_id!r} scale must be positive scale[3]"
                    )
                scale = tuple(float(value) for value in scale)
            collision = entry.get("collision", True)
            visible = entry.get("visible", True)
            if not isinstance(collision, bool) or not isinstance(visible, bool):
                raise ValueError(
                    f"{self.path} object {instance_id!r} collision and visible must be boolean"
                )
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
                static_friction, dynamic_friction = (
                    float(value) for value in friction_values
                )
            behavior_params = entry.get("behavior_params", {})
            if not isinstance(behavior_params, dict):
                raise ValueError(
                    f"{self.path} object {instance_id!r} behavior_params must be a mapping"
                )
            if behavior_params and asset.state_factory is None:
                raise ValueError(f"{self.path} object {instance_id!r} has no stateful behavior")
            result.append(
                SceneObject(
                    instance_id,
                    asset_id,
                    pose,
                    asset_path=self._object_asset_path(entry, instance_id),
                    joint_positions=tuple(joint_positions.items()),
                    joint_limits=joint_limits,
                    fixed=fixed,
                    scale=scale,
                    collision=collision,
                    visible=visible,
                    material_color=color,
                    material_roughness=roughness,
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                    behavior_params=behavior_params,
                )
            )
        return tuple(result)

    def _object_asset_path(self, entry: dict, instance_id: str) -> Path | None:
        """Resolve an optional scene asset override at the YAML boundary."""
        if "asset_path" not in entry:
            asset_id = entry["asset_id"]
            if asset_id not in self._checked_assets:
                OBJECTS.require_file(asset_id)
                self._checked_assets.add(asset_id)
            return None
        value = entry["asset_path"]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{self.path} object {instance_id!r} asset_path must be a path")
        path = self._asset_path(value)
        if not path.is_file():
            raise ValueError(f"{self.path} object asset does not exist: {path}")
        return path

    def _asset_path(self, value: str) -> Path:
        """Resolve repository asset paths independently of the working directory."""
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path.resolve()

    def _read_environment_objects(self) -> tuple[SceneObject, ...]:
        objects = self._objects(self._environment["objects"], "environment")
        unposed = [obj.instance_id for obj in objects if obj.pose is None]
        if unposed:
            raise ValueError(
                f"{self.path} environment.objects require a pose: {', '.join(unposed)}"
            )
        return objects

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
                raise ValueError(
                    f"{self.path} scene {scene_id!r} object_groups entries must be mappings"
                )
            instance_id = entry.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"{self.path} scene {scene_id!r} has invalid object group id")
            if instance_id in instance_ids:
                raise ValueError(
                    f"{self.path} scene {scene_id!r} has duplicate instance_id "
                    f"{instance_id!r}"
                )
            asset_id = entry.get("asset_id")
            if not isinstance(asset_id, str):
                raise ValueError(
                    f"{self.path} scene {scene_id!r} object group {instance_id!r} requires asset_id"
                )
            asset = OBJECTS.get(asset_id)
            if asset.load_type != "rigid":
                raise ValueError(
                    f"{self.path} scene {scene_id!r} object group {instance_id!r} "
                    f"requires a rigid asset"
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
                raise ValueError(
                    f"{self.path} group {instance_id!r} has invalid packing {packing!r}"
                )
            result.append(SceneObjectGroup(
                instance_id, asset_id, reference, packing=packing,
                asset_path=self._object_asset_path(entry, instance_id),
            ))
        return tuple(result)

    def _liquids(
        self, raw: object, scene_id: str, objects: tuple[SceneObject, ...],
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
                raise ValueError(
                    f"{self.path} liquid additional_regions must be a sequence"
                )
            regions = tuple(
                self._liquid_region(
                    region, f"{scene_id}.{entry.get('instance_id')}.additional_regions[{index}]",
                    references,
                )
                for index, region in enumerate(raw_regions)
            )
            fields = dict(entry)
            fields["additional_regions"] = regions
            liquid = SceneLiquid(**fields)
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
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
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
            color = _box_vector(liquid.color, f"{identifier}.color")
            if (
                any(value < 0 or value > 1 for value in color)
                or type(liquid.isosurface) is not bool
            ):
                raise ValueError(
                    f"{self.path} liquid requires RGB in [0, 1] and boolean isosurface"
                )
            result.append(
                replace(liquid, center=center, size=size, radius=radius, color=color)
            )
            occupied.update(paths)
        return tuple(result)

    def _liquid_region(
        self, raw: object, context: str, references: set[str]
    ) -> LiquidRegion:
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
                    f"{self.path} scene {scene_id!r} stores runtime configuration: "
                    f"{', '.join(forbidden)}"
                )
            raw_objects = raw_scene.get("objects")
            if not isinstance(raw_objects, list):
                raise ValueError(f"{self.path} scene {scene_id!r} must define objects")
            objects = self._objects(raw_objects, scene_id)
            environment = self._scene_environment(raw_scene, scene_id)
            overlap = {obj.instance_id for obj in objects} & {
                obj["instance_id"] for obj in environment["objects"]
            }
            if overlap:
                raise ValueError(
                    f"{self.path} scene {scene_id!r} reuses environment object ids: "
                    f"{sorted(overlap)}"
                )
            raw_groups = raw_scene.get("object_groups", [])
            if not isinstance(raw_groups, list):
                raise ValueError(f"{self.path} scene {scene_id!r} object_groups must be a sequence")
            scenes[scene_id] = objects
            scene_groups[scene_id] = self._object_groups(raw_groups, scene_id, objects)
            scene_liquids[scene_id] = self._liquids(
                raw_scene.get("liquids", []), scene_id, objects, scene_groups[scene_id],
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
                raise ValueError(
                    f"{self.path} task {task_id!r} references unknown scene {scene_id!r}"
                )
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
                raise ValueError(
                    f"{self.path} task {task_id!r} uses obsolete fields: {', '.join(obsolete)}"
                )
            success = task.get("success")
            if not isinstance(success, dict):
                raise ValueError(f"{self.path} task {task_id!r} must define success")
            if not isinstance(success.get("func"), str) or not success["func"]:
                raise ValueError(
                    f"{self.path} task {task_id!r} success.func must be a non-empty string"
                )
            if not isinstance(success.get("params"), dict):
                raise ValueError(
                    f"{self.path} task {task_id!r} success.params must be a mapping"
                )
            if not isinstance(task.get("prompt"), str):
                raise ValueError(f"{self.path} task {task_id!r} must define a prompt")
        return scenes, scene_groups, scene_environments, scene_liquids

    def _scene_environment(self, raw_scene: dict, scene_id: str) -> dict:
        """Resolve the physical environment authored for one task scene."""
        raw_environment = raw_scene.get("environment")
        if raw_environment is None:
            return deepcopy(self._environment)
        return self._validate_environment(
            raw_environment, f"scene {scene_id!r}.environment"
        )

    def robot_base(self) -> Pose | None:
        """Return the shared robot rig base pose (XYZW), or None if unset."""
        robot_base = self._data.get("robot_base")
        if robot_base is None:
            return None
        if not isinstance(robot_base, list) or len(robot_base) != 7:
            raise ValueError(f"{self.path} robot_base must be a pose[7]")
        return Pose(robot_base)

    def _read_robot_config(
        self, raw: object, label: str, environment: dict
    ) -> RobotConfig | None:
        """Resolve one arm and base pair against registered runtime assets."""
        if raw is None:
            return None
        if not isinstance(raw, dict) or set(raw) != {"arm", "base"}:
            raise ValueError(f"{self.path} {label} must define exactly arm and base")
        arm, base = raw["arm"], raw["base"]
        if not isinstance(arm, str) or not arm:
            raise ValueError(f"{self.path} {label}.arm must be a registered robot name")
        if base is not None and (not isinstance(base, str) or not base):
            raise ValueError(f"{self.path} {label}.base must be an environment asset_id")
        ROBOTS.get(arm)
        if base is not None:
            environment_assets = {entry["asset_id"] for entry in environment["objects"]}
            if base not in environment_assets:
                raise ValueError(
                    f"{self.path} {label}.base {base!r} must appear in the task environment"
                )
        return RobotConfig(arm, base)

    def _read_environment(self) -> dict:
        return self._validate_environment(self._data.get("environment"), "environment")

    def environment(self) -> dict:
        """Return a copy of the shared top-level environment configuration."""
        return deepcopy(self._environment)

    def _validate_environment(self, raw_environment: object, label: str) -> dict:
        if not isinstance(raw_environment, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        required = {"objects", "ground", "background", "lights"}
        missing = required - set(raw_environment)
        if missing:
            raise ValueError(f"{self.path} {label} must define: {', '.join(sorted(missing))}")
        supported = required | {
            "camera_overrides", "robot_material", "robot_usd_path",
            "robot_initial_joint_offsets", "eval_perturbations",
            "tgs_external_forces_every_iteration",
        }
        unsupported = set(raw_environment) - supported
        if unsupported:
            raise ValueError(
                f"{self.path} {label} contains unsupported fields: "
                f"{', '.join(sorted(unsupported))}"
            )
        if not isinstance(raw_environment["objects"], list):
            raise ValueError(f"{self.path} {label}.objects must be a sequence")
        if not isinstance(raw_environment["lights"], list):
            raise ValueError(f"{self.path} {label}.lights must be a sequence")
        if type(raw_environment.get("tgs_external_forces_every_iteration", False)) is not bool:
            raise ValueError(
                f"{self.path} {label}.tgs_external_forces_every_iteration must be a boolean"
            )
        self._validate_background(raw_environment["background"], f"{label}.background")
        self._validate_ground(raw_environment["ground"], f"{label}.ground")
        self._validate_lights(raw_environment["lights"], f"{label}.lights")
        if "robot_material" in raw_environment:
            self._validate_robot_material(
                raw_environment["robot_material"], f"{label}.robot_material"
            )
        if "robot_usd_path" in raw_environment:
            self._validate_robot_usd_path(
                raw_environment["robot_usd_path"], f"{label}.robot_usd_path"
            )
        if "robot_material" in raw_environment and "robot_usd_path" in raw_environment:
            raise ValueError(
                f"{self.path} {label} cannot combine robot_material and robot_usd_path"
            )
        if "camera_overrides" in raw_environment:
            self._validate_camera_overrides(
                raw_environment["camera_overrides"], f"{label}.camera_overrides"
            )
        if "robot_initial_joint_offsets" in raw_environment:
            offsets = raw_environment["robot_initial_joint_offsets"]
            if not isinstance(offsets, dict) or not offsets:
                raise ValueError(f"{self.path} {label}.robot_initial_joint_offsets must name arms")
            for name, values in offsets.items():
                if (
                    not isinstance(name, str) or not name
                    or not isinstance(values, list) or not values
                    or any(
                        isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        for value in values
                    )
                ):
                    raise ValueError(f"{self.path} {label} requires finite arm joint offsets")
        if "eval_perturbations" in raw_environment:
            self._validate_eval_perturbations(
                raw_environment["eval_perturbations"], f"{label}.eval_perturbations"
            )
        environment = deepcopy(raw_environment)
        environment["background"]["usd_path"] = str(
            self._asset_path(environment["background"]["usd_path"])
        )
        if "robot_usd_path" in environment:
            environment["robot_usd_path"] = str(self._asset_path(environment["robot_usd_path"]))
        return environment

    def _validate_eval_perturbations(self, values: object, label: str) -> None:
        """Validate policy observation and action perturbations at the YAML boundary."""
        if (
            not isinstance(values, dict) or not values
            or set(values) - {"action_delay", "state_noise"}
        ):
            raise ValueError(f"{self.path} {label} supports action_delay and state_noise")
        for name, parameters in values.items():
            fields = (
                {"min_steps", "max_steps", "seed"} if name == "action_delay"
                else {"joint_sigma_rad", "gripper_sigma_normalized", "seed"}
            )
            if not isinstance(parameters, dict) or set(parameters) != fields:
                raise ValueError(f"{self.path} {label}.{name} requires {sorted(fields)}")
            if type(parameters["seed"]) is not int or parameters["seed"] < 0:
                raise ValueError(f"{self.path} {label}.{name}.seed must be non-negative integer")
            if name == "action_delay":
                low, high = parameters["min_steps"], parameters["max_steps"]
                if type(low) is not int or type(high) is not int or not 0 <= low <= high:
                    raise ValueError(
                        f"{self.path} {label}.{name} requires 0 <= min_steps <= max_steps"
                    )
            else:
                for field in ("joint_sigma_rad", "gripper_sigma_normalized"):
                    value = parameters[field]
                    if (
                        isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0
                    ):
                        raise ValueError(
                            f"{self.path} {label}.{name}.{field} must be finite and >= 0"
                        )

    def _validate_camera_overrides(self, overrides: object, label: str) -> None:
        if not isinstance(overrides, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        for camera_name, values in overrides.items():
            if not isinstance(camera_name, str) or not camera_name or not isinstance(values, dict):
                raise ValueError(f"{self.path} {label} entries must be named mappings")
            if not values or set(values) - {"offset_pos", "offset_rot"}:
                raise ValueError(
                    f"{self.path} {label}.{camera_name} supports offset_pos and offset_rot"
                )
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
                    raise ValueError(
                        f"{self.path} {label}.{camera_name}.{key} requires {length} numbers"
                    )
            quaternion = values.get("offset_rot")
            if quaternion is not None and not math.isclose(
                math.sqrt(sum(value * value for value in quaternion)),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-4,
            ):
                raise ValueError(
                    f"{self.path} {label}.{camera_name}.offset_rot must be normalized"
                )

    def _validate_background(self, background: object, label: str) -> None:
        if not isinstance(background, dict):
            raise ValueError(f"{self.path} {label} must be a mapping")
        unsupported = set(background) - {"usd_path", "pose", "collision"}
        if unsupported:
            raise ValueError(
                f"{self.path} {label} contains unsupported fields: "
                f"{', '.join(sorted(unsupported))}"
            )
        usd_path = background.get("usd_path")
        pose = background.get("pose")
        if (
            not isinstance(usd_path, str)
            or not usd_path
            or not isinstance(pose, list)
            or len(pose) != 7
        ):
            raise ValueError(f"{self.path} {label} requires usd_path and pose[7]")
        if "collision" in background and not isinstance(background["collision"], bool):
            raise ValueError(f"{self.path} {label}.collision must be boolean")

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
                f"{self.path} {label}.material requires static_friction and "
                "dynamic_friction together"
            )
        for key in ("static_friction", "dynamic_friction") if friction[0] else ():
            value = material[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"{self.path} {label}.material.{key} must be finite and non-negative"
                )
        if "visible" in ground and not isinstance(ground["visible"], bool):
            raise ValueError(f"{self.path} {label}.visible must be boolean")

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

    def _validate_robot_usd_path(self, value: object, label: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{self.path} {label} must be a non-empty path")
        path = self._asset_path(value)
        if not path.is_file():
            raise ValueError(f"{self.path} {label} does not exist: {path}")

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
                raise ValueError(
                    f"{self.path} {label}[{index}] requires a valid USD instance_id"
                )
            if instance_id in light_ids:
                raise ValueError(f"{self.path} {label} has duplicate instance_id {instance_id!r}")
            light_ids.add(instance_id)
            light_type = light.get("type")
            if light_type not in {"dome", "disk"}:
                raise ValueError(
                    f"{self.path} {label} light {instance_id!r} type must be dome or disk"
                )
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

    def _validate_light_values(
        self, light: dict, label: str, instance_id: str, light_type: str
    ) -> None:
        pose = light.get("pose")
        if (
            not isinstance(pose, list)
            or len(pose) != 7
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in pose
            )
            or not math.isclose(
                math.sqrt(sum(value * value for value in pose[3:])),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-4,
            )
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} requires a finite pose[7]"
            )
        intensity = light.get("intensity")
        if (
            isinstance(intensity, bool)
            or not isinstance(intensity, (int, float))
            or not math.isfinite(intensity)
            or intensity < 0
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} intensity must be finite "
                "and non-negative"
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
                f"{self.path} {label} light {instance_id!r} temperature must be within "
                "[1000, 10000] K"
            )
        radius = light.get("radius")
        if light_type == "disk" and (
            isinstance(radius, bool)
            or not isinstance(radius, (int, float))
            or not math.isfinite(radius)
            or radius <= 0
        ):
            raise ValueError(
                f"{self.path} {label} light {instance_id!r} disk requires a positive "
                "finite radius"
            )

    def scene_ids(self) -> list[str]:
        """Return scene ids in file order."""
        return [scene["id"] for scene in self._data["scenes"]]

    def scene_objects(self, scene_id: str) -> tuple[SceneObject, ...]:
        """Return one physical scene's objects by id."""
        if scene_id not in self._scene_objects:
            raise ValueError(f"Unknown scene {scene_id!r} in {self.path}")
        return self._scene_objects[scene_id]

    def environment_objects(self) -> tuple[SceneObject, ...]:
        """Return physical assets shared by all task scenes in this config."""
        return self._environment_objects

    def scene_object_groups(self, scene_id: str) -> tuple[SceneObjectGroup, ...]:
        """Return one physical scene's repeated rigid-object groups."""
        if scene_id not in self._scene_object_groups:
            raise ValueError(f"Unknown scene {scene_id!r} in {self.path}")
        return self._scene_object_groups[scene_id]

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

    def scenes(self) -> tuple[Scene, ...]:
        """Expand task entries and resolve every configured layout variant.

        Returns:
            Ordered scenes carrying their resolved layout variants.
        """
        robot_base = self.robot_base()
        scene_robot_bases = {
            scene["id"]: Pose(
                _pose_values(scene["robot_base"], f"scene {scene['id']!r}.robot_base")
            )
            for scene in self._data["scenes"]
            if "robot_base" in scene
        }
        scenes = []
        for task in self._data["tasks"]:
            objects = self._scene_objects[task["scene"]]
            groups = self._scene_object_groups[task["scene"]]
            liquids = self._scene_liquids[task["scene"]]
            scene_environment = self._scene_environments[task["scene"]]
            task_id = task["id"]
            raw_layouts = task.get("layouts")
            if not isinstance(raw_layouts, list) or not raw_layouts:
                raise ValueError(
                    f"{self.path} task {task_id!r} must define a non-empty layouts sequence"
                )
            robot_config = self._read_robot_config(
                task.get("robot"),
                f"task {task_id!r}.robot",
                scene_environment,
            ) or self._robot_config
            if (
                robot_config is not None
                and robot_config.base is not None
                and robot_config.base not in {
                    entry["asset_id"] for entry in scene_environment["objects"]
                }
            ):
                raise ValueError(
                    f"{self.path} task {task_id!r} environment must contain base "
                    f"{robot_config.base!r}"
                )
            scenes.append(Scene(
                scene_id=task["scene"],
                task_id=task_id,
                physics_freq=self._physics_freq,
                max_episode_steps=self._validate_max_episode_steps(
                    task.get("max_episode_steps", self._max_episode_steps),
                    f"task {task_id!r}.max_episode_steps",
                ),
                objects=objects,
                environment_objects=self._objects(
                    scene_environment["objects"],
                    f"{task['scene']}.environment",
                ),
                object_groups=groups,
                liquids=liquids,
                success=deepcopy(task["success"]),
                environment=deepcopy(scene_environment),
                robot_base=scene_robot_bases.get(task["scene"], robot_base),
                robot_config=robot_config,
                prompt=task["prompt"],
                visual_cue=(
                    task.get("metadata", {}).get("language_generalization", {}).get("visual_cue")
                ),
                layouts=tuple(
                    self._resolve_layout(entry, task_id, objects, groups, liquids)
                    for entry in raw_layouts
                ),
            ))
        return tuple(scenes)

    def _resolve_layout(
        self,
        entry: object,
        task_id: str,
        objects: tuple[SceneObject, ...],
        groups: tuple[SceneObjectGroup, ...],
        liquids: tuple[SceneLiquid, ...] = (),
    ) -> ResolvedLayout:
        """Resolve one layout entry into object poses and group definitions.

        Args:
            entry: Raw ``layouts`` sequence element; ``groups`` is required exactly
                when the scene registers object groups.
            task_id: Task item identifier used in error messages.
            objects: Registered scene objects, each of which needs an entry.
            groups: Registered scene groups, each of which needs count and box.

        Returns:
            The variant's object poses and resolved object groups.
        """
        if (
            not isinstance(entry, dict) or "poses" not in entry
            or set(entry) - {
                "poses", "groups", "liquids", "joint_positions", "nodal_positions_w",
                "recorded_initial_state", "uid",
            }
        ):
            raise ValueError(
                f"{self.path} task {task_id!r} has unsupported layout fields"
            )
        uid = entry.get("uid")
        if uid is not None and (not isinstance(uid, str) or not uid):
            raise ValueError(f"{self.path} task {task_id!r} layout uid must be a non-empty string")
        object_ids = {obj.instance_id for obj in objects}
        raw_poses = entry["poses"]
        if not isinstance(raw_poses, dict) or set(raw_poses) != object_ids:
            raise ValueError(
                f"{self.path} task {task_id!r} layout poses must cover every scene object"
            )
        poses = {
            instance_id: Pose(
                _pose_values(values, f"{self.path} task {task_id!r} poses.{instance_id}")
            )
            for instance_id, values in raw_poses.items()
        }

        group_ids = {group.instance_id for group in groups}
        raw_groups = entry.get("groups")
        if group_ids:
            if not isinstance(raw_groups, dict) or set(raw_groups) != group_ids:
                raise ValueError(
                    f"{self.path} task {task_id!r} layout groups must cover every "
                    "scene object group"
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
            f"{liquid.instance_id}{suffix}"
            for liquid in liquids for suffix in ("", "_system", "_material")
        }
        conflicts |= member_ids & liquid_paths
        if conflicts:
            raise ValueError(
                f"{self.path} task {task_id!r} group members shadow scene objects: "
                f"{sorted(conflicts)}"
            )
        joint_positions = {}
        nodal_positions_w = {}
        for key in ("joint_positions", "nodal_positions_w"):
            states = entry.get(key, {})
            if not isinstance(states, dict) or set(states) - object_ids:
                raise ValueError(f"{self.path} task {task_id!r} invalid layout {key}")
            for obj in objects:
                if obj.instance_id not in states:
                    continue
                raw = states[obj.instance_id]
                if key == "joint_positions":
                    if not isinstance(raw, dict) or any(
                        not isinstance(name, str) or isinstance(value, bool)
                        or not isinstance(value, (int, float)) or not math.isfinite(value)
                        for name, value in raw.items()
                    ):
                        raise ValueError(f"{self.path} layout {key} requires named joint values")
                    positions = tuple(raw.items())
                    replace(obj, joint_positions=positions)
                    joint_positions[obj.instance_id] = positions
                else:
                    if OBJECTS.get(obj.asset_id).load_type != "deformable":
                        raise ValueError(f"{self.path} {obj.instance_id!r} is not deformable")
                    if not isinstance(raw, list) or not raw:
                        raise ValueError(f"{self.path} layout {key} requires recorded nodes")
                    nodal_positions_w[obj.instance_id] = tuple(
                        _box_vector(values, f"{task_id}.{obj.instance_id}.{key}")
                        for values in raw
                    )
        recorded_initial_state = entry.get("recorded_initial_state", False)
        if not isinstance(recorded_initial_state, bool):
            raise ValueError(f"{self.path} layout recorded_initial_state must be boolean")
        return ResolvedLayout(
            uid=uid,
            object_poses=tuple(poses[obj.instance_id] for obj in objects),
            object_groups=tuple(
                replace(
                    group,
                    member_poses=group.member_poses or tuple(
                        Pose(values)
                        for values in _object_group_poses(group, poses[group.reference]).tolist()
                    ),
                )
                for group in resolved_groups
            ),
            liquids=self._layout_liquids(liquids, entry.get("liquids", {})),
            joint_positions=joint_positions,
            nodal_positions_w=nodal_positions_w,
            recorded_initial_state=recorded_initial_state,
        )

    def _layout_liquids(
        self, liquids: tuple[SceneLiquid, ...], overrides: object,
    ) -> tuple[SceneLiquid, ...]:
        """Apply optional per-layout fill boxes while keeping physical material settings."""
        if not isinstance(overrides, dict) or set(overrides) - {x.instance_id for x in liquids}:
            raise ValueError(f"{self.path} layout liquids must map registered liquid IDs to boxes")
        result = []
        for liquid in liquids:
            box = overrides.get(liquid.instance_id, {})
            if not isinstance(box, dict) or set(box) - {
                "center", "size", "radius", "additional_regions"
            }:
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
                    raise ValueError(
                        f"{self.path} layout liquid additional_regions must preserve its count"
                    )
                regions = tuple(
                    self._layout_liquid_region(region, raw, liquid.particle_spacing)
                    for region, raw in zip(regions, raw_regions, strict=True)
                )
            result.append(
                replace(liquid, center=center, size=size, radius=radius,
                        additional_regions=regions)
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

    def _layout_group(
        self, group: SceneObjectGroup, entry: object, task_id: str
    ) -> SceneObjectGroup:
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
            member_poses=tuple(Pose(_pose_values(values, context)) for values in raw_poses),
        )

    def save_layout(
        self,
        task_item_index: int,
        layout_index: int,
        poses: dict[str, Pose],
        groups: dict[str, dict],
        fixed: dict[str, bool],
        environment_poses: dict[str, Pose],
        robot_base: Pose,
        liquids: dict[str, dict] | None = None,
        *,
        scales: dict[str, tuple[float, float, float]] | None = None,
    ) -> None:
        """Save one layout variant and its scene's authored world poses.

        Args:
            task_item_index: Ordered entry in the top-level ``tasks`` sequence.
            layout_index: Position of the variant; one past the end appends it.
            poses: Pose for every scene object of this variant.
            groups: Count, center and size for every scene object group of this variant.
            fixed: Sparse scene-object fixed-state updates.
            environment_poses: Poses for every resolved ``environment.objects`` entity.
            robot_base: Robot rig base pose in its existing scene or shared scope.
            liquids: Fill-box overrides; None preserves the saved variant's overrides.
            scales: Changed XYZ scales keyed by scene or environment object ID.
        """
        if self._task_item_indices is not None:
            raise RuntimeError("Cannot edit a filtered evaluation layout")
        source = read_config(self.path)
        if source != self._source_text:
            raise RuntimeError(f"{self.path} changed on disk; reload the editor before saving")

        data = deepcopy(self._data)
        task = data["tasks"][task_item_index]
        object_ids = {obj.instance_id for obj in self._scene_objects[task["scene"]]}
        group_ids = {group.instance_id for group in self._scene_object_groups[task["scene"]]}
        if set(poses) != object_ids:
            raise ValueError("Layout poses must cover every scene object")
        if set(groups) != group_ids:
            raise ValueError("Layout groups must cover every scene object group")
        unknown_fixed = set(fixed) - object_ids
        if unknown_fixed:
            raise ValueError(
                f"Fixed-state updates contain unknown objects: {sorted(unknown_fixed)}"
            )
        if any(type(value) is not bool for value in fixed.values()):
            raise ValueError("Fixed-state updates must be boolean")
        raw_scene = next(scene for scene in data["scenes"] if scene["id"] == task["scene"])
        raw_environment = raw_scene.get("environment", data["environment"])
        environment_ids = {obj["instance_id"] for obj in raw_environment["objects"]}
        if set(environment_poses) != environment_ids:
            raise ValueError("Environment poses must contain every resolved environment object")
        scales = scales or {}
        unknown_scales = scales.keys() - (object_ids | environment_ids)
        if unknown_scales:
            raise ValueError(f"Scale updates contain unknown objects: {sorted(unknown_scales)}")

        for scene_entry in raw_scene["objects"]:
            if scene_entry["instance_id"] in fixed:
                scene_entry["fixed"] = fixed[scene_entry["instance_id"]]

        layouts = task.get("layouts", [])
        if layout_index > len(layouts):
            raise ValueError(
                f"Layout index {layout_index} skips past the {len(layouts)} saved variants"
            )
        # One variant per line: block mapping with inline poses and, when the scene
        # registers groups, inline group settings.
        variant = {
            "poses": _FlowMap({
                instance_id: _pose_flow(pose) for instance_id, pose in sorted(poses.items())
            })
        }
        if groups:
            variant["groups"] = _FlowMap({
                instance_id: _inline_group(entry)
                for instance_id, entry in sorted(groups.items())
            })
        if layout_index < len(layouts):
            for key in ("joint_positions", "nodal_positions_w", "recorded_initial_state", "uid"):
                if key in layouts[layout_index]:
                    variant[key] = layouts[layout_index][key]
        if liquids is None and layout_index < len(layouts):
            liquids = layouts[layout_index].get("liquids", {})
        if liquids:
            self._layout_liquids(self._scene_liquids[task["scene"]], liquids)
            variant["liquids"] = liquids
        if layout_index == len(layouts):
            layouts.append(variant)
        else:
            layouts[layout_index] = variant
        task["layouts"] = layouts
        for layout in layouts:
            layout["poses"] = _FlowMap({
                instance_id: _FlowList(values)
                for instance_id, values in layout["poses"].items()
            })
            if layout.get("groups"):
                layout["groups"] = _FlowMap({
                    instance_id: _inline_group(entry)
                    for instance_id, entry in layout["groups"].items()
                })

        raw_environment_objects = raw_environment["objects"]
        for entry in raw_environment_objects:
            entry["pose"] = _pose_flow(environment_poses[entry["instance_id"]])
        for entry in (*raw_scene["objects"], *raw_environment_objects):
            instance_id = entry["instance_id"]
            if instance_id in scales:
                entry["scale"] = _FlowList(
                    _box_vector(scales[instance_id], f"{instance_id}.scale", positive=True)
                )
        robot_scope = raw_scene if "robot_base" in raw_scene else data
        robot_scope["robot_base"] = _pose_flow(robot_base)

        source = self._render_layout_update(source, data, task_item_index, fixed, scales.keys())
        parsed = yaml.safe_load(source)
        if parsed != data:
            raise RuntimeError(f"Refusing to save invalid YAML update for {self.path}")
        _atomic_write_text(self.path, source)
        self._source_text = source
        self._data = parsed
        self._environment = self._read_environment()
        self._environment_objects = self._read_environment_objects()
        (
            self._scene_objects,
            self._scene_object_groups,
            self._scene_environments,
            self._scene_liquids,
        ) = self._read_structure()


    def _render_layout_update(
        self, source: str, data: dict, task_item_index: int, fixed: dict[str, bool],
        scaled_ids: Collection[str],
    ) -> str:
        """Patch selected YAML nodes without rewriting scene declarations or comments."""
        task = data["tasks"][task_item_index]
        raw_scene = next(scene for scene in data["scenes"] if scene["id"] == task["scene"])
        raw_environment_objects = raw_scene.get("environment", data["environment"])["objects"]
        root = yaml.compose(source)
        if not isinstance(root, MappingNode):
            raise ValueError(f"{self.path} must contain a YAML mapping")
        top = _mapping_nodes(root)
        tasks = top["tasks"][1]
        if not isinstance(tasks, SequenceNode):
            raise ValueError(f"{self.path} tasks must be a YAML sequence")
        task_node = tasks.value[task_item_index]
        if not isinstance(task_node, MappingNode):
            raise ValueError(f"{self.path} tasks entries must be mappings")
        task_nodes = _mapping_nodes(task_node)

        if "layouts" in task_nodes:
            key_node, value_node = task_nodes["layouts"]
            indent = key_node.start_mark.column
            start = key_node.start_mark.index - indent
            end = value_node.end_mark.index
            if not value_node.flow_style:
                end -= value_node.end_mark.column
        else:
            indent = 2
            start = end = task_node.end_mark.index
        replacements = [
            (start, end, f"{' ' * indent}layouts:\n{_dump_yaml_value(task['layouts'], indent)}")
        ]
        replacements.extend(_external_yaml_alias_patches(source, start, end))

        scenes = top["scenes"][1]
        if not isinstance(scenes, SequenceNode):
            raise ValueError(f"{self.path} scenes must be a YAML sequence")
        scene_node = next(
            node
            for node, scene in zip(scenes.value, data["scenes"], strict=True)
            if scene["id"] == task["scene"]
        )
        if not isinstance(scene_node, MappingNode):
            raise ValueError(f"{self.path} scenes entries must be mappings")
        scene_fields = _mapping_nodes(scene_node)
        scene_objects = scene_fields["objects"][1]
        if not isinstance(scene_objects, SequenceNode):
            raise ValueError(f"{self.path} scene objects must be a YAML sequence")
        scale_patches = []
        scale_alias_patches = []
        for node, entry in zip(scene_objects.value, raw_scene["objects"], strict=True):
            instance_id = entry["instance_id"]
            if instance_id not in fixed and instance_id not in scaled_ids:
                continue
            if not isinstance(node, MappingNode):
                raise ValueError(f"{self.path} scene objects entries must be mappings")
            if instance_id in scaled_ids:
                patch, aliases = _object_scale_patch(source, node, entry["scale"])
                scale_patches.append(patch)
                scale_alias_patches.extend(aliases)
            if instance_id not in fixed:
                continue
            fields = _mapping_nodes(node)
            if "fixed" in fields:
                fixed_node = fields["fixed"][1]
                replacements.append(
                    (
                        fixed_node.start_mark.index,
                        fixed_node.end_mark.index,
                        "true" if entry["fixed"] else "false",
                    )
                )
            else:
                indent = next(iter(fields.values()))[0].start_mark.column
                replacements.append(
                    (
                        node.end_mark.index - node.end_mark.column,
                        node.end_mark.index - node.end_mark.column,
                        f"{' ' * indent}fixed: {'true' if entry['fixed'] else 'false'}\n",
                    )
                )

        environment_fields = scene_fields if "environment" in raw_scene else top
        environment = environment_fields["environment"][1]
        if not isinstance(environment, MappingNode):
            raise ValueError(f"{self.path} environment must be a YAML mapping")
        environment_objects = _mapping_nodes(environment)["objects"][1]
        if not isinstance(environment_objects, SequenceNode):
            raise ValueError(f"{self.path} environment.objects must be a YAML sequence")
        for node, entry in zip(environment_objects.value, raw_environment_objects, strict=True):
            if not isinstance(node, MappingNode):
                raise ValueError(f"{self.path} environment.objects entries must be mappings")
            key_node, pose_node = _mapping_nodes(node)["pose"]
            replacements.append(_inline_field_patch(key_node, pose_node, entry["pose"]))
            if entry["instance_id"] in scaled_ids:
                patch, aliases = _object_scale_patch(source, node, entry["scale"])
                scale_patches.append(patch)
                scale_alias_patches.extend(aliases)
        replacements.extend(
            alias for alias in scale_alias_patches
            if not any(start <= alias[0] < end for start, end, _ in scale_patches)
        )
        replacements.extend(scale_patches)

        robot_fields = scene_fields if "robot_base" in raw_scene else top
        robot_scope = raw_scene if "robot_base" in raw_scene else data
        if "robot_base" in robot_fields:
            key_node, robot_base_node = robot_fields["robot_base"]
            replacements.append(
                _inline_field_patch(key_node, robot_base_node, robot_scope["robot_base"])
            )
        else:
            source = f"{source.rstrip()}\nrobot_base: {_dump_inline(data['robot_base'])}\n"

        for start, end, rendered in sorted(replacements, reverse=True):
            source = f"{source[:start]}{rendered}{source[end:]}"
        return source


def _external_yaml_alias_patches(source: str, start: int, end: int) -> list[tuple[int, int, str]]:
    """Expand external references to anchors removed by a block replacement."""
    tokens = list(yaml.scan(source))
    anchors = {
        token.value: token.start_mark.index
        for token in tokens
        if isinstance(token, yaml.tokens.AnchorToken) and start <= token.start_mark.index < end
    }
    aliases = [
        token for token in tokens
        if isinstance(token, yaml.tokens.AliasToken) and token.value in anchors
        and not start <= token.start_mark.index < end
    ]
    if not aliases:
        return []

    loader = yaml.SafeLoader(source)
    try:
        pending = [loader.get_single_node()]
        nodes = {}
        while pending:
            node = pending.pop()
            if node.start_mark.index in nodes:
                continue
            nodes[node.start_mark.index] = node
            if isinstance(node, MappingNode):
                pending.extend(child for pair in node.value for child in pair)
            elif isinstance(node, SequenceNode):
                pending.extend(node.value)
        patches = []
        for alias in aliases:
            value = loader.construct_object(nodes[anchors[alias.value]], deep=True)
            rendered = yaml.dump(
                value, Dumper=_Dumper, default_flow_style=True, sort_keys=False,
                allow_unicode=True, width=1000,
            ).strip().removesuffix("\n...")
            patches.append((alias.start_mark.index, alias.end_mark.index, rendered))
        return patches
    finally:
        loader.dispose()


def _inline_field_patch(key: ScalarNode, value: Node, data: object) -> tuple[int, int, str]:
    """Replace a scalar/sequence field, preserving a block value's trailing newline."""
    ending = ""
    if value.end_mark.line > value.start_mark.line:
        ending = "\n" + " " * value.end_mark.column
    return (
        key.start_mark.index, value.end_mark.index,
        f"{key.value}: {_dump_inline(data)}{ending}",
    )


def _object_scale_patch(
    source: str, node: MappingNode, scale: _FlowList,
) -> tuple[tuple[int, int, str], list[tuple[int, int, str]]]:
    """Patch scale in place, retaining other objects' values if it was anchored."""
    fields = _mapping_nodes(node)
    rendered = _dump_inline(scale)
    if "scale" not in fields:
        if node.flow_style:
            end = node.end_mark.index - 1
            separator = " " if source[node.start_mark.index:end].rstrip().endswith(",") else ", "
            return (end, end, f"{separator}scale: {rendered}"), []
        indent = fields["instance_id"][0].start_mark.column
        end = node.end_mark.index - node.end_mark.column
        return (end, end, f"{' ' * indent}scale: {rendered}\n"), []

    key, value = fields["scale"]
    if value.start_mark.index < key.start_mark.index:
        # PyYAML's composed node points to the definition, so locate the alias token.
        alias = next(
            token for token in yaml.scan(source)
            if isinstance(token, yaml.tokens.AliasToken)
            and key.end_mark.index <= token.start_mark.index < node.end_mark.index
        )
        return (alias.start_mark.index, alias.end_mark.index, rendered), []
    patch = _inline_field_patch(key, value, scale)
    aliases = (
        _external_yaml_alias_patches(source, patch[0], patch[1])
        if source[value.start_mark.index] == "&" else []
    )
    return patch, aliases


def _pose_values(values: object, context: str) -> tuple[float, ...]:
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
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) for value in values
        )
        or not math.isclose(
            math.sqrt(sum(value * value for value in values[3:])),
            1.0, rel_tol=0.0, abs_tol=1e-4,
        )
    ):
        raise ValueError(f"{context} requires a finite XYZ+XYZW pose[7]")
    return tuple(float(value) for value in values)


def _box_vector(
    values: object, context: str, *, positive: bool = False
) -> tuple[float, float, float]:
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
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) for value in values
        )
    ):
        raise ValueError(f"{context} must contain three finite numbers")
    if positive and any(value <= 0 for value in values):
        raise ValueError(f"{context} values must be positive")
    return tuple(float(value) for value in values)


def _liquid_radius(
    value: object, context: str, size: tuple[float, float, float]
) -> float | None:
    """Validate an optional circular XY mask contained by its fill box."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{context} must be a finite positive number or null")
    if value <= 0 or value > min(size[0], size[1]) / 2:
        raise ValueError(f"{context} must fit inside the fill box")
    return float(value)


def _inline_group(entry: dict) -> _FlowMap:
    """Return one layout group entry rendered as a single inline mapping.

    Args:
        entry: Group entry carrying ``count``, ``center`` and ``size``.

    Returns:
        The entry as a flow-style mapping with flow-style vectors.
    """
    return _FlowMap(
        count=entry["count"],
        center=_FlowList(entry["center"]),
        size=_FlowList(entry["size"]),
    )


class _FlowList(list):
    """YAML sequence rendered in flow style."""


class _FlowMap(dict):
    """YAML mapping rendered in flow style."""


class _Dumper(yaml.SafeDumper):
    """Task-config dumper preserving compact numeric sequences."""


def _represent_flow_list(dumper: _Dumper, value: _FlowList) -> Node:
    node = dumper.represent_sequence("tag:yaml.org,2002:seq", value)
    node.flow_style = True
    return node


def _represent_flow_map(dumper: _Dumper, value: _FlowMap) -> Node:
    node = dumper.represent_mapping("tag:yaml.org,2002:map", value)
    node.flow_style = True
    return node


_Dumper.add_representer(_FlowList, _represent_flow_list)
_Dumper.add_representer(_FlowMap, _represent_flow_map)


def _pose_flow(pose: Pose) -> _FlowList:
    return _FlowList(round(float(value), 7) for value in pose.values)


def _mapping_nodes(node: MappingNode) -> dict[str, tuple[ScalarNode, Node]]:
    result = {}
    for key, value in node.value:
        if not isinstance(key, ScalarNode):
            raise ValueError("Expected a scalar YAML mapping key")
        result[key.value] = (key, value)
    return result


def _dump_yaml_value(value: object, indent: int) -> str:
    rendered = yaml.dump(
        value,
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
        indent=2,
    )
    prefix = " " * indent
    return "".join(
        f"{prefix}{line}" if line.strip() else line for line in rendered.splitlines(True)
    )


def _dump_inline(value: object) -> str:
    return yaml.dump(
        value,
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
    ).strip()


def _atomic_write_text(path: Path, text: str) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    payload = text.encode("utf-8")
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    with tempfile.NamedTemporaryFile(
        "wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    try:
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["Layout"]
