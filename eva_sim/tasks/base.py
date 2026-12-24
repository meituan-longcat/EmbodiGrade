"""Shared task construction, scene setup, reset, and runtime interfaces."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import (
    ArticulationCfg,
    AssetBaseCfg,
    DeformableObjectCfg,
    RigidObjectCfg,
    RigidObjectCollectionCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensorCfg
from isaaclab.sim import SimulationContext
from isaaclab.sim.schemas import modify_collision_properties
from isaaclab.sim.utils import bind_physics_material, get_current_stage
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from eva_sim.content import OBJECTS, ROBOTS, Arm, CameraConfig, ObjectAsset, Robot
from eva_sim.content.geometry import asset_local_bounds as _asset_local_bounds

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene

    from eva_sim.tasks.layout import Layout
    from eva_sim.tasks.library.task_terms import TaskTerm


def parse_joint_limits(value: object) -> tuple[tuple[str, tuple[float, float]], ...]:
    """Parse named finite limits in metres or radians; equal bounds request a lock."""
    if not isinstance(value, dict):
        raise ValueError("joint_limits must be a mapping")
    result = []
    for name, bounds in value.items():
        if (
            not isinstance(name, str) or not name
            or not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in bounds
            )
            or bounds[0] > bounds[1]
        ):
            raise ValueError(f"Invalid joint_limits entry {name!r}: expected [lower, upper]")
        result.append((name, (float(bounds[0]), float(bounds[1]))))
    return tuple(result)


def _joint_frame(joint: UsdPhysics.Joint, side: int) -> Gf.Matrix4d:
    position = joint.GetLocalPos0Attr().Get() if side == 0 else joint.GetLocalPos1Attr().Get()
    rotation = joint.GetLocalRot0Attr().Get() if side == 0 else joint.GetLocalRot1Attr().Get()
    return Gf.Matrix4d().SetRotate(Gf.Quatd(rotation)).SetTranslateOnly(Gf.Vec3d(position))


def apply_joint_limits(root: Usd.Prim, limits: tuple[tuple[str, tuple[float, float]], ...]) -> None:
    """Override an instance's USD before physics starts; equal limits become fixed joints.

    Locked joints retain their authored names and bodies but have no runtime DOF.
    Only the scene layer is changed, never the referenced asset layer.
    """
    if not limits:
        return
    stage = root.GetStage()
    joints = {
        prim.GetName(): UsdPhysics.Joint(prim)
        for prim in Usd.PrimRange(root)
        if prim.IsA(UsdPhysics.Joint)
    }
    children = {}
    for joint in joints.values():
        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if parent and child and joint.GetJointEnabledAttr().Get():
            children.setdefault(parent[0], []).append(child[0])
    for name, (lower, upper) in limits:
        joint = joints[name]
        prim = joint.GetPrim()
        prismatic = prim.IsA(UsdPhysics.PrismaticJoint)
        scalar = UsdPhysics.PrismaticJoint(prim) if prismatic else UsdPhysics.RevoluteJoint(prim)
        if lower != upper:
            factor = 1.0 if prismatic else 180.0 / math.pi
            scalar.GetLowerLimitAttr().Set(lower * factor)
            scalar.GetUpperLimitAttr().Set(upper * factor)
            continue

        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if len(parent) != 1 or len(child) != 1:
            raise ValueError(f"Locked joint {name!r} must connect two rigid bodies")
        axis = Gf.Vec3d.Axis("XYZ".index(scalar.GetAxisAttr().Get()))
        motion = Gf.Matrix4d(1.0)
        if prismatic:
            motion.SetTranslate(axis * lower)
        else:
            motion.SetRotate(Gf.Rotation(axis, math.degrees(lower)))
        frame = motion * _joint_frame(joint, 0)
        cache = UsdGeom.XformCache()
        parent_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent[0]))
        child_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child[0]))
        desired = _joint_frame(joint, 1).GetInverse() * frame * parent_world
        delta = child_world.GetInverse() * desired
        descendants = [child[0]]
        for path in descendants:
            for descendant in children.get(path, ()):
                if descendant in descendants:
                    raise ValueError(f"Locked joint {name!r} requires an acyclic link tree")
                descendants.append(descendant)
        world_poses = {
            path: cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) * delta
            for path in descendants
        }
        for path in sorted(descendants, key=lambda p: p.pathElementCount):
            body = stage.GetPrimAtPath(path)
            cache.Clear()
            parent_pose = cache.GetLocalToWorldTransform(body.GetParent())
            UsdGeom.Xformable(body).MakeMatrixXform().Set(
                world_poses[path] * parent_pose.GetInverse()
            )
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(frame.ExtractTranslation()))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(frame.ExtractRotationQuat()))
        for schema in tuple(prim.GetAppliedSchemas()):
            if schema.startswith("PhysicsDriveAPI:"):
                prim.RemoveAPI(UsdPhysics.DriveAPI, schema.split(":", 1)[1])
        prim.SetTypeName("PhysicsFixedJoint")


def arm_prim_path(env_prim_path: str, arm_name: str) -> str:
    """Spawned arm prim path for one arm instance under an environment prim."""
    return f"{env_prim_path}/RobotRig/{arm_name}"


def _deinstance(prim: Usd.Prim) -> None:
    """Make a spawned subtree editable by removing instanceability."""
    if prim.IsInstance():
        prim.SetInstanceable(False)
    for child in prim.GetChildren():
        _deinstance(child)


def _finger_colliders(arm_prim_path: str, arm: Arm) -> list[Sdf.Path]:
    """Collider prims of both gripper fingers, de-instanced so they can be authored."""
    stage = get_current_stage()
    root = stage.GetPrimAtPath(arm_prim_path)
    if not root.IsValid():
        raise ValueError(f"Arm prim {arm_prim_path!r} does not exist on the stage")
    _deinstance(root)
    colliders = []
    for relative in arm.finger_prim_paths:
        finger = stage.GetPrimAtPath(f"{arm_prim_path}/{relative}")
        if not finger.IsValid():
            raise ValueError(f"Finger prim {relative!r} is missing under {arm_prim_path!r}")
        colliders.extend(
            prim.GetPath() for prim in Usd.PrimRange(finger) if prim.HasAPI(UsdPhysics.CollisionAPI)
        )
    if not colliders:
        raise ValueError(f"Finger prims under {arm_prim_path!r} hold no collider")
    return colliders


def apply_arm_contact(arm_prim_path: str, arm: Arm) -> None:
    """Author an arm's gripper friction and contact settings on its finger colliders.

    The spawn-time schema writers skip instanceable prims, which silently leaves a gripper
    whose asset keeps its geometry in instance prototypes on the material its authoring tool
    exported. Instanceability is removed first so the settings reach the pads; nothing else
    on the arm is touched, since its own colliders carry no contact material to replace.

    Args:
        arm_prim_path: Spawned arm prim path on the current stage.
        arm: Arm model supplying the material and contact fields.
    """
    colliders = _finger_colliders(arm_prim_path, arm)
    if arm.torsional_patch_radius is not None or arm.min_torsional_patch_radius is not None:
        collision_cfg = sim_utils.CollisionPropertiesCfg(
            torsional_patch_radius=arm.torsional_patch_radius,
            min_torsional_patch_radius=arm.min_torsional_patch_radius,
        )
        for path in colliders:
            modify_collision_properties(str(path), collision_cfg)
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=arm.static_friction,
        dynamic_friction=arm.dynamic_friction,
        restitution=arm.restitution,
        friction_combine_mode=arm.friction_combine_mode,
        compliant_contact_stiffness=arm.compliant_contact_stiffness,
        compliant_contact_damping=arm.compliant_contact_damping,
    )
    material_path = f"{arm_prim_path}/material"
    material_cfg.func(material_path, material_cfg)
    for path in colliders:
        bind_physics_material(str(path), material_path)


def filter_arm_table_collision(
    arm_prim_path: str, arm: Arm, env_prim_path: str, surfaces: Sequence[SceneObject]
) -> None:
    """Remove finger-table contact while preserving contacts with grasped objects.

    Pinching a flat object off a table needs the pads to slide along the tabletop, but a
    contact pair there turns the downward press into friction that jams the wrist.

    Args:
        arm_prim_path: Spawned arm prim path on the current stage.
        arm: Arm model whose fingers are filtered.
        env_prim_path: Environment prim path holding the surface instances.
        surfaces: Infrastructure objects, among which table assets are filtered.
    """
    stage = get_current_stage()
    finger_paths = _finger_colliders(arm_prim_path, arm)
    for obj in surfaces:
        if obj.asset_id not in ("simple_table", "simple_table_px_grid"):
            continue
        root = stage.GetPrimAtPath(f"{env_prim_path}/{obj.instance_id}")
        if not root.IsValid():
            raise ValueError(f"Table prim {obj.instance_id!r} is missing under {env_prim_path!r}")
        _deinstance(root)
        table_paths = (
            prim.GetPath()
            for prim in Usd.PrimRange(root)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        )
        for table_path in table_paths:
            table_prim = stage.GetPrimAtPath(table_path)
            table_pairs = UsdPhysics.FilteredPairsAPI.Apply(table_prim).CreateFilteredPairsRel()
            for finger_path in finger_paths:
                finger_prim = stage.GetPrimAtPath(finger_path)
                finger_pairs = UsdPhysics.FilteredPairsAPI.Apply(
                    finger_prim
                ).CreateFilteredPairsRel()
                finger_pairs.AddTarget(table_path)
                table_pairs.AddTarget(finger_path)


@dataclass(frozen=True, init=False)
class Pose:
    """Pose in the +X-forward, +Y-left, +Z-up world and XYZ+XYZW order.

    Args:
        values: Seven floats containing XYZ position and XYZW quaternion.
    """

    values: tuple[float, float, float, float, float, float, float]

    def __init__(self, values: Sequence[float]) -> None:
        object.__setattr__(self, "values", tuple(float(value) for value in values))

    @property
    def position(self) -> tuple[float, float, float]:
        """XYZ position in meters."""
        return self.values[:3]

    @property
    def quaternion_xyzw(self) -> tuple[float, float, float, float]:
        """Quaternion in IsaacLab XYZW order."""
        return self.values[3:]


@dataclass(frozen=True)
class SceneObject:
    """One registered physical asset instance placed in a scene.

    Args:
        instance_id: Scene-local entity identifier.
        asset_id: Object identifier resolved through ``eva_sim.content``.
        pose: Layout-variant pose, or None while the scene is only a registration.
        fixed: Whether the object is kinematic.
        asset_path: Concrete USD path, or None to resolve through the object registry.
        joint_positions: Named absolute joint positions overriding asset defaults.
        joint_limits: Per-instance bounds in metres/radians; equal bounds lock a joint.
        scale: Optional per-instance USD scale overriding the registered asset scale.
        collision: False disables all colliders; True preserves their authored enabled states.
        visible: Whether this instance is visible in rendering.
        material_color: Optional diffuse color override.
        material_roughness: Optional visual roughness override.
        static_friction: Optional contact static friction override.
        dynamic_friction: Optional contact dynamic friction override.
        behavior_params: Instance-specific inputs for the asset's runtime behavior.
        nodal_positions_w: Recorded deformable nodes in world coordinates at reset.
    """

    instance_id: str
    asset_id: str
    pose: Pose | None = None
    fixed: bool = False
    asset_path: Path | None = None
    joint_positions: tuple[tuple[str, float], ...] = ()
    joint_limits: tuple[tuple[str, tuple[float, float]], ...] = ()
    scale: tuple[float, float, float] | None = None
    collision: bool = True
    visible: bool = True
    material_color: tuple[float, float, float] | None = None
    material_roughness: float | None = None
    static_friction: float | None = None
    dynamic_friction: float | None = None
    behavior_params: dict = field(default_factory=dict)
    nodal_positions_w: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.visible and self.asset_id in {"simple_table", "simple_table_px_grid"}:
            raise ValueError(
                f"Debug table {self.instance_id!r} ({self.asset_id}) must use visible: false; "
                "basic actions use the living-room wooden table, and composite tasks "
                "use their own workbenches."
            )
        asset = OBJECTS.get(self.asset_id)
        if self.nodal_positions_w and asset.load_type != "deformable":
            raise ValueError(f"Only deformable instance {self.instance_id!r} takes node positions")
        if asset.load_type == "deformable" and (
            self.fixed
            or not self.collision
            or self.material_color is not None
            or self.material_roughness is not None
            or self.static_friction is not None
            or self.dynamic_friction is not None
        ):
            raise ValueError(
                f"Deformable instance {self.instance_id!r} requires dynamic collision and "
                "authored USD materials; fixed and material overrides are unsupported"
            )
        if self.joint_positions:
            if asset.load_type != "articulation":
                raise ValueError(f"Rigid object {self.instance_id!r} cannot define joint_positions")
            names = [name for name, _ in self.joint_positions]
            unknown = set(names) - set(articulation_joint_names(self.asset_id, self.asset_path))
            if unknown:
                raise ValueError(f"Unknown joint names on {self.instance_id!r}: {sorted(unknown)}")
            if len(names) != len(set(names)) or any(
                not isinstance(name, str) or not name or not math.isfinite(value)
                for name, value in self.joint_positions
            ):
                raise ValueError(f"Invalid joint_positions for {self.instance_id!r}")
        if self.joint_limits:
            if asset.load_type != "articulation":
                raise ValueError(f"Rigid object {self.instance_id!r} cannot define joint_limits")
            limits = parse_joint_limits(dict(self.joint_limits))
            if len(limits) != len(self.joint_limits):
                raise ValueError(f"Duplicate joint_limits on {self.instance_id!r}")
            unknown = set(dict(limits)) - set(
                articulation_joint_names(self.asset_id, self.asset_path)
            )
            if unknown:
                raise ValueError(f"Unknown joint names on {self.instance_id!r}: {sorted(unknown)}")
            positions = {**dict(asset.joint_pos), **dict(self.joint_positions)}
            for name, (lower, upper) in limits:
                position = positions.get(name, 0.0)
                if not lower <= position <= upper:
                    raise ValueError(
                        f"{self.instance_id}.{name} initial position {position} "
                        f"is outside joint_limits [{lower}, {upper}]"
                    )

    @property
    def locked_joint_positions(self) -> dict[str, float]:
        """Authored positions of fixed joints, which have no simulated DOF."""
        return {name: lower for name, (lower, upper) in self.joint_limits if lower == upper}


@dataclass(frozen=True)
class SceneObjectGroup:
    """Repeated rigid asset instances registered in a scene.

    A scene only registers the group and the object whose frame anchors it; the
    selected layout variant supplies how many members exist and which box they
    fill.

    Args:
        instance_id: Scene-local collection identifier.
        asset_id: Registered rigid asset instantiated by every member.
        reference: Scene object whose pose defines the box coordinate frame.
        member_poses: Recorded world poses for replay, or empty for generated placement.
        count: Member count of the selected layout, or None before selection.
        center: Box center XYZ in the reference frame, or None before selection.
        size: Positive box dimensions XYZ in meters, or None before selection.
        packing: Grid placement, or close packing for spherical assets.
    """

    instance_id: str
    asset_id: str
    reference: str
    member_poses: tuple[Pose, ...] = ()
    count: int | None = None
    center: tuple[float, float, float] | None = None
    size: tuple[float, float, float] | None = None
    packing: Literal["grid", "sphere_close_packed"] = "grid"
    asset_path: Path | None = None

    @property
    def member_ids(self) -> tuple[str, ...]:
        """Return stable scene-local member identifiers."""
        return tuple(f"{self.instance_id}_{index:03d}" for index in range(self.count))


@dataclass(frozen=True)
class LiquidRegion:
    """One local-frame fill box contributing particles to a liquid system."""

    reference: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    radius: float | None = None


@dataclass(frozen=True)
class SceneLiquid:
    """PBD liquid seeded in one or more boxes in scene-object frames.

    References anchor initial placement only; particles subsequently move in
    world coordinates. All regions belong to one particle system and retain
    deterministic primary-then-additional ordering. Spacing is in metres and
    density in kg/m³. Each liquid has its own particle system and does not mix
    with other liquid systems.
    """

    instance_id: str
    reference: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    particle_spacing: float = 0.006
    density: float = 1000.0
    viscosity: float = 0.01
    surface_tension: float = 0.0
    cohesion: float = 0.0
    color: tuple[float, float, float] = (0.1, 0.4, 0.8)
    isosurface: bool = True
    initial_settle_steps: int = 0
    radius: float | None = None
    additional_regions: tuple[LiquidRegion, ...] = ()


def _liquid_region_positions(
    scene: Scene, region: LiquidRegion, particle_spacing: float
) -> np.ndarray:
    """Sample one local-frame fill box as world XYZ particle positions."""
    counts = np.floor(np.asarray(region.size) / particle_spacing + 1e-6).astype(int)
    axes = [
        (np.arange(count) - (count - 1) / 2) * particle_spacing + center
        for count, center in zip(counts, region.center, strict=True)
    ]
    local = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if region.radius is not None:
        offset = local[:, :2] - np.asarray(region.center[:2])
        local = local[np.sum(offset * offset, axis=1) <= region.radius**2 + 1e-12]
    pose = scene.entity(region.reference).pose
    x, y, z, w = pose.quaternion_xyzw
    rotation = np.asarray(Gf.Matrix3d(Gf.Quatd(w, Gf.Vec3d(x, y, z))))
    return np.asarray(local @ rotation + pose.position, dtype=np.float32)


def liquid_particle_positions(scene: Scene, liquid: SceneLiquid) -> np.ndarray:
    """Sample all fill boxes, returning deterministic world XYZ positions."""
    regions = (
        LiquidRegion(liquid.reference, liquid.center, liquid.size, liquid.radius),
        *liquid.additional_regions,
    )
    positions = [
        _liquid_region_positions(scene, region, liquid.particle_spacing)
        for region in regions
    ]
    return np.concatenate(positions, axis=0)


@dataclass(frozen=True)
class ThirdPersonCameraConfig:
    """Optional camera used only by scene-rendering tools.

    Args:
        position: Camera eye position in world coordinates.
        target: Camera look-at target in world coordinates.
        focal_length: Pinhole focal length in millimeters.
        horizontal_aperture: Horizontal aperture in millimeters.
        focus_distance: Distance from the camera to the sharp focus plane in meters.
        f_stop: Lens f-stop; zero disables depth of field.
    """

    position: tuple[float, float, float]
    target: tuple[float, float, float]
    focal_length: float = 24.0
    horizontal_aperture: float = 32.0
    focus_distance: float = 400.0
    f_stop: float = 0.0


@dataclass(frozen=True)
class ResolvedLayout:
    """Physical state resolved for one configured layout variant.

    Args:
        object_poses: World poses in the scene object's order.
        object_groups: Group definitions carrying their resolved member poses.
        liquids: Liquid definitions carrying this variant's initial fill boxes.
        joint_positions: Recorded articulation positions keyed by scene object ID.
        nodal_positions_w: Recorded deformable nodes keyed by scene object ID.
        recorded_initial_state: Whether reset restores an already settled recording.
        uid: Stable layout identifier shared with the taskset data index.
    """

    object_poses: tuple[Pose, ...]
    object_groups: tuple[SceneObjectGroup, ...]
    liquids: tuple[SceneLiquid, ...] = ()
    joint_positions: dict[str, tuple[tuple[str, float], ...]] = field(default_factory=dict)
    nodal_positions_w: dict[str, tuple[tuple[float, float, float], ...]] = field(
        default_factory=dict
    )
    recorded_initial_state: bool = False
    uid: str | None = None


@dataclass(frozen=True)
class RobotConfig:
    """One task's registered arm embodiment and optional base asset."""

    arm: str
    base: str | None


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
        robot_base: Shared robot rig base pose (XYZW), or None for the world origin.
        robot_config: Registered arm embodiment and base asset, or None to use the CLI default.
        prompt: Baked instruction for this scene, or None to fall back to the class prompt.
        layouts: Configured layout variants in file order, at least one.
        selected_layout_index: Cached layout frozen before physics construction, if any.
        max_episode_steps: Resolved task control-step limit; zero disables the limit.
        physics_freq: Minimum simulation frequency required by the authored scene.
        recorded_initial_state: Whether reset preserves an already settled recording.
        visual_cue: Language marker settings for this task item.
    """

    scene_id: str
    task_id: str
    objects: tuple[SceneObject, ...]
    success: dict
    environment: dict
    environment_objects: tuple[SceneObject, ...] = ()
    object_groups: tuple[SceneObjectGroup, ...] = ()
    liquids: tuple[SceneLiquid, ...] = ()
    robot_base: Pose | None = None
    prompt: str | None = None
    layouts: tuple[ResolvedLayout, ...] = ()
    selected_layout_index: int | None = None
    max_episode_steps: int = 0
    physics_freq: float = 0.0
    recorded_initial_state: bool = False
    robot_config: RobotConfig | None = None
    visual_cue: dict | None = None

    @property
    def has_step_visual_cue(self) -> bool:
        return self.visual_cue is not None and self.visual_cue["delivery"] in (
            "current_step",
            "every_frame",
        )

    @property
    def entities(self) -> tuple[SceneObject, ...]:
        """Return all physical entities, including environment assets."""
        return self.environment_objects + self.objects

    @property
    def requires_gpu_physics(self) -> bool:
        """Whether this scene contains liquids or registered deformable assets."""
        return bool(self.liquids) or any(
            OBJECTS.get(obj.asset_id).load_type == "deformable"
            for obj in (*self.entities, *self.object_groups)
        )

    @property
    def entity_ids(self) -> frozenset[str]:
        """Return all physical entity instance IDs."""
        return frozenset(obj.instance_id for obj in self.entities)

    def entity(self, instance_id: str) -> SceneObject:
        """Resolve one physical entity by its scene-local instance ID."""
        for obj in self.entities:
            if obj.instance_id == instance_id:
                return obj
        raise KeyError(f"Unknown scene entity {instance_id!r}")

    def select_layout(self, layout_index: int) -> Scene:
        """Freeze one configured layout variant before constructing its physics scene.

        Args:
            layout_index: Ordinal index into the configured layout variants.

        Returns:
            Scene carrying that variant's object poses and group definitions.
        """
        layout = self.layouts[layout_index]
        return replace(
            self,
            objects=tuple(
                replace(
                    obj,
                    pose=pose,
                    joint_positions=layout.joint_positions.get(
                        obj.instance_id, obj.joint_positions
                    ),
                    nodal_positions_w=layout.nodal_positions_w.get(
                        obj.instance_id, obj.nodal_positions_w
                    ),
                )
                for obj, pose in zip(self.objects, layout.object_poses, strict=True)
            ),
            object_groups=layout.object_groups,
            liquids=layout.liquids,
            selected_layout_index=layout_index,
            recorded_initial_state=layout.recorded_initial_state,
        )


@dataclass(frozen=True)
class Task:
    """An ordered collection of configured manipulation scenes.

    Args:
        name: Config name used by the CLI and Gym IDs.
        scenes: Ordered task scenes.
        max_episode_steps: Config-wide default control-step limit for task evaluation.
        control_hz: Policy control frequency in Hz.
    """

    name: str
    scenes: tuple[Scene, ...]
    max_episode_steps: int
    control_hz: float

    def __post_init__(self) -> None:
        for scene in self.scenes:
            for obj in scene.entities:
                OBJECTS.get(obj.asset_id)
            for group in scene.object_groups:
                asset = OBJECTS.get(group.asset_id)
                if asset.load_type != "rigid":
                    raise ValueError(
                        f"Object group {group.instance_id!r} requires a rigid asset, "
                        f"got {asset.load_type!r}"
                    )


@cache
def articulation_joint_names(asset_id: str, asset_path: Path | None = None) -> tuple[str, ...]:
    """Read scalar articulation joint names without starting simulation.

    Args:
        asset_id: Registered articulation asset ID.
        asset_path: Optional concrete USD path used by recorded scenes.

    Returns:
        Names of authored revolute and prismatic joints.
    """
    asset = OBJECTS.get(asset_id)
    stage = Usd.Stage.Open(str(asset_path or asset.usd_path))
    return tuple(
        prim.GetName() for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint)
    )


@cache
def articulation_joint_bounds(
    asset_id: str, asset_path: Path | None = None
) -> tuple[tuple[str, tuple[float, float]], ...]:
    """Read authored articulation limits in metres or radians."""
    asset = OBJECTS.get(asset_id)
    stage = Usd.Stage.Open(str(asset_path or asset.usd_path))
    bounds = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.PrismaticJoint):
            joint = UsdPhysics.PrismaticJoint(prim)
            scale = 1.0
        elif prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            scale = math.pi / 180.0
        else:
            continue
        lower = joint.GetLowerLimitAttr().Get()
        upper = joint.GetUpperLimitAttr().Get()
        if lower is not None and upper is not None and lower <= upper:
            bounds.append((prim.GetName(), (lower * scale, upper * scale)))
    return tuple(bounds)


def snap_joint_positions(
    positions: dict[str, float], bounds: dict[str, tuple[float, float]]
) -> dict[str, float]:
    """Snap only numerical drift just outside an authored joint limit."""
    tolerance = 1e-6
    snapped = {}
    for name, position in positions.items():
        if name in bounds:
            lower, upper = bounds[name]
            if lower - tolerance <= position < lower:
                position = lower
            elif upper < position <= upper + tolerance:
                position = upper
        snapped[name] = position
    return snapped


@cache
def _asset_rigid_body_paths(asset_id: str, asset_path: Path | None) -> tuple[str, ...]:
    asset = OBJECTS.get(asset_id)
    stage = Usd.Stage.Open(str(asset_path or asset.usd_path))
    root = stage.GetDefaultPrim().GetPath()
    return tuple(
        str(prim.GetPath().MakeRelativePath(root)) for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )


def _instance_rigid_body_paths(root_path: str, obj: SceneObject) -> tuple[str, ...]:
    return tuple(
        root_path if relative_path == "." else f"{root_path}/{relative_path}"
        for relative_path in _asset_rigid_body_paths(obj.asset_id, obj.asset_path)
    )


def _sphere_group_positions(
    group: SceneObjectGroup, diameter: float
) -> list[tuple[float, float, float]]:
    """Pack spheres in alternating hexagonal layers inside the spawn box."""
    distance = diameter * 1.02
    pitch = (distance, distance * math.sqrt(3) / 2, distance * math.sqrt(2 / 3))
    half_span = tuple((size - diameter) * 0.5 for size in group.size)
    counts = tuple(
        math.floor(2 * half / step) + 1 for half, step in zip(half_span, pitch, strict=True)
    )
    layers = []
    for z_index in range(counts[2]):
        layer = []
        for y_index in range(counts[1]):
            y = -half_span[1] + y_index * pitch[1] + (z_index % 2) * pitch[1] / 3
            for x_index in range(counts[0]):
                x = -half_span[0] + (x_index + ((y_index + z_index) % 2) / 2) * pitch[0]
                if x <= half_span[0] and y <= half_span[1]:
                    layer.append((x, y, -half_span[2] + z_index * pitch[2]))
        layers.append(layer)
    positions = [position for layer in layers for position in layer]
    if len(positions) < group.count:
        raise ValueError(
            f"Object group {group.instance_id!r} spawn box fits {len(positions)} spheres, "
            f"but count is {group.count}"
        )
    xy_center = tuple(
        (min(p[axis] for p in positions) + max(p[axis] for p in positions)) / 2
        for axis in range(2)
    )
    # Fill the partial top layer from the center to avoid a one-sided pile.
    return [
        (
            x - xy_center[0] + group.center[0],
            y - xy_center[1] + group.center[1],
            z + group.center[2],
        )
        for layer in layers
        for x, y, z in sorted(
            layer, key=lambda p: (p[0] - xy_center[0]) ** 2 + (p[1] - xy_center[1]) ** 2
        )
    ][:group.count]


def _object_group_poses(
    group: SceneObjectGroup,
    reference_pose: Pose,
    device: str = "cpu",
) -> torch.Tensor:
    """Generate member poses from asset bounds and a local spawn box.

    Args:
        group: Registered group carrying the selected layout's count and box.
        reference_pose: Final world pose of the referenced scene object.
        device: Torch device for the returned pose tensor.

    Returns:
        World XYZ+XYZW member poses with shape ``[count, 7]``.
    """
    if group.member_poses:
        if len(group.member_poses) != group.count:
            raise ValueError(f"Object group {group.instance_id!r} has inconsistent member poses")
        return torch.tensor([pose.values for pose in group.member_poses], device=device)
    minimum, maximum = _asset_local_bounds(group.asset_id, group.asset_path)
    center = torch.tensor(
        [(low + high) * 0.5 for low, high in zip(minimum, maximum, strict=True)],
        dtype=torch.float32,
    )
    extent = tuple(high - low for low, high in zip(minimum, maximum, strict=True))
    if group.packing == "sphere_close_packed":
        positions = _sphere_group_positions(group, max(extent))
    else:
        xy_diameter = 2.0 * math.hypot(extent[0] * 0.5, extent[1] * 0.5)
        pitch = (xy_diameter * 1.1, xy_diameter * 1.1, extent[2] * 1.1)
        counts = tuple(
            math.floor(size / step) for size, step in zip(group.size, pitch, strict=True)
        )
        capacity = math.prod(counts)
        if capacity < group.count:
            raise ValueError(
                f"Object group {group.instance_id!r} spawn box fits {capacity} members, "
                f"but count is {group.count}"
            )

        # Lay the members out cell by cell from the bottom layer up, in x-then-y order.
        box_minimum = tuple(
            value - size * 0.5 for value, size in zip(group.center, group.size, strict=True)
        )
        positions = [
            (
                box_minimum[0] + (x_index + 0.5) * pitch[0],
                box_minimum[1] + (y_index + 0.5) * pitch[1],
                box_minimum[2] + (z_index + 0.5) * pitch[2],
            )
            for z_index in range(counts[2])
            for y_index in range(counts[1])
            for x_index in range(counts[0])
        ][: group.count]

    local_quaternion = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(group.count, 1)
    local_position = torch.tensor(positions, dtype=torch.float32) - center
    reference_position = torch.tensor(reference_pose.position, dtype=torch.float32).repeat(
        group.count, 1
    )
    reference_quaternion = torch.tensor(reference_pose.quaternion_xyzw, dtype=torch.float32).repeat(
        group.count, 1
    )
    world_position, world_quaternion = combine_frame_transforms(
        reference_position,
        reference_quaternion,
        local_position,
        local_quaternion,
    )
    return torch.cat((world_position, world_quaternion), dim=-1).to(device)


def _rigid_cuboid(
    prim_path: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    color: tuple[float, float, float],
    *,
    collision: bool,
    roughness: float = 0.5,
    static_friction: float | None = None,
    dynamic_friction: float | None = None,
) -> AssetBaseCfg:
    if (static_friction is None) != (dynamic_friction is None):
        raise ValueError("static_friction and dynamic_friction must be given together")
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=collision),
            physics_material=(
                sim_utils.RigidBodyMaterialCfg(
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                )
                if static_friction is not None
                else None
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                roughness=roughness,
            ),
            semantic_tags=[("class", "scene")],
        ),
    )


@sim_utils.clone
def _spawn_xform(
    prim_path: str,
    _cfg: sim_utils.SpawnerCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **_kwargs,
):
    return sim_utils.create_prim(
        prim_path,
        prim_type="Xform",
        translation=translation,
        orientation=orientation,
    )


@sim_utils.clone
def _spawn_joint_limited_usd(prim_path, cfg, translation=None, orientation=None):
    """Apply instance joint overrides before cloning and physics initialization."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation)
    apply_joint_limits(prim, cfg.joint_limits)
    return prim


@configclass
class _JointLimitedUsdCfg(sim_utils.UsdFileCfg):
    """USD spawn settings with scalar joint limits in runtime units."""

    func = _spawn_joint_limited_usd
    joint_limits: tuple[tuple[str, tuple[float, float]], ...] = ()


class RgbCamera(Camera):
    """Copy single-view CPU RGB buffers without running a tiled-image pixel kernel."""

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        if self._device != "cpu":
            super()._update_buffers_impl(env_mask)
            return
        if not self._env_mask_has_any(env_mask):
            return
        # Task catalogs import this module before Kit initializes the RTX helper.
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import (
            ensure_isaac_rtx_render_update,
        )

        if self.cfg.update_latest_camera_pose:
            self._update_poses(env_mask=env_mask, frame_op=1)
        else:
            self._update_camera_state(env_mask=env_mask, frame_op=1)

        sim = SimulationContext.instance()
        sim.render_context.update_transforms(sim.get_physics_step_count())
        ensure_isaac_rtx_render_update()
        # EmbodiGrade cameras have one view. Replicator's RGBA buffer already has the
        # destination layout; the RGB output is a view into the same storage.
        np.copyto(
            self._data.output["rgba"].torch.numpy()[0],
            self._render_data.annotators["rgba"].get_data(),
        )
        self._renderer.read_output(self._render_data, self._data)


class SceneBuilder:
    """Build a single-environment Isaac scene for one robot and object set.

    Args:
        robot: Registered robot embodiment.
        camera_width: Shared RGB width override, or None for per-camera defaults.
        camera_height: Shared RGB height override, or None for per-camera defaults.
        robot_base: Optional shared robot rig base pose (XYZW).
        studio_rendering: Deprecated compatibility flag; environment comes from YAML.
        environment: Required task environment configuration.
        third_person_camera: Whether to add the external whole-scene camera.
        third_person_config: Scene-render-only third-person camera settings.
        camera_observations: Whether to create RGB camera sensors.
        activate_robot_contact_sensors: Whether robot rigid bodies report contacts.
        contact_sensor_object_ids: Scene object IDs that need contact reporting.
        sensor_requirements: Logical contact sensors declared by the task evaluator.
    """

    @staticmethod
    def spawn_liquids(stage: Usd.Stage, scene: Scene, physics_prim_path: str) -> None:
        """Author world-space particles before the simulation initializes PhysX."""
        # Kit exposes this extension only after AppLauncher; catalogs also import this module.
        from omni.physx.scripts import particleUtils, physicsUtils

        for liquid in scene.liquids:
            path = f"/World/envs/env_0/{liquid.instance_id}"
            system_path = Sdf.Path(f"{path}_system")
            spacing = liquid.particle_spacing
            radius = spacing / 2
            contact_offset = radius / 0.6
            system = particleUtils.add_physx_particle_system(
                stage, system_path, simulation_owner=physics_prim_path,
                particle_contact_offset=contact_offset * 1.01,
                contact_offset=contact_offset,
                rest_offset=radius, solid_rest_offset=radius, fluid_rest_offset=radius,
                solver_position_iterations=16, max_neighborhood=96,
                max_velocity=2.0, enable_ccd=True,
            )
            material_path = f"{path}_material"
            material = UsdShade.Material.Define(stage, material_path)
            particleUtils.add_pbd_particle_material(
                stage, material_path, viscosity=liquid.viscosity,
                surface_tension=liquid.surface_tension, cohesion=liquid.cohesion,
                friction=0.1, damping=0.0,
            )
            physicsUtils.add_physics_material_to_prim(stage, system.GetPrim(), material_path)
            shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*liquid.color)
            )
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.12)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(system.GetPrim()).Bind(material)
            points = liquid_particle_positions(scene, liquid)
            particleUtils.add_physx_particleset_pointinstancer(
                stage, Sdf.Path(path), Vt.Vec3fArray.FromNumpy(points),
                Vt.Vec3fArray.FromNumpy(np.zeros_like(points)), system_path,
                True, True, 0, particle_mass=liquid.density * spacing ** 3, density=0.0,
            )
            sphere = UsdGeom.Sphere.Get(stage, f"{path}/particlePrototype0")
            sphere.CreateRadiusAttr(radius)
            UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)
            if liquid.isosurface:
                particleUtils.add_physx_particle_isosurface(
                    stage, system_path, enabled=True, max_vertices=100000,
                    max_triangles=200000, max_subgrids=2048, grid_spacing=radius,
                    surface_distance=radius * 1.5, num_mesh_smoothing_passes=2,
                )
                UsdGeom.Imageable(sphere).MakeInvisible()

    @staticmethod
    def reset_object_joint_targets(scene, entity_name: str, asset: ObjectAsset) -> None:
        """Restore spring targets independently of initial joint positions.

        Args:
            scene: Initialized scene with articulation entities.
            entity_name: Instance whose targets are reset for all environments.
            asset: Registration defining joint groups and spring rest positions.
        """
        entity = scene[entity_name]
        zero_targets = torch.zeros_like(entity.data.default_joint_pos.torch)
        entity.set_joint_position_target_index(target=zero_targets)
        entity.set_joint_velocity_target_index(target=zero_targets)
        entity.set_joint_effort_target_index(target=zero_targets)
        for properties in asset.joint_properties:
            if properties.stiffness == 0 and properties.damping == 0:
                continue
            joint_ids = [
                entity.joint_names.index(name) for name in properties.joint_names
                if name in entity.joint_names
            ]
            if not joint_ids:
                continue
            target = torch.full_like(
                entity.data.default_joint_pos.torch[:, joint_ids], properties.target_position
            )
            entity.set_joint_position_target_index(target=target, joint_ids=joint_ids)

    def __init__(
        self,
        robot: Robot,
        camera_width: int | None,
        camera_height: int | None,
        robot_base: Pose | None = None,
        environment: dict | None = None,
        third_person_config: ThirdPersonCameraConfig | None = None,
        studio_rendering: bool = False,
        third_person_camera: bool = False,
        camera_observations: bool = True,
        activate_robot_contact_sensors: bool = False,
        contact_sensor_object_ids: frozenset[str] = frozenset(),
        sensor_requirements: tuple[object, ...] = (),
    ) -> None:
        self.robot = robot
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.robot_base = robot_base
        self.environment = environment
        self.third_person_config = third_person_config
        self.studio_rendering = studio_rendering
        self.third_person_camera = third_person_camera
        self.camera_observations = camera_observations
        self.activate_robot_contact_sensors = activate_robot_contact_sensors
        self.contact_sensor_object_ids = contact_sensor_object_ids
        self.sensor_requirements = sensor_requirements
        self.compound_contact_sensors = {}

    @staticmethod
    def _primitive_asset(name: str, config: dict) -> AssetBaseCfg:
        """Build a fixed primitive used by special infrastructure."""
        size = tuple(float(value) for value in config["size"])
        pose = tuple(float(value) for value in config["pose"])
        material = config["material"]
        color = tuple(float(value) for value in material["color"])
        asset = _rigid_cuboid(
            "{ENV_REGEX_NS}/" + name,
            size=size,
            pos=pose[:3],
            color=color,
            collision=bool(config["collision"]),
            roughness=float(material["roughness"]),
            static_friction=(
                None if "static_friction" not in material else float(material["static_friction"])
            ),
            dynamic_friction=(
                None if "dynamic_friction" not in material else float(material["dynamic_friction"])
            ),
        )
        asset.init_state.rot = pose[3:]
        asset.spawn.visible = bool(config.get("visible", True))
        return asset

    @staticmethod
    def _background_asset(environment: dict) -> AssetBaseCfg:
        root = Path(__file__).resolve().parents[2]
        config = environment["background"]
        usd_path = (root / Path(config["usd_path"]).expanduser()).resolve()
        if not usd_path.is_file():
            raise FileNotFoundError(f"Background USD not found: {usd_path}")
        stage = Usd.Stage.Open(str(usd_path))
        if not stage.GetDefaultPrim():
            raise ValueError(f"Background USD requires a default prim: {usd_path}")
        if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
            raise ValueError(f"Background USD must use metres and Z-up: {usd_path}")
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            unsupported_physics_schemas = [
                schema
                for schema in prim.GetAppliedSchemas()
                if schema.startswith(("Physics", "Physx"))
                and schema != "PhysicsCollisionAPI"
            ]
            if (
                prim.IsA(UsdGeom.Camera)
                or prim.IsA(UsdPhysics.Joint)
                or unsupported_physics_schemas
            ):
                raise ValueError(
                    "Background USD may contain only visuals and static collision: "
                    f"{usd_path}:{prim.GetPath()}"
                )
        pose = Pose(config["pose"])
        return AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Background",
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=pose.position,
                rot=pose.quaternion_xyzw,
            ),
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(usd_path),
                semantic_tags=[("class", "scene")],
                collision_props=(
                    sim_utils.CollisionPropertiesCfg(collision_enabled=False)
                    if config.get("collision") is False else None
                ),
            ),
        )

    @staticmethod
    def _environment_lights(cfg: InteractiveSceneCfg, lights: list[dict]) -> None:
        """Add ordered task-configured light instances to the scene."""
        for index, light in enumerate(lights):
            light_args = {"intensity": float(light["intensity"])}
            if "color" in light:
                light_args["color"] = tuple(float(value) for value in light["color"])
            if "temperature" in light:
                light_args["enable_color_temperature"] = True
                light_args["color_temperature"] = float(light["temperature"])
            if light["type"] == "dome":
                spawn = sim_utils.DomeLightCfg(
                    **light_args,
                    visible_in_primary_ray=False,
                )
            else:
                spawn = sim_utils.DiskLightCfg(
                    **light_args,
                    radius=float(light["radius"]),
                )
            pose = Pose(light["pose"])
            asset = AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Lights/{light['instance_id']}",
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=pose.position,
                    rot=pose.quaternion_xyzw,
                ),
                spawn=spawn,
            )
            setattr(cfg, f"environment_light_{index}", asset)

    @staticmethod
    def rigid_object_cfg(
        obj: SceneObject,
        *,
        activate_contact_sensors: bool = False,
    ) -> RigidObjectCfg | ArticulationCfg | DeformableObjectCfg:
        """Create the Isaac scene-entity config for one scene object.

        Args:
            obj: Scene-local instance, registered asset ID, initial pose, and fixed state.
            activate_contact_sensors: Whether this scene instance needs contact reporting.

        Returns:
            Scene asset spawning the registered physics USD.
        """
        asset = OBJECTS.get(obj.asset_id)
        asset_path = obj.asset_path or asset.usd_path
        x, y, z = obj.pose.position
        rotation = obj.pose.quaternion_xyzw
        spawn_type = _JointLimitedUsdCfg if obj.joint_limits else sim_utils.UsdFileCfg
        spawn = spawn_type(
            usd_path=str(asset_path),
            scale=obj.scale if obj.scale is not None else asset.scale,
            visible=obj.visible,
            activate_contact_sensors=activate_contact_sensors,
            semantic_tags=[
                ("class", obj.asset_id),
                ("instance", obj.instance_id),
            ],
        )
        if obj.joint_limits:
            spawn.joint_limits = obj.joint_limits
        if obj.material_color is not None or obj.material_roughness is not None:
            spawn.visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=obj.material_color or (0.72, 0.72, 0.73),
                roughness=(
                    obj.material_roughness
                    if obj.material_roughness is not None
                    else 0.5
                ),
            )
        if obj.static_friction is not None:
            spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
                static_friction=obj.static_friction,
                dynamic_friction=obj.dynamic_friction,
            )
        if asset.compliant_contact_material is not None:
            material = asset.compliant_contact_material
            spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
                static_friction=(
                    obj.static_friction
                    if obj.static_friction is not None
                    else material.static_friction
                ),
                dynamic_friction=(
                    obj.dynamic_friction
                    if obj.dynamic_friction is not None
                    else material.dynamic_friction
                ),
                restitution=material.restitution,
                compliant_contact_stiffness=material.stiffness,
                compliant_contact_damping=material.damping,
            )
        spawn.collision_props = sim_utils.CollisionPropertiesCfg(
            # A collision-enabled instance must not reactivate disabled visual/proxy meshes.
            collision_enabled=None if obj.collision else False,
            **(
                {
                    "contact_offset": asset.contact_offset,
                    "rest_offset": asset.rest_offset,
                }
                if asset.contact_offset is not None and asset.rest_offset is not None
                else {}
            ),
        )
        prim_path = f"{{ENV_REGEX_NS}}/{obj.instance_id}"
        pose = (x, y, z)
        if asset.load_type == "deformable":
            return DeformableObjectCfg(
                prim_path=prim_path,
                init_state=DeformableObjectCfg.InitialStateCfg(pos=pose, rot=rotation),
                spawn=spawn,
            )
        if asset.load_type == "articulation":
            return SceneBuilder._articulation_object_cfg(obj, asset, spawn)
        spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=obj.fixed,
            kinematic_enabled=obj.fixed,
            solver_position_iteration_count=(
                asset.solver_position_iteration_count
                if asset.solver_position_iteration_count is not None
                else 16
            ),
            solver_velocity_iteration_count=(
                asset.solver_velocity_iteration_count
                if asset.solver_velocity_iteration_count is not None
                else 1
            ),
            max_angular_velocity=asset.max_angular_velocity,
            max_linear_velocity=asset.max_linear_velocity,
            max_depenetration_velocity=asset.max_depenetration_velocity,
            max_contact_impulse=asset.max_contact_impulse,
            linear_damping=asset.linear_damping,
            angular_damping=asset.angular_damping,
            sleep_threshold=asset.sleep_threshold,
        )
        if asset.mass is not None:
            spawn.mass_props = sim_utils.MassPropertiesCfg(mass=asset.mass)
        return RigidObjectCfg(
            prim_path=prim_path,
            init_state=RigidObjectCfg.InitialStateCfg(pos=pose, rot=rotation),
            spawn=spawn,
        )

    @staticmethod
    def _articulation_object_cfg(
        obj: SceneObject, asset: ObjectAsset, spawn: sim_utils.UsdFileCfg
    ) -> ArticulationCfg:
        """Configure active joints and physics for one articulated scene object."""
        locked = obj.locked_joint_positions
        initial_positions = {
            name: value
            for name, value in {**dict(asset.joint_pos), **dict(obj.joint_positions)}.items()
            if name not in locked
        }
        initial_positions = snap_joint_positions(
            initial_positions,
            {
                **dict(articulation_joint_bounds(obj.asset_id, obj.asset_path)),
                **dict(obj.joint_limits),
            },
        )
        active_joints = set(
            articulation_joint_names(obj.asset_id, obj.asset_path)
        ) - locked.keys()
        joint_properties = tuple(
            replace(p, joint_names=tuple(name for name in p.joint_names if name not in locked))
            for p in asset.joint_properties if any(name not in locked for name in p.joint_names)
        )
        if any(p.stiffness > 0 or p.damping > 0 for p in joint_properties):
            # Passive USD joints may have no drive schema for runtime gains to activate.
            spawn.joint_drive_props = sim_utils.JointDrivePropertiesCfg(drive_type="force")
        if asset.mass is not None or asset.disable_gravity is not None:
            spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=(
                    asset.disable_gravity if asset.disable_gravity is not None else obj.fixed
                ),
                max_depenetration_velocity=5.0,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=3666.0,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=192,
                solver_velocity_iteration_count=1,
                max_contact_impulse=1e32,
            )
        if asset.mass is not None:
            spawn.mass_props = sim_utils.MassPropertiesCfg(mass=asset.mass)
        if asset.contact_offset is not None and asset.rest_offset is not None:
            spawn.collision_props = sim_utils.CollisionPropertiesCfg(
                collision_enabled=None if obj.collision else False,
                contact_offset=asset.contact_offset,
                rest_offset=asset.rest_offset,
            )
        spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=obj.fixed,
        )
        return ArticulationCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{obj.instance_id}",
            articulation_root_prim_path=(
                asset.articulation_root_prim_path if obj.asset_path is None else None
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=obj.pose.position,
                rot=obj.pose.quaternion_xyzw,
                joint_pos=initial_positions,
                joint_vel={".*": 0.0} if active_joints else {},
            ),
            spawn=spawn,
            actuators={
                properties.name: ImplicitActuatorCfg(
                    joint_names_expr=list(properties.joint_names),
                    stiffness=properties.stiffness,
                    damping=properties.damping,
                    effort_limit_sim=properties.effort_limit_sim,
                    friction=properties.static_friction,
                    dynamic_friction=properties.dynamic_friction,
                    viscous_friction=properties.viscous_friction,
                )
                for properties in joint_properties
            },
        )

    def articulation_cfg(self, arm_name: str, arm: Arm, prim_path: str) -> ArticulationCfg:
        """Build one articulation instance for this builder's robot.

        Args:
            arm_name: Robot-local arm instance name.
            arm: Reusable standalone arm model.
            prim_path: Isaac Lab scene prim path.

        Returns:
            Position-controlled articulation configuration.
        """
        pos, rot = self.robot.arm_mounts[arm_name]
        arm_width = len(arm.arm_joints)
        joint_pos = dict(zip(arm.arm_joints, arm.default_qpos[:arm_width], strict=True))
        if self.environment is not None:
            offsets = self.environment.get("robot_initial_joint_offsets", {}).get(
                arm_name, [0.0] * arm_width
            )
            for name, offset in zip(arm.arm_joints, offsets, strict=True):
                joint_pos[name] += offset
        gripper = arm.default_qpos[-1]
        finger = arm.gripper_closed + gripper * (arm.gripper_open - arm.gripper_closed)
        joint_pos.update({name: finger for name in arm.finger_joints})

        # Omitted unless configured: an unconditional CollisionPropertiesCfg also
        # rewrites collisionEnabled on every arm collider.
        collision_props = None
        if arm.torsional_patch_radius is not None or arm.min_torsional_patch_radius is not None:
            collision_props = sim_utils.CollisionPropertiesCfg(
                torsional_patch_radius=arm.torsional_patch_radius,
                min_torsional_patch_radius=arm.min_torsional_patch_radius,
            )
        robot_material = None
        if self.environment is not None and "robot_material" in self.environment:
            material = self.environment["robot_material"]
            robot_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=tuple(material["color"]),
                roughness=float(material["roughness"]),
                metallic=float(material["metallic"]),
            )
        robot_usd_path = arm.usd_path
        if self.environment is not None and "robot_usd_path" in self.environment:
            robot_usd_path = Path(self.environment["robot_usd_path"]).expanduser().resolve()

        return ArticulationCfg(
            prim_path=prim_path,
            articulation_root_prim_path=arm.articulation_root_prim_path,
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(robot_usd_path),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=arm.disable_gravity,
                    max_depenetration_velocity=arm.max_depenetration_velocity,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=arm.enabled_self_collisions,
                    solver_position_iteration_count=arm.solver_position_iteration_count,
                    solver_velocity_iteration_count=arm.solver_velocity_iteration_count,
                    fix_root_link=arm.fix_root_link,
                ),
                activate_contact_sensors=self.activate_robot_contact_sensors,
                collision_props=collision_props,
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=arm.static_friction,
                    dynamic_friction=arm.dynamic_friction,
                    restitution=arm.restitution,
                    friction_combine_mode=arm.friction_combine_mode,
                    compliant_contact_stiffness=arm.compliant_contact_stiffness,
                    compliant_contact_damping=arm.compliant_contact_damping,
                ),
                visual_material=robot_material,
                semantic_tags=[("class", "robot")],
            ),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=joint_pos, pos=pos, rot=rot),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=list(arm.arm_joints),
                    effort_limit_sim=arm.arm_effort_limit,
                    velocity_limit_sim=arm.arm_velocity_limit,
                    stiffness=arm.arm_stiffness,
                    damping=arm.arm_damping,
                    armature=arm.arm_armature,
                ),
                "gripper": ImplicitActuatorCfg(
                    joint_names_expr=list(arm.finger_joints),
                    effort_limit_sim=arm.gripper_effort_limit,
                    velocity_limit_sim=arm.gripper_velocity_limit,
                    stiffness=arm.gripper_stiffness,
                    damping=arm.gripper_damping,
                ),
            },
        )

    def _camera_spawn(
        self,
        camera: CameraConfig,
    ) -> sim_utils.PinholeCameraCfg:
        return sim_utils.PinholeCameraCfg(
            focal_length=camera.focal_length,
            horizontal_aperture=camera.horizontal_aperture,
            vertical_aperture=camera.vertical_aperture,
            focus_distance=camera.focus_distance,
            f_stop=camera.f_stop,
            clipping_range=camera.clipping_range,
        )

    def robot_cfg(self, cfg: InteractiveSceneCfg) -> None:
        """Attach the robot's arm articulations to one rig frame."""
        robot_base = self.robot_base or Pose((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        cfg.robot_rig = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/RobotRig",
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=robot_base.position,
                rot=robot_base.quaternion_xyzw,
            ),
            spawn=sim_utils.SpawnerCfg(func=_spawn_xform),
        )
        for arm_name, arm in self.robot.arms.items():
            setattr(
                cfg,
                arm_name,
                self.articulation_cfg(
                    arm_name,
                    arm,
                    arm_prim_path("{ENV_REGEX_NS}", arm_name),
                ),
            )

    def _camera_cfg(self, camera: CameraConfig) -> CameraCfg:
        if camera.parent_arm is None:
            mount_prim_path = "{ENV_REGEX_NS}/RobotRig"
        else:
            mount_prim_path = f"{{ENV_REGEX_NS}}/RobotRig/{camera.parent_arm}/{camera.mount_link}"
        width, height = (
            camera.resolution
            if self.camera_width is None
            else (self.camera_width, self.camera_height)
        )
        return CameraCfg(
            class_type=RgbCamera,
            prim_path=f"{mount_prim_path}/{camera.prim_name}",
            update_period=0.0,
            height=height,
            width=width,
            data_types=["rgb"],
            spawn=self._camera_spawn(camera),
            offset=CameraCfg.OffsetCfg(
                pos=camera.offset_pos,
                rot=camera.offset_rot,
                convention="ros",
            ),
        )

    def build(
        self,
        objects: tuple[SceneObject, ...],
        object_groups: tuple[SceneObjectGroup, ...] = (),
        *,
        environment_objects: tuple[SceneObject, ...] = (),
    ) -> InteractiveSceneCfg:
        """Assemble the robot, objects, cameras, and room into one scene config.

        Args:
            objects: Scene objects with registered asset IDs and initial poses.
            object_groups: Repeated rigid assets initialized relative to scene objects.

        Returns:
            Complete single-environment Isaac scene configuration.
        """
        cfg = InteractiveSceneCfg(
            num_envs=1,
            env_spacing=2.0,
            replicate_physics=False,
            lazy_sensor_update=True,
        )
        if self.environment is None:
            raise ValueError("SceneBuilder requires an environment configuration")
        cfg.ground = self._primitive_asset("Ground", self.environment["ground"])
        cfg.background = self._background_asset(self.environment)
        self._environment_lights(cfg, self.environment["lights"])
        physical_objects = environment_objects + objects
        for obj in physical_objects:
            setattr(
                cfg,
                obj.instance_id,
                self.rigid_object_cfg(
                    obj,
                    activate_contact_sensors=obj.instance_id in self.contact_sensor_object_ids,
                ),
            )
        objects_by_id = {obj.instance_id: obj for obj in physical_objects}
        for group in object_groups:
            reference_pose = objects_by_id[group.reference].pose
            member_poses = _object_group_poses(group, reference_pose)
            rigid_objects = {}
            for member_id, values in zip(group.member_ids, member_poses.tolist(), strict=True):
                member = SceneObject(
                    member_id, group.asset_id, Pose(values), asset_path=group.asset_path
                )
                rigid_objects[member_id] = self.rigid_object_cfg(member)
            setattr(
                cfg,
                group.instance_id,
                RigidObjectCollectionCfg(rigid_objects=rigid_objects),
            )

        self.robot_cfg(cfg)

        for requirement in self.sensor_requirements:
            source = requirement.source
            if "/finger/" in source:
                arm_name, _, index_text = source.partition("/finger/")
                arm = self.robot.arms[arm_name]
                source_prim_path = (
                    f"{{ENV_REGEX_NS}}/RobotRig/{arm_name}/"
                    f"{arm.finger_prim_paths[int(index_text)]}"
                )
                source_paths = (source_prim_path,)
            else:
                source_cfg = getattr(cfg, source)
                source_paths = _instance_rigid_body_paths(
                    source_cfg.prim_path,
                    objects_by_id[source],
                )
                if not source_paths:
                    raise ValueError(
                        f"Contact sensor source {source!r} has no rigid bodies"
                    )
            filter_paths = []
            for object_id in requirement.filter_objects:
                obj = objects_by_id[object_id]
                path = getattr(cfg, object_id).prim_path
                filter_paths.extend(_instance_rigid_body_paths(path, obj))
            sensor_names = []
            for body_index, source_prim_path in enumerate(source_paths):
                sensor_name = (
                    requirement.name if len(source_paths) == 1
                    else f"{requirement.name}__rigid_body_{body_index}"
                )
                if hasattr(cfg, sensor_name):
                    raise ValueError(f"Duplicate contact sensor name: {sensor_name}")
                sensor_names.append(sensor_name)
                setattr(
                    cfg,
                    sensor_name,
                    ContactSensorCfg(
                        prim_path=source_prim_path,
                        update_period=0.0,
                        filter_prim_paths_expr=filter_paths,
                    ),
                )
            if len(sensor_names) > 1:
                self.compound_contact_sensors[requirement.name] = tuple(sensor_names)

        if self.camera_observations:
            for camera in self.robot.cameras:
                setattr(cfg, camera.name, self._camera_cfg(camera))
            if self.third_person_camera:
                width, height = (
                    self.robot.cameras[0].resolution
                    if self.camera_width is None
                    else (self.camera_width, self.camera_height)
                )
                cfg.cam_third_person = CameraCfg(
                    class_type=RgbCamera,
                    prim_path="{ENV_REGEX_NS}/CamThirdPerson",
                    update_period=0.0,
                    height=height,
                    width=width,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=(
                            self.third_person_config.focal_length
                            if self.third_person_config is not None
                            else 24.0
                        ),
                        horizontal_aperture=(
                            self.third_person_config.horizontal_aperture
                            if self.third_person_config is not None
                            else 32.0
                        ),
                        focus_distance=(
                            self.third_person_config.focus_distance
                            if self.third_person_config is not None
                            else 400.0
                        ),
                        f_stop=(
                            self.third_person_config.f_stop
                            if self.third_person_config is not None
                            else 0.0
                        ),
                        clipping_range=(0.01, 20.0),
                    ),
                )
        return cfg


_TASK_REGISTRY: dict[str, type[BaseTask]] = {}


class BaseTask:
    """Runtime behavior bound to one scene and robot.

    Args:
        scene: Expanded scene with physical objects and explicit task semantics.
        robot: Registered robot embodiment.
        camera_width: RGB observation width in pixels.
        camera_height: RGB observation height in pixels.
    """

    contact_sensor_object_ids: frozenset[str] = frozenset()
    activate_robot_contact_sensors = False
    sensor_requirements: tuple[object, ...] = ()
    onboard_camera_names: ClassVar[frozenset[str] | None] = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        task_name = cls.__dict__.get("task_name")
        if task_name:
            _TASK_REGISTRY[task_name] = cls

    @classmethod
    def registered(cls) -> dict[str, type[BaseTask]]:
        """Return all registered task behaviors keyed by name."""
        return dict(_TASK_REGISTRY)

    @classmethod
    def make(
        cls,
        scene: Scene,
        robot: Robot | str,
        task_type: str = "configured",
        task_item_index: int = 0,
        camera_width: int | None = None,
        camera_height: int | None = None,
        studio_rendering: bool = False,
        third_person_camera: bool = False,
        third_person_config: ThirdPersonCameraConfig | None = None,
        camera_observations: bool = True,
    ) -> BaseTask:
        """Instantiate the registered behavior for a task scene.

        Args:
            scene: Expanded scene containing physical objects and task semantics.
            robot: Registered robot or robot name.
            task_type: Internal task implementation name used by tools such as the layout editor.
            task_item_index: Ordered task item index within the config.
            camera_width: Shared RGB width override, or None for camera defaults.
            camera_height: Shared RGB height override, or None for camera defaults.
            studio_rendering: Deprecated compatibility flag; environment comes from YAML.
            third_person_camera: Whether to add the external whole-scene camera.
            third_person_config: Scene-render-only third-person camera settings.
            camera_observations: Whether to create RGB camera sensors.

        Returns:
            Concrete runtime task behavior.
        """
        resolved_robot = ROBOTS.get(robot) if isinstance(robot, str) else robot
        task_cls = cls if task_type == "configured" else _TASK_REGISTRY.get(task_type)
        task_term = None
        if task_type == "configured" or scene.has_step_visual_cue:
            from eva_sim.tasks.library.task_terms import build_term

            task_term = build_term(scene, resolved_robot)
        if task_cls is None:
            raise ValueError(
                f"Unknown task type {task_type!r}; choose from configured and "
                f"{sorted(_TASK_REGISTRY)}"
            )
        return task_cls(
            scene,
            resolved_robot,
            task_term=task_term,
            task_item_index=task_item_index,
            camera_width=camera_width,
            camera_height=camera_height,
            studio_rendering=studio_rendering,
            third_person_camera=third_person_camera,
            third_person_config=third_person_config,
            camera_observations=camera_observations,
        )

    def __init__(
        self,
        scene: Scene,
        robot: Robot,
        task_term: TaskTerm | None = None,
        task_item_index: int = 0,
        camera_width: int | None = None,
        camera_height: int | None = None,
        studio_rendering: bool = False,
        third_person_camera: bool = False,
        third_person_config: ThirdPersonCameraConfig | None = None,
        camera_observations: bool = True,
    ) -> None:
        self.scene = scene
        initial_offsets = scene.environment.get("robot_initial_joint_offsets", {})
        for arm_name, offsets in initial_offsets.items():
            if arm_name not in robot.arms:
                raise ValueError(f"Task {scene.task_id!r} offsets unknown arm {arm_name!r}")
            if len(offsets) != len(robot.arms[arm_name].arm_joints):
                raise ValueError(f"Task {scene.task_id!r} requires one offset per {arm_name} joint")
        camera_overrides = scene.environment.get("camera_overrides", {})
        unknown_cameras = set(camera_overrides) - {camera.name for camera in robot.cameras}
        if unknown_cameras:
            raise ValueError(
                f"Task {scene.task_id!r} overrides unknown cameras: {sorted(unknown_cameras)}"
            )
        self.robot = replace(
            robot,
            cameras=tuple(
                replace(
                    camera,
                    **{
                        key: tuple(values)
                        for key, values in camera_overrides.get(camera.name, {}).items()
                    },
                )
                for camera in robot.cameras
                if self.onboard_camera_names is None or camera.name in self.onboard_camera_names
            ),
        )
        self.task_term = task_term
        self.task_item_index = task_item_index
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.studio_rendering = studio_rendering
        self.third_person_camera = third_person_camera
        self.third_person_config = third_person_config
        self.camera_observations = camera_observations
        requirements = list(task_term.sensor_requirements()) if task_term is not None else []
        for obj in scene.entities:
            declare_sensors = OBJECTS.get(obj.asset_id).sensor_requirements
            if declare_sensors is not None:
                requirements.extend(declare_sensors(obj.instance_id, obj.behavior_params))
        self.sensor_requirements = tuple(dict.fromkeys(requirements))
        self.contact_sensor_object_ids = frozenset(
            requirement.source
            for requirement in self.sensor_requirements
            if "/finger/" not in requirement.source
        )
        self.activate_robot_contact_sensors = any(
            "/finger/" in requirement.source for requirement in self.sensor_requirements
        )
        self.validate_scene(scene)
        self.prompt = scene.prompt

    @classmethod
    def validate_scene(cls, scene: Scene) -> None:
        """Validate sensor object references for one expanded scene.

        Args:
            scene: Expanded task scene to validate.
        """
        instance_ids = scene.entity_ids
        unknown_sensor_objects = set(cls.contact_sensor_object_ids) - instance_ids
        if unknown_sensor_objects:
            raise ValueError(
                f"Task {scene.task_id!r} references unknown sensor objects: "
                f"{sorted(unknown_sensor_objects)}"
            )

    @classmethod
    def build_scenes(cls, io: Layout) -> tuple[Scene, ...]:
        """Build and validate expanded scenes from one loaded config.

        Args:
            io: Parsed layout config.

        Returns:
            Expanded scenes in authored task order.
        """
        scenes = io.scenes()
        for scene in scenes:
            cls.validate_scene(scene)
        return scenes

    def _scene_builder(self) -> SceneBuilder:
        return SceneBuilder(
            self.robot,
            self.camera_width,
            self.camera_height,
            robot_base=self.scene.robot_base,
            environment=self.scene.environment,
            studio_rendering=self.studio_rendering,
            third_person_camera=self.third_person_camera,
            third_person_config=self.third_person_config,
            camera_observations=self.camera_observations,
            activate_robot_contact_sensors=self.activate_robot_contact_sensors,
            contact_sensor_object_ids=self.contact_sensor_object_ids,
            sensor_requirements=self.sensor_requirements,
        )

    def build_scene_cfg(self) -> InteractiveSceneCfg:
        """Build the complete Isaac scene for this task instance."""
        builder = self._scene_builder()
        config = builder.build(
            self.scene.objects,
            self.scene.object_groups,
            environment_objects=self.scene.environment_objects,
        )
        self.compound_contact_sensors = builder.compound_contact_sensors
        return config

    def reset_object(self, scene: InteractiveScene) -> dict[str, Pose]:
        """Restore every scene object to its resolved pose.

        Args:
            scene: Initialized Isaac scene.

        Returns:
            Resolved spawn poses, which stand in for the missing root pose of deformables.
        """
        resolved_poses = {obj.instance_id: obj.pose for obj in self.scene.objects}
        resolved_poses.update(
            {obj.instance_id: obj.pose for obj in self.scene.environment_objects}
        )
        for obj in self.scene.entities:
            resolved_pose = resolved_poses[obj.instance_id]
            root_pose = torch.tensor(
                [resolved_pose.values],
                dtype=torch.float32,
                device=scene.device,
            )
            entity = scene[obj.instance_id]
            if OBJECTS.get(obj.asset_id).load_type == "deformable":
                nodal_state = entity.data.default_nodal_state_w.torch.clone()
                if obj.nodal_positions_w:
                    nodal_state[..., :3] = root_pose.new_tensor(obj.nodal_positions_w)
                else:
                    # Default nodes stay in the original spawn frame across task switches.
                    spawn_position = root_pose.new_tensor(entity.cfg.init_state.pos)
                    spawn_rotation = matrix_from_quat(
                        root_pose.new_tensor(entity.cfg.init_state.rot)
                    )
                    local_positions = (nodal_state[..., :3] - spawn_position) @ spawn_rotation
                    target_rotation = matrix_from_quat(root_pose[:, 3:])
                    nodal_state[..., :3] = (
                        local_positions @ target_rotation.transpose(-1, -2)
                        + root_pose[:, None, :3]
                    )
                nodal_state[..., 3:] = 0.0
                entity.write_nodal_state_to_sim_index(nodal_state)
                entity.reset()
                continue
            entity.write_root_pose_to_sim_index(root_pose=root_pose)
            if not obj.fixed:
                entity.write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros((1, 6), device=scene.device)
                )
            if OBJECTS.get(obj.asset_id).load_type == "articulation":
                # Missing overrides must return to zero, not the first loaded layout.
                positions = torch.zeros_like(entity.data.default_joint_pos.torch)
                overrides = dict(OBJECTS.get(obj.asset_id).joint_pos)
                overrides.update(obj.joint_positions)
                for name, value in overrides.items():
                    if name in obj.locked_joint_positions:
                        continue
                    if name not in entity.joint_names:
                        raise ValueError(f"Unknown joint {name!r} on {obj.instance_id!r}")
                    positions[:, entity.joint_names.index(name)] = value
                entity.write_joint_position_to_sim_index(position=positions)
                entity.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(positions))
                SceneBuilder.reset_object_joint_targets(
                    scene, obj.instance_id, OBJECTS.get(obj.asset_id)
                )
        for group in self.scene.object_groups:
            member_poses = _object_group_poses(
                group,
                resolved_poses[group.reference],
                str(scene.device),
            ).unsqueeze(0)
            entity = scene[group.instance_id]
            entity.write_body_link_pose_to_sim_index(body_poses=member_poses)
            entity.write_body_com_velocity_to_sim_index(
                body_velocities=torch.zeros(
                    (1, group.count, 6), dtype=torch.float32, device=scene.device
                )
            )
        return resolved_poses

    def update_progress(self, scene: InteractiveScene) -> None:
        """Update episode-history state used by the success condition."""
        if self.task_term is not None:
            self.task_term.update(scene)

    def reset_progress(self, scene: InteractiveScene) -> None:
        """Reset episode-history state after the physical scene has settled."""
        if self.task_term is not None:
            self.task_term.reset(scene)

    def task_result(self) -> dict:
        """Return the uniform success, milestone, and diagnostic envelope."""
        if self.task_term is not None:
            return self.task_term.result().as_dict()
        return {"success": False, "milestones": [], "diagnostics": {}}

__all__ = [
    "BaseTask",
    "Pose",
    "Scene",
    "SceneBuilder",
    "SceneObject",
    "SceneObjectGroup",
    "Task",
    "ThirdPersonCameraConfig",
]
