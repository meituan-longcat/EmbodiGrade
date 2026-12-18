"""Declarative scene objects, rigid object groups and liquids, and their import into a Newton builder.

SceneObject / SceneObjectGroup / SceneLiquid are validated by the layout reader; Obj is the runtime
description that sim.physics.simulation.build_model imports with Obj.build.
"""

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Self

import newton
import numpy as np
import warp as wp
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

from sim.objects.materials import cloth_preset, particle_preset
from sim.objects.materials.examples import build_example_rods
from sim.objects.materials.solids import build_usd_rod
from sim.objects.materials.water import WATER, liquid_material
from sim.objects.registry import (
    OBJECTS,
    articulation_joint_names,
    asset_local_bounds,
)
from sim.physics.usd import (
    append_usd_builder,
    bake_mesh_reflections,
    cached_usd_builder,
    expose_collision_meshes,
    import_asset,
    is_planar,
    joint_index,
    lock_joints,
    merge_barrel_colliders,
    model_builder,
    prepare_articulation,
    prim_name,
    reference_stage,
    remove_interior_planar_colliders,
)
from sim.utils import freeze, get
from sim.utils.geometry import IDENTITY, Pose, transform_points


def apply_joint_properties(builder, joints, properties) -> None:
    """Apply passive friction and target-drive overrides to matching articulation joints."""
    for prop in properties:
        joint_names = get(prop, "joint_names", ())
        for j in joints:
            if builder.joint_type[j] == newton.JointType.FIXED or (
                builder.joint_label[j].rsplit("/", 1)[-1] not in joint_names
            ):
                continue
            dof = builder.joint_qd_start[j]
            friction = get(prop, "dynamic_friction", get(prop, "static_friction", 0.0))
            builder.joint_friction[dof] = friction
            builder.joint_damping[dof] = get(prop, "viscous_friction", 0.0)
            impedance = builder.custom_attributes.get("mujoco:solimpfriction")
            if friction > 0.0 and impedance is not None:
                # A dry friction limit should hold under a sub-limit load.
                # Preserve any compliance explicitly authored in the USD.
                impedance.values.setdefault(dof, (1.0, 1.0, *tuple(impedance.default)[2:]))
            ke, kd = get(prop, "stiffness", 0.0), get(prop, "damping", 0.0)
            builder.joint_target_ke[dof], builder.joint_target_kd[dof] = ke, kd
            builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION) if ke or kd else 0
            builder.joint_target_q[builder.joint_q_start[j]] = get(prop, "target_position", 0.0)
            effort = get(prop, "effort_limit_sim")
            if effort is not None:
                builder.joint_effort_limit[dof] = effort


def parse_joint_limits(value: object) -> tuple[tuple[str, tuple[float, float]], ...]:
    """Parse named finite limits in metres or radians; equal bounds request a lock."""
    if not isinstance(value, dict):
        raise ValueError("joint_limits must be a mapping")
    result = []
    for name, bounds in value.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bounds
            )
            or bounds[0] > bounds[1]
        ):
            raise ValueError(f"Invalid joint_limits entry {name!r}: expected [lower, upper]")
        result.append((name, (float(bounds[0]), float(bounds[1]))))
    return tuple(result)


class _PackageBehaviorInstance:
    """Send the asset identity to workers and resolve its factory in the receiving process."""

    def __getstate__(self):
        state = vars(self).copy()
        factory = state.pop("behavior_type")
        state["behavior_mechanism"] = factory.mechanism if factory else None
        return state

    def __setstate__(self, state):
        mechanism = state.pop("behavior_mechanism")
        vars(self).update(state)
        factory = None
        if mechanism:
            asset_id, path = self._behavior_asset()
            factory = OBJECTS.get(asset_id, path=path).package(path).behavior
            if factory is None or factory.mechanism != mechanism:
                raise ValueError(f"{asset_id}: package no longer provides {mechanism!r}")
        object.__setattr__(self, "behavior_type", factory)


@dataclass(frozen=True)
class SceneObject(_PackageBehaviorInstance):
    """One registered physical asset instance placed in a scene.

    Args:
        instance_id: Scene-local entity identifier.
        asset_id: Object identifier resolved through ``sim.objects.registry``.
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
        mass: Optional per-instance total rigid-body mass in kilograms.
        nodal_positions_w: Recorded deformable nodes in world coordinates at reset.
        material_preset: Optional Newton material for the authored deformable geometry.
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
    material_preset: str | None = None
    mass: float | None = None
    material_settings: tuple = field(default=(), init=False)
    behavior_type: type | None = field(default=None, init=False)

    def _behavior_asset(self):
        return self.asset_id, self.asset_path

    def __post_init__(self) -> None:
        if self.mass is not None and (
            type(self.mass) not in (int, float) or not math.isfinite(self.mass) or self.mass <= 0
        ):
            raise ValueError(f"{self.instance_id}: mass must be positive and finite")
        asset = OBJECTS.get(self.asset_id, path=self.asset_path)
        object.__setattr__(self, "asset_id", asset.asset_id)
        package = asset.package(self.asset_path)
        if self.visible and not package.finger_collision:
            raise ValueError(
                f"{self.instance_id!r} ({self.asset_id}) disables finger collisions "
                "and must use visible: false"
            )
        object.__setattr__(self, "behavior_type", package.behavior)
        if package.materials and self.material_preset is None and get(package.materials, "default"):
            object.__setattr__(self, "material_preset", "default")
        if self.material_preset is not None:
            if asset.load_type != "deformable":
                raise ValueError(
                    f"Only deformable instance {self.instance_id!r} takes a cloth material preset"
                )
            material = get(package.materials, self.material_preset) or cloth_preset(self.material_preset)
            object.__setattr__(self, "material_settings", material)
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
            unknown = set(names) - set(
                articulation_joint_names(self.asset_id, self.asset_path, angular_axes=True)
            )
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
            unknown = set(dict(limits)) - set(articulation_joint_names(self.asset_id, self.asset_path))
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

    def __post_init__(self) -> None:
        asset = OBJECTS.get(self.asset_id, path=self.asset_path)
        object.__setattr__(self, "asset_id", asset.asset_id)
        if asset.load_type != "rigid":
            raise ValueError(
                f"Object group {self.instance_id!r} requires a rigid asset, got {asset.load_type!r}"
            )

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
    """Particle material seeded in one or more boxes in scene-object frames.

    References anchor initial placement. Particles subsequently move in world
    coordinates. All regions belong to one particle system and retain
    deterministic primary-then-additional ordering. Spacing is in metres and
    density in kg/m³. Each liquid has its own particle system and does not mix
    with other liquid systems.
    """

    instance_id: str
    reference: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    particle_spacing: float = 0.006
    density: float | None = None
    viscosity: float | None = None
    surface_tension: float | None = None
    cohesion: float = 0.0
    color: tuple[float, float, float] | None = None
    isosurface: bool = True
    initial_settle_steps: int = 0
    radius: float | None = None
    additional_regions: tuple[LiquidRegion, ...] = ()
    material: str | None = None
    samples_path: Path | None = None
    visual_mdl: Path | None = None

    def __post_init__(self):
        density, color, settings = (
            particle_preset(self.material) if self.material is not None else (1000.0, (0.1, 0.4, 0.8), ())
        )
        if self.surface_tension is None:
            liquid = liquid_material(self.material)
            object.__setattr__(self, "surface_tension", liquid.surface_tension if liquid else 0.0)
        if self.density is None:
            object.__setattr__(self, "density", density)
        if self.color is None:
            object.__setattr__(self, "color", color)
        if self.viscosity is None:
            object.__setattr__(self, "viscosity", get(settings, "viscosity", WATER.viscosity))

    @property
    def regions(self):
        return (LiquidRegion(self.reference, self.center, self.size, self.radius), *self.additional_regions)

    def positions(self, entity):
        if self.samples_path is not None:
            samples = np.load(self.samples_path, allow_pickle=False)
            if (
                samples.ndim != 2
                or samples.shape[1] != 3
                or not len(samples)
                or samples.dtype.kind not in "iuf"
            ):
                raise ValueError(
                    f"{self.instance_id}: particle samples must be a nonempty numeric (N, 3) array"
                )
            samples = np.asarray_chkfinite(samples, dtype=np.float32)
            return transform_points(entity(self.reference).pose, samples + self.center).astype(np.float32)
        return np.concatenate(
            [
                _liquid_region_positions(region, self.particle_spacing, entity(region.reference).pose)
                for region in self.regions
            ]
        )


@dataclass(frozen=True)
class StaticFrame:
    owner: str
    label: str
    pose: Pose
    center: tuple[float, float, float]
    mass: float
    shapes: tuple[int, ...]


@dataclass(frozen=True)
class Obj(_PackageBehaviorInstance):
    name: str
    asset: str = ""
    usd_path: Path | None = None
    kind: str = "rigid"
    pose: Pose = IDENTITY
    scale: tuple | None = None
    fixed: bool = False
    frozen: bool = False
    collision: bool = True
    finger_collision: bool = True
    visible: bool = True
    joints: tuple = ()
    joint_limits: tuple = ()
    friction: tuple | None = None
    color: tuple | None = None
    roughness: float | None = None
    behavior: str | None = None
    behavior_params: tuple = ()
    physics: tuple = ()
    reference: str = ""
    count: int = 0
    center: tuple = (0.0, 0.0, 0.0)
    size: tuple = (0.0, 0.0, 0.0)
    params: tuple = ()
    nodal_positions: tuple = ()
    invisible_prims: tuple[str, ...] = ()
    behavior_type: type | None = None
    geometry: tuple = ()
    package_usd_path: Path | None = None

    def _behavior_asset(self):
        return self.asset, self.package_usd_path or self.usd_path

    @classmethod
    def from_liquid(cls, liquid: SceneLiquid, entity: Callable[[str], SceneObject]) -> Self:
        """Sample the layout's fill regions into one Newton liquid object."""
        mpm = particle_preset(liquid.material)[2] if liquid.material is not None else ()
        positions = liquid.positions(entity)
        return cls(
            name=liquid.instance_id,
            kind="liquid",
            reference=liquid.reference,
            center=liquid.center,
            size=liquid.size,
            params=(
                ("density", liquid.density),
                ("particle_spacing", liquid.particle_spacing),
                ("positions", tuple(map(tuple, positions))),
                ("color", liquid.color),
                ("material", liquid.material),
                ("visual_mdl", liquid.visual_mdl),
                ("isosurface", liquid.isosurface),
                ("initial_settle_steps", liquid.initial_settle_steps),
                ("mpm", mpm),
                ("viscosity", liquid.viscosity),
            ),
        )

    def build(self, builder, behavior, visuals, static_frames, *, native_contacts, retain_bodies=False):
        """Import this object into a Newton builder; returns (name, bodies, joints, shapes) or None."""
        shown = visuals and self.visible  # render geometry only for objects the benchmark shows
        if self.kind == "deformable" or not (
            self.collision or shown or behavior is not None or retain_bodies
        ):
            return None
        if rod := get(self.geometry, "rod"):
            return build_example_rods(builder, self, shown, rod)
        if self.kind == "rod":
            return build_usd_rod(builder, self, shown)
        if self.fixed or self.frozen:
            imported = model_builder()
            placed = self._import_rigid(imported, behavior, shown)
            _, bodies, joints, shapes = placed
            if self.frozen and imported.joint_dof_count:
                freeze_articulation(imported)
            first_body, first_joint, first_shape = (
                builder.body_count,
                builder.joint_count,
                builder.shape_count,
            )
            if (
                not retain_bodies
                and all(kind == newton.JointType.FIXED for kind in imported.joint_type)
                and (not bodies or set(imported.joint_child) == set(bodies))
            ):
                if native_contacts:
                    bake_mesh_reflections(imported, shapes)
                    remove_interior_planar_colliders(imported)
                masses = tuple(imported.body_mass)
                centers = tuple(tuple(center) for center in imported.body_com)
                links = tuple(
                    (label, tuple(imported.body_shapes[b])) for b, label in enumerate(imported.body_label)
                )
                transforms = imported.collapse_fixed_joints()["body_merged_transform"]
                for body, ((label, owned), mass, center) in enumerate(
                    zip(links, masses, centers, strict=True)
                ):
                    static_frames.append(
                        StaticFrame(
                            self.name,
                            label,
                            tuple(transforms[body]),
                            center,
                            mass,
                            tuple(shape + first_shape for shape in owned),
                        )
                    )
                bodies = joints = ()
            builder.add_builder(imported)
            return (
                self.name,
                tuple(i + first_body for i in bodies),
                tuple(i + first_joint for i in joints),
                tuple(i + first_shape for i in shapes),
            )
        return self._import_rigid(builder, behavior, shown)

    def _import_rigid(self, builder, behavior, shown):
        name = prim_name(self.name)
        gravity = get(self.physics, "disable_gravity")
        locked = tuple((name, lower) for name, (lower, upper) in self.joint_limits if lower == upper)
        floating = False if self.fixed or (self.frozen and self.kind == "rigid") else None
        if behavior is not None and behavior.prescribed_motion:
            floating = True
        world_gravity = tuple(builder.gravity)
        imported = cached_usd_builder(
            "object",
            self.usd_path,
            (
                name,
                self.pose,
                self.scale,
                self.invisible_prims,
                self.fixed,
                self.kind,
                self.behavior,
                gravity,
                locked,
                floating,
                shown,
                world_gravity,
            ),
            lambda part: self._prepare_rigid(part, name, shown, gravity, locked, floating, world_gravity),
            files=(__file__,),
        )
        b, j, s = builder.body_count, builder.joint_count, builder.shape_count
        append_usd_builder(builder, imported)
        bodies = tuple(range(b, builder.body_count))
        joints = tuple(range(j, builder.joint_count))
        shapes = tuple(range(s, builder.shape_count))
        if not self.visible:  # e.g. collision-only tables under a background that draws the real one
            for shape in shapes:
                builder.shape_flags[shape] &= ~int(newton.ShapeFlags.VISIBLE)
        if not self.collision:
            for shape in shapes:
                builder.shape_flags[shape] &= ~int(
                    newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
                )
        if self.friction is not None:
            for shape in shapes:
                builder.shape_material_mu[shape] = self.friction[1]
        total, mass = sum(builder.body_mass[b] for b in bodies), get(self.physics, "mass")
        if mass and total > 0:
            for b in bodies:
                builder.body_mass[b] *= mass / total
                builder.body_inertia[b] *= mass / total
        apply_joint_properties(builder, joints, get(self.physics, "joint_properties", ()))
        if behavior is not None:
            behavior.build(builder, joints)
        for name, value in self.joints:
            if get(locked, name) is None:
                joint_name, separator, angular_axis = name.rpartition(":")
                if not separator or angular_axis not in ("0", "1", "2"):
                    coordinate = builder.joint_q_start[joint_index(builder, joints, name)]
                else:
                    joint = joint_index(builder, joints, joint_name)
                    linear, angular = builder.joint_dof_dim[joint]
                    dof = builder.joint_qd_start[joint] + linear
                    axis = tuple(float(i == int(angular_axis)) for i in range(3))
                    axes = [tuple(v) for v in builder.joint_axis[dof : dof + angular]]
                    coordinate = builder.joint_q_start[joint] + linear + axes.index(axis)
                builder.joint_q[coordinate] = value
        for name, (lower, upper) in self.joint_limits:
            if lower != upper:
                dof = builder.joint_qd_start[joint_index(builder, joints, name)]
                builder.joint_limit_lower[dof], builder.joint_limit_upper[dof] = lower, upper
        return (self.name, bodies, joints, shapes)

    def _prepare_rigid(self, builder, name, shown, gravity_override, locked, floating, world_gravity):
        builder.gravity = wp.vec3(*world_gravity)
        stage = reference_stage(
            name,
            self.usd_path,
            self.pose,
            self.scale,
            actor_pose=True,
            invisible_prims=tuple(path for path in self.invisible_prims if path != "."),
        )
        # Uninstance the composed reference so collision and gravity overrides reach proxy prims.
        for prim in stage.Traverse():
            if prim.IsInstance():
                prim.SetInstanceable(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                disabled = prim.GetAttribute("physxRigidBody:disableGravity").Get()
                if gravity_override is not None or disabled is True:
                    value = disabled if gravity_override is None else gravity_override
                    prim.CreateAttribute("mjc:gravcomp", Sdf.ValueTypeNames.Float).Set(float(value))
        if locked:
            lock_joints(stage.GetDefaultPrim(), locked)
        expose_collision_meshes(stage)
        if self.kind == "rigid" and not self.behavior:
            merge_barrel_colliders(stage)
        roots = prepare_articulation(stage)
        if not self.fixed or self.kind == "articulation":
            authored_for_newton = (
                stage.GetDefaultPrim().GetVariantSets().GetVariantSelection("Newton") == "Enabled"
            )
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                    body = prim
                    while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                        body = body.GetParent()
                    if self.fixed and body in roots:
                        continue
                    api = UsdPhysics.MeshCollisionAPI.Apply(prim)
                    approximation = api.GetApproximationAttr().Get()
                    authored_mesh = authored_for_newton and approximation in (None, "none")
                    # Use convex parts for dynamic colliders without a Newton variant.
                    if not authored_mesh and approximation in (None, "none", "meshSimplification", "sdf"):
                        api.CreateApproximationAttr("convexDecomposition")
                    elif approximation == "boundingCube" and is_planar(
                        np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    ):
                        api.CreateApproximationAttr("convexHull")
        import_asset(builder, name, stage, visuals=shown, floating=floating, enable_self_collisions=True)

    @property
    def locked_joint_positions(self):
        locked = tuple((name, lower) for name, (lower, upper) in self.joint_limits if lower == upper)
        if self.frozen and self.kind == "articulation":
            positions = dict(self.joints)
            return tuple(
                (name, positions.get(name, 0.0))
                for name in articulation_joint_names(self.asset, self.usd_path)
            )
        return locked


def freeze_articulation(builder):
    """Bake all remaining imported axes at their Newton reset configuration."""
    model = builder.finalize(device="cpu")
    state = model.state()
    newton.eval_mimic(model, state)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    poses = [wp.transform(wp.vec3(*q[:3]), wp.quat(*q[3:])) for q in state.body_q.numpy()]
    for joint, child in enumerate(builder.joint_child):
        # The baked frames already have world poses. Leaving their former
        # parent chain would recompute those transforms during the collapse.
        builder.joint_parent[joint] = -1
        builder.joint_X_p[joint] = poses[child]
        builder.joint_X_c[joint] = wp.transform_identity()
        builder.joint_type[joint] = newton.JointType.FIXED
    # Fixed joints have no generalized force or actuation rows to merge into the scene.
    builder.joint_f.clear()
    builder.joint_act.clear()


def scene_object(obj: SceneObject) -> Obj:
    """Apply the object registry defaults once, preserving authored instance identity."""
    asset = OBJECTS.get(obj.asset_id, path=obj.asset_path)
    physics = (
        (name, getattr(asset, name))
        for name in (
            "mass",
            "disable_gravity",
            "linear_damping",
            "angular_damping",
        )
        if getattr(asset, name) is not None
    )
    if obj.mass is not None:
        physics = tuple((k, v) for k, v in physics if k != "mass") + (("mass", obj.mass),)
    package = asset.package(obj.asset_path)
    params = (("cloth_material", obj.material_settings),) if obj.material_preset else ()
    return Obj(
        name=obj.instance_id,
        asset=obj.asset_id,
        usd_path=obj.asset_path or asset.usd_path,
        kind=asset.load_type,
        pose=obj.pose,
        scale=obj.scale or asset.scale,
        fixed=obj.fixed,
        collision=obj.collision,
        visible=obj.visible,
        finger_collision=package.finger_collision,
        geometry=package.geometry,
        joints=tuple(dict((*asset.joint_pos, *obj.joint_positions)).items()),
        joint_limits=obj.joint_limits,
        friction=(obj.static_friction, obj.dynamic_friction) if obj.static_friction is not None else None,
        color=obj.material_color,
        roughness=obj.material_roughness,
        behavior=obj.behavior_type.mechanism if obj.behavior_type else None,
        behavior_type=obj.behavior_type,
        behavior_params=package.instance_params(obj.instance_id, obj.behavior_params),
        params=params,
        nodal_positions=obj.nodal_positions_w,
        physics=(
            *physics,
            ("joint_properties", tuple(freeze(asdict(prop)) for prop in asset.joint_properties)),
        ),
    )


def object_group_poses(
    group: SceneObjectGroup,
    reference_pose: Pose,
) -> tuple[Pose, ...]:
    """Use recorded member poses or generate them from asset bounds and the spawn box.

    Args:
        group: Registered group carrying the selected layout's count and box.
        reference_pose: Final world pose of the referenced scene object.

    Returns:
        Member poses in world XYZ+XYZW order.
    """
    if group.member_poses:
        if len(group.member_poses) != group.count:
            raise ValueError(f"Object group {group.instance_id!r} has inconsistent member poses")
        return group.member_poses
    minimum, maximum = asset_local_bounds(group.asset_id, group.asset_path)
    center = np.array(
        [(low + high) * 0.5 for low, high in zip(minimum, maximum, strict=True)],
        dtype=np.float32,
    )
    extent = tuple(high - low for low, high in zip(minimum, maximum, strict=True))
    if group.packing == "sphere_close_packed":
        positions = _sphere_group_positions(group, max(extent))
    else:
        xy_diameter = 2.0 * math.hypot(extent[0] * 0.5, extent[1] * 0.5)
        pitch = (xy_diameter * 1.1, xy_diameter * 1.1, extent[2] * 1.1)
        counts = tuple(math.floor(size / step) for size, step in zip(group.size, pitch, strict=True))
        capacity = math.prod(counts)
        if capacity < group.count:
            raise ValueError(
                f"Object group {group.instance_id!r} spawn box fits {capacity} members, "
                f"but count is {group.count}"
            )

        # Lay the members out cell by cell from the bottom layer up, in x-then-y order.
        box_minimum = tuple(value - size * 0.5 for value, size in zip(group.center, group.size, strict=True))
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

    x, y, z, w = reference_pose[3:]
    rotation = np.asarray(Gf.Matrix3d(Gf.Quatd(w, Gf.Vec3d(x, y, z))), dtype=np.float32)
    world = (np.asarray(positions, dtype=np.float32).reshape(-1, 3) - center) @ rotation
    world += np.asarray(reference_pose[:3], dtype=np.float32)
    poses = np.column_stack((world, np.tile(np.asarray((x, y, z, w), np.float32), (len(world), 1))))
    return tuple(map(tuple, poses.tolist()))


def _liquid_region_positions(region: LiquidRegion, particle_spacing: float, pose: Pose) -> np.ndarray:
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
    x, y, z, w = pose[3:]
    rotation = np.asarray(Gf.Matrix3d(Gf.Quatd(w, Gf.Vec3d(x, y, z))))
    return np.asarray(local @ rotation + pose[:3], dtype=np.float32)


def _sphere_group_positions(group: SceneObjectGroup, diameter: float) -> list[tuple[float, float, float]]:
    """Pack spheres in alternating hexagonal layers inside the spawn box."""
    distance = diameter * 1.02
    pitch = (distance, distance * math.sqrt(3) / 2, distance * math.sqrt(2 / 3))
    half_span = tuple((size - diameter) * 0.5 for size in group.size)
    counts = tuple(math.floor(2 * half / step) + 1 for half, step in zip(half_span, pitch, strict=True))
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
        (min(p[axis] for p in positions) + max(p[axis] for p in positions)) / 2 for axis in range(2)
    )
    # Fill the partial top layer from the center to avoid a one-sided pile.
    return [
        (
            x - xy_center[0] + group.center[0],
            y - xy_center[1] + group.center[1],
            z + group.center[2],
        )
        for layer in layers
        for x, y, z in sorted(layer, key=lambda p: (p[0] - xy_center[0]) ** 2 + (p[1] - xy_center[1]) ** 2)
    ][: group.count]
