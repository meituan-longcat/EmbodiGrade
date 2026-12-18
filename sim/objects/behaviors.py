"""Shared lifecycle and visual outputs for object behaviors."""

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from functools import partial
from math import ceil
from operator import attrgetter
from typing import ClassVar

import numpy as np
import warp as wp
from newton.solvers import mujoco as newton_mujoco

from sim.utils import get


@dataclass(frozen=True)
class FrameDrive:
    """Declare an implicit force drive for the rigid solver to bind at runtime."""

    row: int
    stiffness: float
    damping: float
    limit: float
    target: float

    @classmethod
    def build(cls, builder, target_sites, axis, stiffness, damping, limit, target=0.0):
        gear = [0.0] * 6
        gear[axis] = 1.0
        row = newton_mujoco.add_actuator_general(
            builder, target_sites, gear=gear, forcerange=(-limit, limit), ctrl=0.0
        )
        return cls(row, stiffness, damping, limit, target)


@dataclass(frozen=True)
class JointActuation:
    """A scalar joint target (m or rad), optional hold time and release position."""

    joint: str
    position: float
    hold_s: float = 0.0
    release_position: float | None = None
    release_s: float = 0.0


@dataclass(frozen=True)
class AimRequirement:
    """The live emitter/receiver alignment required by an optical mechanism."""

    emitter: tuple[int, tuple[float, ...]]
    receiver: tuple[int, tuple[float, ...]]
    direction: tuple[float, float, float]
    cosine: float
    minimum_cosine: float


@dataclass(frozen=True)
class DiscreteState:
    """A state and the physical joint actuations that reach it from the current state."""

    group: str
    value: str
    current: bool
    actuations: tuple[JointActuation, ...] = ()
    requires: tuple[tuple[str, str], ...] = ()
    aim: AimRequirement | None = None

    def check(self, states):
        current = {(state.group, state.value) for state in states if state.current}
        if missing := set(self.requires) - current:
            raise ValueError(f"{self.group}/{self.value} requires {sorted(missing)}")
        if self.aim is not None and self.aim.cosine < self.aim.minimum_cosine:
            raise ValueError(f"{self.group}/{self.value} requires aiming at the receiver")


class Behavior:
    """Public interface for a physical object packaged with its USD.

    A package defines one concrete subclass in behavior.py. The factory receives its Obj,
    with merged package and scene behavior_params. build configures the object's joints,
    bind_world resolves physical endpoints after placement, and bind_fabric sees cloth spans.
    reset initializes each episode. substep and optional after_control sample the live physics.
    Physics exposes the Newton model, state_0, control, physical timestep and object spans.
    Drive a joint through joint_position_targets or joint_velocity_targets and assign the
    updated buffer to its control array. Use sim.physics.usd to resolve asset-local frames.
    Publish physical state via recording_fields or recording_arrays and additional restorable
    state via snapshot_fields. Implement the render mixins below for live visual outputs.

    Within sim, scripts can import this module (including FrameDrive), sim.physics.usd
    (joint and prim lookup), sim.physics.solvers (welds and equality constraints),
    sim.utils and sim.utils.geometry (including collision meshes). Material
    integrations use sim.objects.materials. These modules expose physical inputs and
    render outputs to the package. Scene roles and initial conditions arrive in
    obj.behavior_params. Use behavior_base to extend an existing reviewed asset
    implementation. The asset gate reviews their use with a physical probe.
    """

    mechanism: str
    center_free_joint = False
    filters_attachment_contacts = False
    # Some behaviors need scene-supplied endpoints and are exercised by the scene gate.
    needs_scene: ClassVar[bool] = False
    # A surface can be sampled by a behavior without taking part in fixture collisions.
    retains_fixture_peers: ClassVar[bool] = False
    # Transport surfaces provide their own fixture support.
    supports_fixture: ClassVar[bool] = False
    # A mechanism can sample a peer without changing how its fixed bodies are compiled.
    retain_dependency_bodies: ClassVar[bool] = True

    def bind_fabric(self, builder, objects, cloths):
        """Resolve deformable endpoints after Newton assigns particle spans."""

    recording_fields: tuple[str, ...] = ()
    # Describe populated values of optional recorded fields that reset to None.
    witness_state_templates: ClassVar[tuple[tuple[str, object], ...]] = ()
    snapshot_fields: tuple[str, ...] = ()
    controlled_joints: tuple[str, ...] = ()
    # Resolve these behavior_params paths relative to the task YAML and check the absolute files on load.
    config_files: tuple[str, ...] = ()
    prescribed_motion = False
    solver_observable_kinds = frozenset()
    updates_model = False
    capture_substep = False  # The hook may be captured only when it queues device work without reading back.

    def __init__(self, obj):
        self.obj = obj

    def build(self, builder, joints):
        """Optional model-time drive overrides, before bench joint overrides."""

    def body_dependencies(self):
        """Declare scene objects read by the behavior so fixtures contain their physical inputs."""
        return ()

    def liquid_dependencies(self):
        """Declare the live liquid groups read by the behavior."""
        return ()

    def bind_world(self, builder, objects, task=None):
        """Bind to the shared builder after all scene objects are placed."""

    def reset(self, physics):
        """Reset state from the scene's initial coordinates."""

    def restore_recording(self, values):
        """Assign decoded fields from a sparse recording during witness restoration."""
        arrays = dict(self.recording_arrays())
        for name, value in values.items():
            if name in arrays:
                arrays[name].assign(value)
            else:
                write_recording_field(self, name, value)

    def after_state_restore(self, physics):
        """Synchronize derived state and solver constraints after poses, liquids and fields are restored."""

    def substep(self, physics):
        """Advance after each solver substep."""

    def recording_arrays(self):
        """Expose live arrays from mechanisms with a native state export."""
        return ()

    def privileged_state(self):
        """Copy published mechanism state for the current control frame."""
        return tuple((name, _state_value(attrgetter(name)(self))) for name in self.recording_fields) + tuple(
            (name, array.numpy().copy()) for name, array in self.recording_arrays()
        )

    def discrete_states(self, physics) -> tuple[DiscreteState, ...]:
        """Read state options and transitions without changing the simulation."""
        return ()

    def named_states(self, physics) -> tuple[tuple[str, str], ...]:
        """Report the current declared value of each discrete state group."""
        return tuple((state.group, state.value) for state in self.discrete_states(physics) if state.current)

    def controls(self, physics):
        """Expose discrete states to the existing manual and scene-check controls."""
        states = self.discrete_states(physics)
        return tuple(
            (
                group,
                tuple(state.value for state in states if state.group == group),
                partial(self._read_discrete, physics, group),
                partial(self._exercise_discrete, physics, group),
            )
            for group in dict.fromkeys(state.group for state in states)
        )

    def _read_discrete(self, physics, group):
        return next(
            state.value for state in self.discrete_states(physics) if state.group == group and state.current
        )

    def _exercise_discrete(self, physics, group, value):
        """Drive mechanism inputs directly for manual inspection and stage-02 asset checks."""
        states = self.discrete_states(physics)
        state = next(state for state in states if (state.group, state.value) == (group, value))
        if state.current:
            return
        state.check(states)
        for motion in state.actuations:
            phases = ((motion.position, motion.hold_s),)
            if motion.release_position is not None:
                release = (motion.release_position, motion.release_s)
                phases = (release, *phases, release)
            for position, seconds in phases:
                for _ in range(max(1, ceil(seconds / physics.control_dt))):
                    physics.set_object_joint(self.obj.name, motion.joint, position)
                    if seconds:
                        physics.step()
                    else:
                        # A pulse samples a substep-driven latch before the spring releases its input.
                        self.substep(physics)

    def joint_range(self, physics, joint):
        return next(
            ((lo, hi) for name, _, _, lo, hi in physics.object_joints(self.obj.name) if name == joint),
            None,
        )


class PhysicalPorts:
    """Declare the object endpoints of authored input ports backed by physics."""

    retain_dependency_bodies = False

    def body_dependencies(self):
        return tuple(
            get(port, "entity")
            for _, port in get(self.obj.behavior_params, "inputs", ())
            if get(port, "type") in ("world_pose", "joint_position", "contact_force")
        )


class MeshPrimvars(Behavior):
    """Current array values keyed by object, relative prim path and attribute."""

    def render_meshes(self, prim):
        """Compose any procedural meshes and return their prims and linear colors."""
        return ()

    def mesh_primvars(self):
        raise NotImplementedError


class NumericOutputs(Behavior):
    """Scalar and vector values for authored USD attributes on scene objects."""

    def numeric_outputs(self):
        raise NotImplementedError


class EmissiveIndicator(Behavior):
    """Current linear RGB emission at an authored USD Preview Surface shader."""

    shader_path: str
    mdl_shader_path: str | None = None
    emissive_color: tuple[float, float, float]


class SwitchedMaterial(Behavior):
    """Expose the active material path for each affected object and prim."""

    def material_bindings(self):
        raise NotImplementedError


class SwitchedVisibility(Behavior):
    """Expose visibility of authored prims as (object, relative path, visible) tuples."""

    def visible_prims(self):
        raise NotImplementedError


class SwitchedLight(Behavior):
    """A physics-owned switch sets the intensity of a light in its USD asset."""

    light_path: str
    on_intensity: float
    is_on: bool

    @property
    def intensity(self):
        return self.on_intensity if self.is_on else 0.0


def behavior_base(asset_id):
    """Load the behavior class from a registered asset as a base for another asset."""
    from sim.objects.package import behavior_template, load_behavior  # noqa: PLC0415 Resolve after Behavior is defined.

    return load_behavior(behavior_template(asset_id))


def write_recording_field(obj, name, value):
    """Assign one recorded field using its live representation."""
    *parents, field = name.split(".")
    for parent in parents:
        obj = getattr(obj, parent)
    current = getattr(obj, field)
    if isinstance(current, wp.array):
        current.assign(value)
    elif hasattr(current, "detach"):
        current.copy_(current.new_tensor(value.copy()))
    elif isinstance(current, Enum):
        setattr(obj, field, type(current)[value])
    elif hasattr(type(current), "_wp_scalar_type_"):
        setattr(obj, field, type(current)(*value))
    else:
        setattr(obj, field, value.copy() if isinstance(value, np.ndarray) else value)


def _state_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return value.numpy().copy()
    if isinstance(value, Enum):
        return value.name
    if hasattr(type(value), "_wp_scalar_type_"):
        return tuple(value)
    return deepcopy(value)
