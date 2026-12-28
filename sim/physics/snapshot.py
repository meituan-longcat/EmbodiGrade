"""Control-frame checkpoints of the physics and its solver-owned state."""

import importlib
from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dataclass_fields
from decimal import Decimal
from enum import Enum
from inspect import getattr_static
from operator import attrgetter
from pathlib import Path, PurePath
from types import SimpleNamespace

import mujoco
import newton
import numpy as np
import warp as wp

from sim.utils.state_arrays import frame_arrays, particle_frame_arrays

_SNAPSHOT_SCHEMA_VERSION = 1
_MJ_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)

_MUJOCO_DATA = (
    "time",
    "qpos",
    "qvel",
    "act",
    "history",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
    "userdata",
)
_MUJOCO_MODEL = (
    "eq_data",
    "jnt_range",
    "dof_frictionloss",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_forcerange",
    "tendon_range",
    "geom_friction",
)
_CONTACT_CONVERSION_ARRAYS = (
    "_contact_tid_to_cid",
    "_last_contact_generation",
    "_last_nacon_count",
    "_contact_count",
)
_NEWTON_MODEL = (
    "joint_limit_lower",
    "joint_limit_upper",
    "joint_friction",
    "joint_target_ke",
    "joint_target_kd",
    "joint_effort_limit",
    "shape_transform",
    "shape_material_mu",
    "shape_material_mu_torsional",
)
_PHYSICS_FIELDS = (
    "frame",
    "sim_time",
    "_wheel_frame",
    "_capture_after_frame",
    "_graph_steps",
    "_sensed",
    "_target",
    "_velocity_target",
    "applied_qpos",
    "wheel_angles",
    "base_command",
    "static_frames",
    "playback_forces",
    "playback_cloth_forces",
)
_PROCESS_LOCAL_FIELDS = frozenset({"rigid._last_contacts_id", "rigid._last_rigid_contact_max"})
_CKPT_TAG = "__ckpt_type__"


@dataclass(frozen=True)
class _ArrayValue:
    key: str
    array: object
    value: np.ndarray

    def restore(self):
        if isinstance(self.array, wp.array):
            self.array.assign(self.value)
        else:
            self.array[...] = self.value


@dataclass(frozen=True)
class _FieldValue:
    key: str
    owner: object
    name: str
    value: object

    @classmethod
    def capture(cls, key, owner, path):
        parent, _, name = path.rpartition(".")
        owner = attrgetter(parent)(owner) if parent else owner
        return cls(key, owner, name, _copy_value(getattr(owner, name)))

    def restore(self):
        current = getattr(self.owner, self.name)
        if isinstance(current, wp.array):
            current.assign(self.value)
        elif hasattr(current, "detach"):
            if isinstance(self.value, np.ndarray):
                import torch  # noqa: PLC0415

                current.copy_(torch.as_tensor(self.value, device=current.device, dtype=current.dtype))
            else:
                current.copy_(self.value)
        elif isinstance(current, np.ndarray) and isinstance(self.value, np.ndarray):
            if current.shape == self.value.shape and current.dtype == self.value.dtype:
                current[...] = self.value
            else:
                setattr(self.owner, self.name, self.value.copy())
        else:
            setattr(self.owner, self.name, _copy_value(self.value))


@dataclass(frozen=True)
class _MPMHistory:
    solver: object
    last_step: object
    held_wrench: wp.array | None
    collision_state: tuple

    @classmethod
    def capture(cls, physics):
        coupling = physics.solver
        fluid = coupling.solver("fluid")
        return cls(
            fluid,
            _copy_mpm_history(fluid._last_step_data),
            getattr(fluid, "held_wrench", None),
            tuple(coupling.get_proxy_collision_state().items()),
        )

    def arrays(self, coupling):
        return _mpm_history_arrays(self.last_step, self.held_wrench, coupling)

    def restore(self, coupling):
        if self.last_step is not None:
            self.solver._last_step_data = _copy_mpm_history(self.last_step)
        if hasattr(self.solver, "held_wrench"):
            self.solver.held_wrench = self.held_wrench
        coupling.restore_proxy_collision_state(dict(self.collision_state))
        self.solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)


@dataclass(frozen=True)
class PhysicsSnapshot:
    arrays: tuple[_ArrayValue, ...]
    fields: tuple[_FieldValue, ...]
    graph: object
    controller: object
    native_data: object
    mpm: _MPMHistory | None
    cut_solvers: tuple[tuple[object, object], ...]
    pipeline: object
    native_state: np.ndarray | None = None
    cross_process: bool = False

    @classmethod
    def capture(cls, physics):
        """Read solver, controller and published state at the same control boundary."""
        _check_supported(physics)
        rigid = physics.rigid_solver
        native = rigid.use_mujoco_cpu
        mpm = _MPMHistory.capture(physics) if physics.particle_groups else None
        keyed_arrays = _collect_array_targets(physics, mpm=mpm)
        unique_arrays = {}
        for key, array in keyed_arrays.items():
            unique_arrays.setdefault(id(array), (key, array))
        array_values = tuple(
            _ArrayValue(key, array, _copy_value(array)) for key, array in unique_arrays.values()
        )
        field_values = tuple(
            _FieldValue(key, owner, name, _copy_value(getattr(owner, name)))
            for key, (owner, name) in _collect_field_targets(physics).items()
        )
        native_data = None
        native_state = None
        if native:
            native_data = deepcopy(rigid.mj_data)
            state = np.empty(mujoco.mj_stateSize(rigid.mj_model, _MJ_STATE_SPEC), dtype=np.float64)
            mujoco.mj_getState(rigid.mj_model, rigid.mj_data, state, _MJ_STATE_SPEC)
            native_state = state
        return cls(
            array_values,
            field_values,
            physics.graph,
            physics.whole_body.snapshot() if physics.whole_body is not None else None,
            native_data,
            mpm,
            tuple((solver, solver.snapshot()) for solver in physics.cut_solvers),
            physics.pipeline,
            native_state=native_state,
            cross_process=False,
        )

    def to_dict(self) -> dict:
        """Serialize this snapshot to a cross-process, msgpack/numpy-friendly dict."""
        return {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "arrays": {item.key: item.value.copy() for item in self.arrays},
            "fields": {
                item.key: encode_checkpoint_value(item.value)
                for item in self.fields
                if item.key not in _PROCESS_LOCAL_FIELDS
            },
            "controller": self.controller.to_dict() if self.controller is not None else None,
            "native_state": self.native_state.copy() if self.native_state is not None else None,
            "mpm": (
                {"collision_state": encode_checkpoint_value(dict(self.mpm.collision_state))}
                if self.mpm is not None
                else None
            ),
            "cut_solvers": [encode_checkpoint_value(state) for _, state in self.cut_solvers],
        }

    @classmethod
    def from_dict(cls, physics, data: dict) -> "PhysicsSnapshot":
        """Rebind a serialized snapshot dict onto a live Physics instance in any process."""
        _check_supported(physics)
        version = data.get("schema_version")
        if version != _SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported PhysicsSnapshot schema_version: {version!r}")

        rigid = physics.rigid_solver
        mpm = None
        if data.get("mpm") is not None:
            if not physics.particle_groups:
                raise ValueError("Checkpoint contains MPM state but target Physics has no particle_groups")
            coupling = physics.solver
            fluid = coupling.solver("fluid")
            collision_state = decode_checkpoint_value(data["mpm"]["collision_state"])
            mpm = _MPMHistory(
                fluid,
                fluid._last_step_data,
                getattr(fluid, "held_wrench", None),
                tuple(collision_state.items()),
            )
        elif physics.particle_groups:
            raise ValueError("Target Physics has particle_groups but checkpoint has no MPM state")

        array_targets = _collect_array_targets(physics, mpm=mpm)
        arrays = []
        mpm_grid_mismatch = False
        for key, raw in data["arrays"].items():
            if key not in array_targets:
                if _is_lazy_coupled_key(key):
                    if key.startswith("mpm.last_step."):
                        mpm_grid_mismatch = True
                    continue
                raise KeyError(f"Checkpoint array key {key!r} not found in target Physics")
            target_array = array_targets[key]
            arr_val = np.array(raw, copy=True)
            if key.startswith("mpm.last_step.") and _array_shape(target_array) != arr_val.shape:
                mpm_grid_mismatch = True
                continue
            arrays.append(_ArrayValue(key, target_array, arr_val))
        if mpm is not None and mpm_grid_mismatch:
            mpm = _MPMHistory(mpm.solver, None, mpm.held_wrench, mpm.collision_state)

        field_targets = _collect_field_targets(physics)
        fields = []
        for key, raw in data["fields"].items():
            if key in _PROCESS_LOCAL_FIELDS:
                continue
            if key not in field_targets:
                raise KeyError(f"Checkpoint field key {key!r} not found in target Physics")
            owner, name = field_targets[key]
            fields.append(_FieldValue(key, owner, name, decode_checkpoint_value(raw)))
        fields.append(_FieldValue("rigid._last_contacts_id", rigid, "_last_contacts_id", None))
        fields.append(_FieldValue("rigid._last_rigid_contact_max", rigid, "_last_rigid_contact_max", None))

        controller_data = data.get("controller")
        from sim.robots.dynamics import _ControllerState  # noqa: PLC0415

        controller = _ControllerState.from_dict(controller_data) if controller_data is not None else None

        native_raw = data.get("native_state")
        native_state = np.array(native_raw, dtype=np.float64, copy=True) if native_raw is not None else None

        raw_cut_solvers = data.get("cut_solvers", ())
        if len(raw_cut_solvers) != len(physics.cut_solvers):
            raise ValueError(
                f"Checkpoint cut_solvers count ({len(raw_cut_solvers)}) != "
                f"target ({len(physics.cut_solvers)})"
            )
        cut_solvers = tuple(
            (solver, decode_checkpoint_value(state))
            for solver, state in zip(physics.cut_solvers, raw_cut_solvers, strict=True)
        )

        return cls(
            tuple(arrays),
            tuple(fields),
            None,
            controller,
            None,
            mpm,
            cut_solvers,
            physics.pipeline,
            native_state=native_state,
            cross_process=True,
        )

    @classmethod
    def capture_dict(cls, physics) -> dict:
        """Capture a cross-process serializable physics checkpoint dict."""
        return cls.capture(physics).to_dict()

    @classmethod
    def restore_dict(cls, physics, data: dict) -> None:
        """Restore a cross-process serializable physics checkpoint dict onto physics."""
        cls.from_dict(physics, data).restore(physics)

    def restore(self, physics):
        """Restore arrays in place so captured graphs retain valid buffer addresses."""
        for field in self.fields:
            field.restore()
        for array in self.arrays:
            array.restore()
        rigid = physics.rigid_solver
        if self.native_data is not None:
            mujoco.mj_copyData(rigid.mj_data, rigid.mj_model, self.native_data)
        elif self.native_state is not None:
            mujoco.mj_setState(rigid.mj_model, rigid.mj_data, self.native_state, _MJ_STATE_SPEC)
            mujoco.mj_forward(rigid.mj_model, rigid.mj_data)
        if physics.whole_body is not None:
            physics.whole_body.restore_snapshot(self.controller)
        for solver, state in self.cut_solvers:
            solver.restore_snapshot(state)
        if self.cut_solvers:
            physics.notify_pose_edits(
                newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
            )
        if self.mpm is not None:
            self.mpm.restore(physics.solver)
        if not self.cross_process:
            physics.pipeline = self.pipeline
        if physics.update_collision_pairs is not None:
            # Rebuilding collision pairs allocates new Warp buffers; discard any captured graph.
            physics.update_collision_pairs()
            physics.graph = None
        elif self.cross_process or self.cut_solvers or self.mpm is not None:
            physics.graph = None
        else:
            physics.graph = self.graph
        if self.cross_process:
            physics._capture_after_frame = physics.frame + 1
        physics._mpm_graphs = None
        physics._cpu_contacts_pending = False
        physics._cloth_forces = None
        physics._invalidate_substep_cache()
        if hasattr(rigid, "invalidate_cpu_cache"):
            rigid.invalidate_cpu_cache()


def encode_checkpoint_value(value):
    """Convert a Python/NumPy/Warp/dataclass value into a msgpack+numpy-safe structure."""
    if value is None:
        return value
    if isinstance(value, Enum):
        cls = type(value)
        return {
            _CKPT_TAG: "enum",
            "module": cls.__module__,
            "qualname": cls.__qualname__,
            "name": value.name,
        }
    if isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, complex):
        return {_CKPT_TAG: "complex", "real": value.real, "imag": value.imag}
    if isinstance(value, Decimal):
        return {_CKPT_TAG: "decimal", "str": str(value)}
    if isinstance(value, PurePath):
        return {_CKPT_TAG: "path", "str": str(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, wp.array):
        return value.numpy().copy()
    if hasattr(value, "detach"):
        return {
            _CKPT_TAG: "torch_tensor",
            "data": value.detach().cpu().numpy().copy(),
        }
    if hasattr(type(value), "_wp_scalar_type_"):
        return {
            _CKPT_TAG: "wp_struct",
            "name": type(value).__name__,
            "values": [float(x) for x in value],
        }

    if hasattr(value, "wkb") and type(value).__module__.startswith("shapely."):
        return {_CKPT_TAG: "shapely_wkb", "wkb": bytes(value.wkb)}
    if type(value).__module__ == "sim.objects.obj" and type(value).__name__ == "StaticFrame":
        return {
            _CKPT_TAG: "static_frame",
            "owner": value.owner,
            "label": value.label,
            "pose": [float(x) for x in value.pose],
            "center": [float(x) for x in value.center],
            "mass": float(value.mass),
            "shapes": [int(x) for x in value.shapes],
        }
    if isinstance(value, tuple):
        return {_CKPT_TAG: "tuple", "items": [encode_checkpoint_value(item) for item in value]}
    if isinstance(value, list):
        return [encode_checkpoint_value(item) for item in value]
    if isinstance(value, set):
        return {_CKPT_TAG: "set", "items": [encode_checkpoint_value(item) for item in value]}
    if isinstance(value, frozenset):
        return {_CKPT_TAG: "frozenset", "items": [encode_checkpoint_value(item) for item in value]}
    if isinstance(value, deque):
        return {
            _CKPT_TAG: "deque",
            "items": [encode_checkpoint_value(item) for item in value],
            "maxlen": value.maxlen,
        }
    if isinstance(value, slice):
        return {_CKPT_TAG: "slice", "start": value.start, "stop": value.stop, "step": value.step}
    if isinstance(value, SimpleNamespace):
        return {_CKPT_TAG: "namespace", "attrs": encode_checkpoint_value(vars(value))}
    if isinstance(value, dict):
        if _CKPT_TAG not in value and all(isinstance(k, str) for k in value):
            return {k: encode_checkpoint_value(v) for k, v in value.items()}
        return {
            _CKPT_TAG: "dict",
            "items": [[encode_checkpoint_value(k), encode_checkpoint_value(v)] for k, v in value.items()],
        }
    if type(value).__module__ == "bench.core.verify" and type(value).__name__ == "MotionWindow":
        return {
            _CKPT_TAG: "motion_window",
            "attrs": encode_checkpoint_value(vars(value)),
        }
    if is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        return {
            _CKPT_TAG: "dataclass",
            "module": cls.__module__,
            "qualname": cls.__qualname__,
            "fields": {
                f.name: encode_checkpoint_value(getattr(value, f.name)) for f in dataclass_fields(value)
            },
        }
    raise TypeError(
        f"Cannot serialize checkpoint value of type {type(value).__module__}.{type(value).__qualname__}"
    )


def decode_checkpoint_value(value):
    """Reconstruct a value produced by encode_checkpoint_value."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, list):
        return [decode_checkpoint_value(item) for item in value]
    if isinstance(value, dict):
        tag = value.get(_CKPT_TAG)
        if tag is None:
            return {k: decode_checkpoint_value(v) for k, v in value.items()}
        if tag == "complex":
            return complex(value["real"], value["imag"])
        if tag == "decimal":
            return Decimal(value["str"])
        if tag == "path":
            return Path(value["str"])
        if tag == "enum":
            cls = _resolve_enum(value["module"], value["qualname"])
            return cls[value["name"]]
        if tag == "shapely_wkb":
            from shapely import wkb  # noqa: PLC0415

            return wkb.loads(value["wkb"])
        if tag == "tuple":
            return tuple(decode_checkpoint_value(item) for item in value["items"])
        if tag == "set":
            return {decode_checkpoint_value(item) for item in value["items"]}
        if tag == "frozenset":
            return frozenset(decode_checkpoint_value(item) for item in value["items"])
        if tag == "deque":
            return deque((decode_checkpoint_value(item) for item in value["items"]), maxlen=value["maxlen"])
        if tag == "slice":
            return slice(value["start"], value["stop"], value["step"])
        if tag == "namespace":
            return SimpleNamespace(**decode_checkpoint_value(value["attrs"]))
        if tag == "dict":
            return {decode_checkpoint_value(k): decode_checkpoint_value(v) for k, v in value["items"]}
        if tag == "torch_tensor":
            return np.array(value["data"], copy=True)
        if tag == "wp_struct":
            wp_cls = getattr(wp, value["name"])
            return wp_cls(*value["values"])
        if tag == "static_frame":
            from sim.objects.obj import StaticFrame  # noqa: PLC0415

            return StaticFrame(
                value["owner"],
                value["label"],
                tuple(value["pose"]),
                tuple(value["center"]),
                float(value["mass"]),
                tuple(value["shapes"]),
            )
        if tag == "motion_window":
            cls = importlib.import_module("bench.core.verify").MotionWindow
            obj = cls.__new__(cls)
            obj.__dict__.update(decode_checkpoint_value(value["attrs"]))
            return obj
        if tag == "dataclass":
            cls = _resolve_dataclass(value["module"], value["qualname"])
            kwargs = {k: decode_checkpoint_value(v) for k, v in value["fields"].items()}
            return cls(**kwargs)
        raise ValueError(f"Unknown checkpoint value tag: {tag!r}")
    return value


_LAZY_COUPLED_PREFIXES = ("observables.contacts.", "mpm.last_step.")
_LAZY_COUPLED_EXACT = frozenset({"mpm.held_wrench"})


def _is_lazy_coupled_key(key: str) -> bool:
    return (
        key in _LAZY_COUPLED_EXACT
        or key.startswith(_LAZY_COUPLED_PREFIXES)
        or (key.startswith("mpm.entry.") and key.endswith(".collider_ids"))
    )


def _array_shape(array) -> tuple[int, ...]:
    if isinstance(array, wp.array):
        return array.numpy().shape
    return array.shape


def _check_supported(physics):
    rigid = physics.rigid_solver
    if (
        not isinstance(rigid, newton.solvers.SolverMuJoCo)
        or physics.fabric is not None
        or physics.cloths
        or physics.external_forces is not None
    ):
        raise NotImplementedError("Snapshots require MuJoCo without cloth or external force callbacks")


def _collect_array_targets(physics, *, mpm=None) -> dict[str, object]:
    targets: dict[str, object] = {}

    def add(key, array):
        if array is not None:
            targets[key] = array

    def add_pairs(pairs):
        for key, array in pairs:
            if array is not None:
                targets[key] = array

    for name, array in frame_arrays(physics):
        add(f"frame.{name}", array)
    add_pairs(_walk_arrays(physics.control, "control"))
    add_pairs(_walk_arrays(physics.state_0, "state_0"))
    add_pairs(_walk_arrays(physics.state_1, "state_1"))
    for name in _NEWTON_MODEL:
        add(f"model.{name}", getattr(physics.model, name, None))
    add_pairs(_named_keyed_arrays(physics.model.mujoco, "model.mujoco", ("equality_constraint_polycoef",)))
    if physics.cut_solvers:
        add_pairs(
            _named_keyed_arrays(
                physics.model, "model", ("shape_scale", "body_mass", "body_com", "body_inertia")
            )
        )
        add_pairs(_named_keyed_arrays(physics.model.mujoco, "model.mujoco", ("gravcomp",)))

    observables = physics.rigid_observables
    add_pairs(_walk_arrays(physics.contacts, "contacts"))
    add_pairs(_walk_arrays(observables, "observables"))
    # Coupled solvers may publish rigid contacts from a separate solver-entry buffer.
    if observables.contacts is not None and observables.contacts is not physics.contacts:
        add_pairs(_walk_arrays(observables.contacts, "observables.contacts"))
    add_pairs(_named_keyed_arrays(physics, "physics", ("contact_history", "history_cursor")))
    if physics.contact_sensor is not None:
        add_pairs(_walk_arrays(physics.contact_sensor, "contact_sensor"))
    if physics.history_sensor is not None:
        add_pairs(_walk_arrays(physics.history_sensor, "history_sensor"))
    if physics.display_state is not None:
        add_pairs(_walk_arrays(physics.display_state, "display_state"))

    rigid = physics.rigid_solver
    native = rigid.use_mujoco_cpu
    add_pairs(
        _named_keyed_arrays(rigid.mj_model if native else rigid.mjw_model, "mujoco.model", _MUJOCO_MODEL)
    )
    if not native:
        add_pairs(_named_keyed_arrays(rigid.mjw_data, "mujoco.data", _MUJOCO_DATA))
        add_pairs(_walk_arrays(rigid.mjw_data.contact, "mujoco.data.contact"))
        add_pairs(_named_keyed_arrays(rigid.mjw_data, "mujoco.data", ("nacon", "ncollision")))
        add_pairs(_named_keyed_arrays(rigid, "rigid", _CONTACT_CONVERSION_ARRAYS))
        if rigid.enable_sleeping:
            add_pairs(_walk_arrays(rigid.mjw_data, "mujoco.data"))
            add_pairs(_walk_arrays(rigid.mjw_data.efc, "mujoco.data.efc"))

    if physics.particle_groups:
        fluid = mpm.solver if mpm is not None else physics.solver.solver("fluid")
        last_step = mpm.last_step if mpm is not None else fluid._last_step_data
        held_wrench = mpm.held_wrench if mpm is not None else getattr(fluid, "held_wrench", None)
        for name, array in particle_frame_arrays(physics):
            add(f"particle.{name}", array)
        add_pairs(_named_keyed_arrays(fluid.model, "mpm.model", ("particle_flags",)))
        add_pairs(_mpm_history_arrays(last_step, held_wrench, physics.solver))
        for entry in physics.solver.entry_names():
            add_pairs(_walk_arrays(physics.solver.entry_state(entry, "input"), f"mpm.entry.{entry}.input"))
            add_pairs(_walk_arrays(physics.solver.entry_state(entry, "output"), f"mpm.entry.{entry}.output"))

    for idx, behavior in enumerate(physics.behaviors):
        prefix = f"behavior.{idx}.{behavior.obj.name}.array"
        for arr_name, array in behavior.recording_arrays():
            add(f"{prefix}.{arr_name}", array)

    return targets


def _collect_field_targets(physics) -> dict[str, tuple[object, str]]:
    targets: dict[str, tuple[object, str]] = {}
    for name in _PHYSICS_FIELDS:
        if hasattr(physics, name):
            targets[f"physics.{name}"] = (physics, name)
    rigid = physics.rigid_solver
    for name in ("_step", "_last_contacts_id", "_last_rigid_contact_max"):
        targets[f"rigid.{name}"] = (rigid, name)
    if physics.particle_groups:
        fluid = physics.solver.solver("fluid")
        if physics.mpm_stride is not None:
            targets["mpm.fluid.phase"] = (fluid, "phase")
        targets["mpm.solver._entry_output_state_valid"] = (physics.solver, "_entry_output_state_valid")
    for idx, behavior in enumerate(physics.behaviors):
        prefix = f"behavior.{idx}.{behavior.obj.name}"
        for path, owner, name in _behavior_field_targets(behavior):
            targets[f"{prefix}.{path}"] = (owner, name)
    return targets


def _behavior_field_targets(behavior):
    for path in dict.fromkeys((*behavior.recording_fields, *behavior.snapshot_fields)):
        parent, _, name = path.rpartition(".")
        owner = attrgetter(parent)(behavior) if parent else behavior
        descriptor = getattr_static(owner, name, None)
        if (
            path not in behavior.snapshot_fields
            and isinstance(descriptor, property)
            and descriptor.fset is None
        ):
            # Getter-only published values are recomputed from the restored mechanism state.
            continue
        yield path, owner, name


def _mpm_history_arrays(last_step, held_wrench, coupling):
    pairs = ()
    if last_step is not None:
        pairs += _walk_arrays(last_step, "mpm.last_step")
        for idx, array in enumerate(last_step.gimp_stress or ()):
            pairs += ((f"mpm.last_step.gimp_stress.{idx}", array),)
        for field_name in ("ws_impulse_field", "ws_stress_field"):
            field = getattr(last_step, field_name, None)
            if field is not None:
                pairs += ((f"mpm.last_step.{field_name}.dof_values", field.dof_values),)
    if held_wrench is not None:
        pairs += (("mpm.held_wrench", held_wrench),)
    for idx, mapping in enumerate(coupling._proxy_mappings):
        pairs += _named_keyed_arrays(
            mapping, f"mpm.proxy_mapping.{idx}", ("coupling_forces", "coupling_forces_previous")
        )
    for idx, mapping in enumerate(coupling._proxy_particle_mappings):
        pairs += _named_keyed_arrays(
            mapping, f"mpm.proxy_particle_mapping.{idx}", ("coupling_forces", "coupling_forces_previous")
        )
    return pairs


def _walk_arrays(owner, prefix):
    pairs = ()
    for name, value in vars(owner).items():
        key = f"{prefix}.{name}"
        if isinstance(value, wp.array):
            pairs += ((key, value),)
        elif isinstance(value, newton.Model.AttributeNamespace):
            pairs += _walk_arrays(value, key)
    return pairs


def _named_keyed_arrays(owner, prefix, names):
    return tuple(
        (f"{prefix}.{name}", value)
        for name in names
        if isinstance(value := getattr(owner, name, None), (wp.array, np.ndarray))
    )


def _resolve_dataclass(module_name: str, qualname: str):
    if not module_name.startswith(("sim.", "bench.")):
        raise ValueError(f"Refusing to deserialize dataclass from untrusted module {module_name!r}")
    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not (isinstance(obj, type) and is_dataclass(obj)):
        raise ValueError(f"{module_name}.{qualname} is not a dataclass")
    return obj


def _resolve_enum(module_name: str, qualname: str):
    if not module_name.startswith(("sim.", "bench.")):
        raise ValueError(f"Refusing to deserialize enum from untrusted module {module_name!r}")
    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not (isinstance(obj, type) and issubclass(obj, Enum)):
        raise ValueError(f"{module_name}.{qualname} is not an Enum")
    return obj


def _copy_value(value):
    if isinstance(value, wp.array):
        return value.numpy().copy()
    if hasattr(value, "detach"):
        return value.detach().clone()
    if hasattr(type(value), "_wp_scalar_type_"):
        return type(value)(*value)
    return deepcopy(value)


def _copy_mpm_history(history):
    if history is None:
        return None
    # Keep the FEM spaces of the saved grid. Rebinding a field during a later
    # step mutates the field object, so copy the wrapper and snapshot its DOFs.
    result = copy(history)
    result.ws_impulse_field = copy(history.ws_impulse_field)
    result.ws_stress_field = copy(history.ws_stress_field)
    return result
