"""Load an immutable task definition from authored YAML or a frozen EmbodiGrade task directory.

Holds the robot, objects, environment, physics and control rates, solver settings, scoring input and limits.
Env builds the physics and render scenes from it; Task.load_all / make_task load it.
"""

import json
import shutil
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from fcntl import LOCK_EX, flock
from hashlib import blake2b, sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from zipfile import ZipFile

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom

from bench.core.layout import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_PHYSICS_HZ,
    DEFORMABLE_SOLVERS,
    MUJOCO_SOLVERS,
    Layout,
    read_deformable_solver,
    room_behavior_variants,
)
from bench.core.paths import task_configs
from sim.objects.obj import Obj, SceneLiquid, SceneObject, scene_object
from sim.objects.package import USD_ENTRY, read_manifest
from sim.objects.registry import OBJECTS, parse_joint_properties
from sim.physics.solvers.fluid import MPM_CRITICAL_FRACTION, MPM_STRAIN_BASIS, validate_mpm_config
from sim.physics.solvers.rigid import RIGID_SOLVERS
from sim.render import Light
from sim.render.sensors import Camera
from sim.robots import Part, Robot
from sim.robots.dynamics import WholeBodySettings
from sim.robots.manifest import (
    ROBOT_MANIFEST,
    IKPosture,
    PostureBound,
    parse_ik_posture,
    read_robot_manifest,
)
from sim.utils import ASSETS, REPO, freeze, get
from sim.utils.artifact_cache import file_digest
from sim.utils.geometry import IDENTITY
from sim.world.scene_graph import _compose, _relative, _usd_pose

STATE = "studio_state"
INSTANCE = "studio_instance"
FROZEN_STATE = "eva_task"
STUDIO_RUNTIME = "studio_runtime"
OPENING_CACHE = (REPO / "cache" / "openings" / "utf8").resolve()
BEHAVIOR_DIGESTS = frozenset(
    line.split()[0] for line in Path(__file__).with_name("behavior.sha256").read_text().splitlines() if line
)
DEFAULT_GROUND = Obj(
    "ground", size=(12.0, 12.0, 0.08), pose=(0, 0, -0.04, *IDENTITY[3:]), friction=(0.85, 0.7)
)


@dataclass(frozen=True)
class CuttingConfig:
    """Source mesh index, physical tool and board, and the seam release tolerances."""

    knife: str
    board: str
    food_manifest: Path
    board_size: tuple[float, float, float]
    plane_tolerance: float
    blade_alignment_deg: float
    depth_below_center: float
    piece_settle_speed: float
    cutting_radius: float
    press_max_vertical_speed: float
    rail_height: float


@dataclass(frozen=True, kw_only=True)
class DeformableSettings:
    """Options shared by the scene metadata and the runtime deformable solver."""

    deformable_solver: str = "vbd"
    deformable_one_way: bool = False
    deformable_iterations: int | None = None
    deformable_block_initialization: bool = False
    deformable_self_contact_passes: int = 2
    deformable_self_contact_capacity: tuple[int, int] | None = None
    deformable_contact_cache: bool = False

    def deformable_config(self):
        """Serialize the deformable settings for an opening or a scene snapshot."""
        return {option.name: getattr(self, option.name) for option in fields(DeformableSettings)}


@dataclass(frozen=True)
class Task(DeformableSettings):
    """Describe a simulation case and its verification inputs. Nonpositive frame limits are unbounded."""

    id: str = field(metadata={"scene": False})
    prompt: str = field(metadata={"scene": False})
    robot: Robot
    success_func: str = field(metadata={"scene": False})
    success_params: tuple = field(default=(), metadata={"scene": False})
    scoring_path: Path | None = field(default=None, metadata={"scene": False}, kw_only=True)
    max_sim_steps: int = field(default=1800, metadata={"scene": False})
    physics_hz: float = DEFAULT_PHYSICS_HZ
    solver: str = "mujoco"
    iterations: int = 20
    contact_stiffness: float = 1e6
    contact_damping: float = 2000.0
    control_hz: float = DEFAULT_CONTROL_HZ
    tags: tuple = field(default=(), metadata={"scene": False})
    background: tuple | None = None
    lights: tuple[Light, ...] = ()
    ground: Obj | None = None
    fixtures: tuple[Obj, ...] = ()
    objects: tuple[Obj, ...] = ()
    groups: tuple[Obj, ...] = ()
    liquids: tuple[Obj, ...] = ()
    state_noise: tuple = field(default=(0.0, 0.0, 0), metadata={"scene": False})
    visual_cue: tuple = field(default=(), metadata={"scene": False})
    layout_index: int = field(default=0, metadata={"scene": False})
    rigid_groups: tuple = ()
    use_mujoco_contacts: bool = True
    prefer_native_mujoco_cpu: bool | None = None
    mujoco_solver: str | None = field(default=None, kw_only=True)
    soft_contact_max: int | None = None
    mpm_hz: float | None = None
    mpm_project_outside: bool = True
    mpm_iterations: int = 50
    mpm_strain_basis: str | None = None
    mpm_critical_fraction: float | None = None
    mpm_volume_recovery_time: float | None = field(default=None, kw_only=True)
    mpm_integration_scheme: str | None = field(default=None, kw_only=True)
    scene_usd: Path | None = None
    scene_prim: str | None = None
    scene_shared: tuple[str, ...] = ()
    room_variants: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = field(default=(), kw_only=True)
    room_behaviors: tuple[Obj, ...] = field(default=(), kw_only=True)
    cutting: CuttingConfig | None = None
    reference_image: Path | None = field(default=None, metadata={"scene": False})
    mobile_manipulation: bool = field(default=False, metadata={"scene": False}, kw_only=True)

    # Positive MuJoCo solref: time constant in seconds and dimensionless damping ratio.
    contact_solref: tuple[float, float] | None = None
    contact_history_links: tuple[tuple[str, str], ...] = ()
    ccd_tolerance: float | None = None
    enable_sleeping: bool = False
    center_free_joints: bool = False
    component_poses: tuple[tuple[str, tuple[float, ...]], ...] = ()
    attached_link_poses: tuple[tuple[str, tuple[float, ...]], ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if self.mobile_manipulation and self.robot.planar_base is None:
            raise ValueError(f"{self.id}: mobile_manipulation requires a controlled planar base")
        if self.deformable_solver not in DEFORMABLE_SOLVERS:
            raise ValueError(f"unknown deformable solver: {self.deformable_solver}")
        for name in ("deformable_one_way", "deformable_contact_cache", "deformable_block_initialization"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.deformable_block_initialization and self.deformable_solver != "vbd":
            raise ValueError("deformable_block_initialization requires VBD")
        if type(
            self.deformable_self_contact_passes
        ) is not int or self.deformable_self_contact_passes not in (
            1,
            2,
        ):
            raise ValueError("deformable_self_contact_passes must be one or two")
        if self.deformable_iterations is not None and (
            type(self.deformable_iterations) is not int or self.deformable_iterations <= 0
        ):
            raise ValueError("deformable_iterations must be a positive integer")
        if (capacity := self.deformable_self_contact_capacity) is not None and (
            not isinstance(capacity, tuple)
            or len(capacity) != 2
            or any(type(value) is not int or value <= 0 for value in capacity)
        ):
            raise ValueError("deformable_self_contact_capacity requires positive vertex and edge capacities")
        if self.deformable_solver == "nedo" and self.solver != "mujoco":
            raise ValueError("nedo requires a MuJoCo rigid solver")
        if self.mujoco_solver is not None:
            if not isinstance(self.mujoco_solver, str) or self.mujoco_solver not in MUJOCO_SOLVERS:
                raise ValueError(f"mujoco_solver must be one of {MUJOCO_SOLVERS}, got {self.mujoco_solver!r}")
            if self.solver != "mujoco":
                raise ValueError("mujoco_solver requires a MuJoCo rigid solver")
        if self.soft_contact_max is not None and (
            type(self.soft_contact_max) is not int or self.soft_contact_max <= 0
        ):
            raise ValueError("soft_contact_max must be a positive integer")
        if isinstance(self.mpm_critical_fraction, bool):
            raise ValueError("mpm_critical_fraction must be between 0 and 1")
        validate_mpm_config(
            scheduled=self.mpm_hz is not None,
            integration_scheme=self.mpm_integration_scheme,
            strain_basis=self.mpm_strain_basis,
            critical_fraction=self.mpm_critical_fraction,
        )
        if self.contact_solref is not None and (
            self.solver != "mujoco"
            or len(self.contact_solref) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
                for value in self.contact_solref
            )
        ):
            raise ValueError("contact_solref requires MuJoCo and a positive time constant and damping ratio")
        rates = (self.physics_hz, self.control_hz)
        if self.mpm_hz is not None:
            rates += (self.mpm_hz,)
        if any(isinstance(hz, bool) or not isfinite(hz) or hz <= 0 for hz in rates):
            raise ValueError("Simulation rates (Hz) must be finite and positive")
        if not (self.physics_hz / self.control_hz).is_integer() or self.physics_hz < self.control_hz:
            raise ValueError("Physics rate (Hz) must be an integer multiple of the control rate")
        if self.mpm_hz is not None and not (
            self.control_hz <= self.mpm_hz <= self.physics_hz
            and (self.mpm_hz / self.control_hz).is_integer()
            and (self.physics_hz / self.mpm_hz).is_integer()
        ):
            raise ValueError(
                "MPM rate (Hz) must divide the physics rate and be a multiple of the control rate"
            )

    @property
    def params(self):
        """Return the immutable verification parameters."""
        return self.success_params

    @property
    def condition_params(self):
        """Return condition parameters, omitting internal verification inputs."""
        return tuple((name, value) for name, value in self.params if not name.startswith("_"))

    @classmethod
    def load(cls, path, case_id):
        return next(t for t in cls.load_all(Path(path).resolve()) if t.case_id == case_id)

    @classmethod
    def load_all(cls, path, *, source=None, validation_split=None):
        """Load frozen tasks or expand an in-memory layout from the authoring tools."""
        path = Path(path)
        if path.is_dir():
            package = path / "task.toml"
            if not package.is_file():
                return tuple(task for config in task_configs(path) for task in cls.load_all(config))
            path = package
        if path.suffix == ".toml":
            package = TaskPackage.read(path, source=source)
            return tuple(package.task(index) for index in range(len(package.layout_uids)))
        if source is None:
            raise ValueError(f"Select a frozen task.toml or a suite directory: {path}")
        layout = Layout(path, source=source, validation_split=validation_split)
        return tuple(
            make_task(scene, index, layout.control_hz)
            for scene in layout.scenes
            for index in range(len(scene.layouts))
        )

    @property
    def case_id(self):
        return f"{self.id}/{self.layout_index}" if self.layout_index else self.id

    def scene_key(self):
        """Only changes requiring a new physics model or render stage belong here."""
        return tuple(getattr(self, spec.name) for spec in fields(Task) if spec.metadata.get("scene", True))

    def with_object_scope(self, scope, overrides=()):
        decisions = {entry.name: entry.fixed for entry in scope}
        manual = dict(overrides)

        def apply(obj):
            if obj.name in manual:
                return replace(obj, fixed=obj.fixed and obj.kind == "articulation", frozen=manual[obj.name])
            return replace(obj, frozen=True) if decisions.get(obj.name) else obj

        return replace(
            self, objects=tuple(map(apply, self.objects)), fixtures=tuple(map(apply, self.fixtures))
        )

    @property
    def all_objects(self):
        return self.objects + self.fixtures

    def object(self, name):
        return next(o for o in (*self.all_objects, *self.room_behaviors) if o.name == name)

    @property
    def image_sensors(self):
        return self.robot.cameras


@dataclass(frozen=True)
class OpeningAsset:
    package: Path
    usd: Path | None


@dataclass(frozen=True)
class TaskPackage:
    path: Path
    config: dict
    opening: Path
    instruction: str

    @classmethod
    def read(cls, path, *, source=None):
        path = Path(path).resolve()
        text = path.read_text() if source is None else source
        config = tomllib.loads(text)
        opening = package_path(path.parent, config["environment"]["scene"])
        if opening.suffix != ".usdz":
            raise ValueError(f"Expected one USDZ opening: {opening}")
        return cls(path, config, opening, (path.parent / "instruction.md").read_text())

    @property
    def rubrics_path(self):
        name = self.config.get("verifier", {}).get("rubrics")
        return package_path(self.path.parent, name) if name else None

    @property
    def layout_uids(self):
        if "layouts" in self.config:
            return tuple(layout["uid"] for layout in self.config["layouts"])
        return (self.config["task"]["opening_revision"],)

    def delay(self, index):
        if "layouts" in self.config and (delay := self.config["layouts"][index].get("action_delay")):
            return json.loads(delay)
        return None

    @property
    def files(self):
        root = self.path.parent
        names = {self.path, self.opening, root / "instruction.md"}
        for directory in ("resources", "tests"):
            entries = (root / directory).rglob("*")
            names.update(path for path in entries if path.is_file() and "__pycache__" not in path.parts)
        return tuple(sorted(path.relative_to(root) for path in names))

    @property
    def fingerprint(self):
        content = [
            (name.as_posix(), file_digest(package_path(self.path.parent, name))) for name in self.files
        ]
        return blake2b(json.dumps(content, separators=(",", ":")).encode(), digest_size=32).hexdigest()

    def copy_to(self, destination, *, solution=None):
        """Install a complete package atomically, allowing a retry of the same exact version."""
        destination = Path(destination)
        config = destination / self.path.name
        fingerprint = self.fingerprint
        solution_ref = Path("solution/trajectory.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            with TemporaryDirectory(prefix=".task-", dir=destination.parent) as temporary:
                staged = Path(temporary) / "task"
                for name in self.files:
                    source = package_path(self.path.parent, name)
                    output = staged / name
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, output)
                if solution is not None:
                    target = staged / solution_ref
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(solution, target)
                if TaskPackage.read(staged / self.path.name).fingerprint != fingerprint:
                    raise ValueError(f"Task package changed while copying: {self.path.parent}")
                try:
                    staged.rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
                else:
                    return config
        installed = TaskPackage.read(config)
        installed_solution = destination / solution_ref
        if installed.fingerprint != fingerprint or (
            solution is not None
            and (not installed_solution.is_file() or file_digest(installed_solution) != file_digest(solution))
        ):
            raise FileExistsError(f"A different task is already installed at {destination}")
        return config

    @property
    def resources(self):
        root = Path("resources")
        names = self.config["environment"].get("resources", ())
        for name in names:
            if Path(name).parent != root:
                raise ValueError(f"Solver resource must be a file under {root}: {name}")
        return tuple(package_path(self.path.parent, name) for name in names)

    def task(self, index=0):
        if not 0 <= index < len(self.layout_uids):
            raise IndexError(index)
        config = self.config
        rates = config.get("evaluation", {})
        control_hz = rates.get("control_hz", DEFAULT_CONTROL_HZ)
        physics_hz = rates.get("physics_hz", DEFAULT_PHYSICS_HZ)
        env_cfg = config.get("environment", {})
        deformable_overrides = read_deformable_settings(env_cfg, str(self.path))
        solver_overrides = {
            key: env_cfg[key]
            for key in (
                "mujoco_solver",
                "soft_contact_max",
                "mpm_hz",
                "mpm_iterations",
                "mpm_project_outside",
                "mpm_strain_basis",
                "mpm_critical_fraction",
                "mpm_volume_recovery_time",
                "mpm_integration_scheme",
            )
            if key in env_cfg
        }
        base = _unpack_opening(self.opening)
        path = base / ("scene.usd" if index == 0 else f"scene-{index}.usd")
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise ValueError(f"Missing USD opening layer {path.name} in {self.opening}")
        if "layouts" in config:
            state = _decode_frozen(json.loads(layer.customLayerData[FROZEN_STATE]), self.path.parent, base)
            state["solver"] = read_rigid_solver(state, str(path))
            state.pop("rigid_solver", None)
            state.update(read_deformable_settings(state, str(path)) | deformable_overrides)
            # Validate raw serialized MPM pressure field types before any legacy migration
            # so invalid values (such as JSON booleans where True == 1.0) are never masked.
            raw_cf = state.get("mpm_critical_fraction")
            if raw_cf is not None and (
                isinstance(raw_cf, bool)
                or type(raw_cf) not in (int, float)
                or not isfinite(raw_cf)
                or not 0.0 <= raw_cf <= 1.0
            ):
                raise ValueError(f"{self.path}: mpm_critical_fraction must be between 0 and 1")
            raw_basis = state.get("mpm_strain_basis")
            if raw_basis is not None and (not isinstance(raw_basis, str) or not raw_basis.strip()):
                raise ValueError(f"{self.path}: mpm_strain_basis must name a Newton strain basis")
            # Legacy frozen eva_task payloads predating `mpm_integration_scheme` always
            # serialized old Task defaults ("P0", 1.0) on scheduled-MPM tasks because Task
            # had no `None` sentinel or `mpm_integration_scheme` field yet. Migrate only
            # those unversioned legacy scheduled payloads (no `mpm_integration_scheme` key
            # in frozen state, `mpm_hz` already set in frozen state, and TOML override
            # omitted or selecting the equivalent `"pic"` scheme); never rewrite
            # current-format scheduled payloads or full-rate states overridden to
            # scheduled PIC by task.toml.
            if (
                "mpm_integration_scheme" not in state
                and solver_overrides.get("mpm_integration_scheme") in (None, "pic")
                and state.get("mpm_hz") is not None
                and raw_basis == MPM_STRAIN_BASIS
                and raw_cf is not None
                and not isinstance(raw_cf, bool)
                and raw_cf == MPM_CRITICAL_FRACTION
            ):
                state["mpm_strain_basis"] = None
                state["mpm_critical_fraction"] = None
            state.update(solver_overrides)
            validate_mpm_config(
                scheduled=state.get("mpm_hz") is not None,
                integration_scheme=state.get("mpm_integration_scheme"),
                strain_basis=state.get("mpm_strain_basis"),
                critical_fraction=state.get("mpm_critical_fraction"),
                context=str(self.path),
            )
            for option in fields(DeformableSettings):
                state.pop(option.name.replace("deformable_", "cloth_", 1), None)
            state.update(control_hz=control_hz, physics_hz=physics_hz)
            state["max_sim_steps"] = rates.get("max_sim_steps", -1)
            return Task(
                **state,
                id=config["task"]["id"],
                prompt=self.instruction,
                scoring_path=self.rubrics_path,
            )
        opening = read_scene(path)
        state, placements = opening["state"], opening["instances"]
        runtime = json.loads(layer.customLayerData[STUDIO_RUNTIME])
        if state["revision"] != config["task"]["opening_revision"]:
            raise ValueError("Task and environment revisions do not match.")
        assets = {
            key: OpeningAsset(
                package_path(base, row["package"]),
                package_path(base, row["usd"]) if row.get("usd") else None,
            )
            for key, row in runtime["assets"].items()
        }
        robot = next(item for item in placements if item["kind"] == "robot")
        robot_asset = assets[asset_key("robot", robot["asset_id"], robot["asset_revision"])]
        model = opening_robot(
            robot["asset_id"],
            robot["pose"],
            robot.get("mobile", False),
            robot.get("joints", ()),
            robot_asset.package,
        )
        overrides = runtime.get("object_overrides", {})
        objects, poses = [], {"world": IDENTITY, "room": IDENTITY, "ground": IDENTITY, "robot": robot["pose"]}
        for row in placements:
            if row["kind"] != "object":
                continue
            instance = row["instance_id"]
            asset = assets[asset_key("object", row["asset_id"], row["asset_revision"])]
            poses[instance] = row["pose"]
            body = scene_object(
                opening_object(
                    asset,
                    instance,
                    pose=row["pose"],
                    fixed=row.get("fixed", False),
                    scale=row["scale"],
                    joint_positions=tuple(map(tuple, row.get("joints", ()))),
                    behavior_params=row.get("behavior_params", {}),
                    material_preset=row.get("material_preset"),
                )
            )
            if instance in overrides:
                body = replace(
                    body,
                    usd_path=package_path(base, overrides[instance]),
                    package_usd_path=body.usd_path,
                )
            objects.append(body)
        room_path = runtime.get("room_usd")
        room = package_path(base, room_path) if room_path else None
        room_prim = runtime.get("room_prim")
        if room and state["liquids"]:
            stage = Usd.Stage.Open(str(path))
            furniture = stage.GetPrimAtPath("/Scene/Room").GetChild("furniture")
            transforms = UsdGeom.XformCache()
            if furniture:
                poses.update(
                    (f"room/{child.GetName()}", _usd_pose(transforms.GetLocalToWorldTransform(child)))
                    for child in furniture.GetChildren()
                )
        mechanisms = tuple(
            scene_object(
                opening_object(
                    assets[asset_key("object", row["object_id"], row["revision"])],
                    row["fixture_id"],
                    fixed=True,
                    behavior_params=dict(row["behavior_params"]),
                )
            )
            for row in state["room_mechanisms"]
        )
        mpm_hz = solver_overrides.get("mpm_hz", state.get("mpm_hz"))
        mpm_integration_scheme = solver_overrides.get(
            "mpm_integration_scheme", state.get("mpm_integration_scheme")
        )
        mpm_strain_basis = solver_overrides.get("mpm_strain_basis", state.get("mpm_strain_basis"))
        mpm_critical_fraction = solver_overrides.get(
            "mpm_critical_fraction", state.get("mpm_critical_fraction")
        )
        validate_mpm_config(
            scheduled=mpm_hz is not None,
            integration_scheme=mpm_integration_scheme,
            strain_basis=mpm_strain_basis,
            critical_fraction=mpm_critical_fraction,
            context=str(self.path),
        )
        return Task(
            id=config["task"]["id"],
            prompt=self.instruction,
            robot=model,
            success_func=config["verifier"]["name"],
            success_params=freeze(config["verifier"].get("params", {})),
            scoring_path=self.rubrics_path,
            control_hz=control_hz,
            physics_hz=physics_hz,
            max_sim_steps=rates.get("max_sim_steps", -1),
            solver=read_rigid_solver(state, str(path)),
            **(read_deformable_settings(state, str(path)) | deformable_overrides),
            mujoco_solver=solver_overrides.get("mujoco_solver", state.get("mujoco_solver")),
            soft_contact_max=solver_overrides.get("soft_contact_max", state.get("soft_contact_max")),
            mpm_hz=mpm_hz,
            mpm_project_outside=solver_overrides.get(
                "mpm_project_outside", state.get("mpm_project_outside", Task.mpm_project_outside)
            ),
            mpm_iterations=solver_overrides.get(
                "mpm_iterations", state.get("mpm_iterations", Task.mpm_iterations)
            ),
            mpm_strain_basis=mpm_strain_basis,
            mpm_critical_fraction=mpm_critical_fraction,
            mpm_volume_recovery_time=solver_overrides.get(
                "mpm_volume_recovery_time", state.get("mpm_volume_recovery_time")
            ),
            mpm_integration_scheme=mpm_integration_scheme,
            mobile_manipulation=robot.get("mobile", False),
            scene_usd=room,
            scene_prim=room_prim,
            ground=None if room else DEFAULT_GROUND,
            objects=tuple(objects),
            room_behaviors=mechanisms,
            liquids=tuple(
                Obj.from_liquid(
                    SceneLiquid(**(row | {"additional_regions": ()})),
                    lambda name: Obj(name, pose=poses[name]),
                )
                for row in state["liquids"]
            ),
            room_variants=tuple(
                (row["fixture_id"].removeprefix("room/"), tuple(map(tuple, row["variants"])))
                for row in state["room_mechanisms"]
            ),
        )


def make_task(scene, layout_index, control_hz=DEFAULT_CONTROL_HZ, *, physics_hz=None):
    """Freeze one authored layout before Newton scene construction."""
    scene = scene.select_layout(layout_index)
    environment = scene.environment
    robot = Robot.load(scene.robot_preset, scene.robot_base, mobile=scene.robot_mobile)
    if scene.robot_controller is not None:
        robot = robot.replace(controller=scene.robot_controller)
    robot = robot.with_camera_offsets(environment.get("camera_overrides", {}))
    hulls = tuple(environment.get("robot_convex_hull_links", ()))
    finger_sections = tuple(environment.get("robot_finger_section_z", ()))
    if hulls or finger_sections:
        robot = robot.replace(
            parts=tuple(
                replace(
                    part,
                    convex_hull_links=hulls,
                    particle_box_sections=tuple(
                        (link, finger_sections)
                        for gripper in robot.parts
                        if gripper.parent == part.name
                        for link in gripper.fingers
                    )
                    if finger_sections
                    else (),
                )
                if part.kind == "arm"
                else part
                for part in robot.parts
            )
        )
    layout = scene.layouts[layout_index]
    initial = layout.robot_qpos
    if initial:
        for name, values in initial:
            part = next((p for p in robot.parts if p.name == name), None)
            if part is None or len(values) != part.action_dim:
                raise ValueError(f"{scene.task_id}: invalid robot_qpos for {robot.id}.{name}")
            if part.kind == "gripper" and not 0 <= values[0] <= 1:
                raise ValueError(f"{scene.task_id}: {name} opening must be between 0 and 1")
        robot = robot.replace(
            parts=tuple(replace(p, initial_qpos=get(initial, p.name, p.initial_qpos)) for p in robot.parts)
        )
    ground = environment.get("ground")
    material = (ground or {}).get("material", {})
    background = environment.get("background")
    noise = environment.get("eval_perturbations", {}).get("state_noise", {})
    cue = scene.visual_cue
    groups = tuple((g.instance_id, g.member_ids) for g in scene.object_groups)
    members = tuple(
        scene_object(SceneObject(name, g.asset_id, pose=pose, asset_path=g.asset_path))
        for g in scene.object_groups
        for name, pose in zip(g.member_ids, g.member_poses, strict=True)
    )
    cutting = environment.get("cutting")
    if cutting is not None:
        cutting = CuttingConfig(
            **{
                **cutting,
                "food_manifest": REPO / cutting["food_manifest"],
                "board_size": tuple(cutting["board_size"]),
            }
        )
    fixtures = tuple(map(scene_object, scene.environment_objects))
    success_func = scene.success.get("func", "")
    task = Task(
        id=scene.task_id,
        prompt=scene.prompt,
        reference_image=scene.reference_image,
        robot=robot,
        mobile_manipulation=scene.mobile_manipulation,
        success_func=success_func,
        scoring_path=scene.scoring_path,
        success_params=freeze(scene.success.get("params", {})),
        max_sim_steps=scene.max_sim_steps,
        physics_hz=physics_hz if physics_hz is not None else scene.physics_freq,
        use_mujoco_contacts=environment.get("use_mujoco_contacts", Task.use_mujoco_contacts),
        prefer_native_mujoco_cpu=environment.get("prefer_native_mujoco_cpu"),
        mujoco_solver=environment.get("mujoco_solver"),
        ccd_tolerance=environment.get("ccd_tolerance"),
        enable_sleeping=environment.get("enable_sleeping", False),
        center_free_joints=environment.get("center_free_joints", False),
        component_poses=layout.component_poses,
        attached_link_poses=layout.attached_link_poses,
        contact_solref=tuple(environment["contact_solref"]) if "contact_solref" in environment else None,
        contact_history_links=tuple(tuple(link) for link in environment.get("contact_history_links", ())),
        deformable_solver=layout.cloth_solver,
        deformable_one_way=environment.get("cloth_one_way", False),
        deformable_iterations=environment.get("cloth_iterations"),
        deformable_block_initialization=environment.get("cloth_block_initialization", False),
        deformable_self_contact_passes=environment.get("cloth_self_contact_passes", 2),
        deformable_self_contact_capacity=(
            tuple(environment["cloth_self_contact_capacity"])
            if "cloth_self_contact_capacity" in environment
            else None
        ),
        deformable_contact_cache=environment.get("cloth_contact_cache", False),
        soft_contact_max=environment.get("soft_contact_max"),
        mpm_hz=environment.get("mpm_hz"),
        mpm_project_outside=environment.get("mpm_project_outside", True),
        mpm_iterations=environment.get("mpm_iterations", Task.mpm_iterations),
        mpm_strain_basis=environment.get("mpm_strain_basis"),
        mpm_critical_fraction=environment.get("mpm_critical_fraction"),
        mpm_volume_recovery_time=environment.get("mpm_volume_recovery_time"),
        mpm_integration_scheme=environment.get("mpm_integration_scheme"),
        control_hz=control_hz,
        cutting=cutting,
        layout_index=layout_index,
        rigid_groups=groups,
        liquids=tuple(Obj.from_liquid(liquid, scene.entity) for liquid in scene.liquids),
        objects=tuple(map(scene_object, scene.objects)) + members,
        fixtures=fixtures,
        scene_usd=Path(environment["scene_usd"]) if "scene_usd" in environment else None,
        scene_prim=environment.get("scene_prim"),
        scene_shared=tuple(environment.get("scene_shared", ())),
        room_variants=room_behavior_variants(environment),
        room_behaviors=tuple(
            _room_behavior(name, binding) for name, binding in environment.get("room_behaviors", {}).items()
        ),
        background=((REPO / Path(background["usd_path"])).resolve(), tuple(background.get("pose", IDENTITY)))
        if background
        else None,
        lights=tuple(
            Light(
                light["instance_id"],
                light["type"],
                tuple(light["pose"]),
                light["intensity"],
                tuple(light["color"]) if "color" in light else None,
                light.get("temperature"),
                light.get("radius"),
            )
            for light in environment.get("lights", ())
        ),
        ground=Obj(
            "ground",
            kind="ground",
            fixed=True,
            pose=tuple(ground["pose"]),
            size=tuple(ground["size"]),
            collision=ground.get("collision", True),
            visible=ground.get("visible", False),
            friction=(material.get("static_friction", 0.5), material.get("dynamic_friction", 0.35)),
            color=tuple(material["color"]) if "color" in material else None,
            roughness=material.get("roughness"),
        )
        if ground
        else None,
        state_noise=(
            noise.get("joint_sigma_rad", 0.0),
            noise.get("gripper_sigma_normalized", 0.0),
            noise.get("seed", 0),
        ),
        visual_cue=(cue.get("kind", "tabletop_ring"), cue["target"]) if cue and cue.get("target") else (),
    )

    layout = scene.layouts[layout_index]
    return task.with_object_scope(layout.object_scope, layout.fixed_overrides)


def read_deformable_settings(config, context):
    """Decode the deformable options present in an opening or an update."""
    options = {}
    for option in fields(DeformableSettings):
        name = option.name
        legacy = name.replace("deformable_", "cloth_", 1)
        if name not in config and legacy not in config:
            continue
        if name == "deformable_solver":
            options[name] = read_deformable_solver(config, context)
            continue
        if name in config and legacy in config and config[name] != config[legacy]:
            raise ValueError(f"{context} {name} conflicts with {legacy}")
        value = config.get(name, config.get(legacy))
        options[name] = (
            tuple(value) if name == "deformable_self_contact_capacity" and isinstance(value, list) else value
        )
    return options


def read_rigid_solver(config, context):
    """Read the rigid solver from a packaged scene configuration."""
    solver = config.get("rigid_solver", config.get("solver", "mujoco"))
    if "solver" in config and config["solver"] != solver:
        raise ValueError(f"{context} rigid_solver conflicts with solver")
    if solver not in RIGID_SOLVERS:
        raise ValueError(f"{context} rigid_solver must be mujoco or steel")
    return solver


def asset_key(kind, identity, revision):
    return f"{kind}:{identity}@{revision}"


_FROZEN_TYPES = {
    cls.__name__: cls
    for cls in (Obj, Part, IKPosture, PostureBound, Camera, Light, CuttingConfig, WholeBodySettings, Robot)
}


def package_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative path inside the task package: {relative}")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes task package: {relative}")
    return path


def opening_robot(preset, pose, mobile, joints, package):
    _opening_robot_manifest(package)
    model = Robot.load(preset, pose, mobile=mobile, package=package)
    if not joints:
        return model
    positions = dict(joints)
    parts = []
    for part in model.parts:
        keys = ("opening",) if part.kind == "gripper" else part.joints
        values = tuple(
            positions.pop(f"{part.name}/{joint}", value)
            for joint, value in zip(keys, part.initial_qpos, strict=True)
        )
        if part.kind == "gripper" and not 0 <= values[0] <= 1:
            raise ValueError("Gripper opening must be between 0 and 1.")
        parts.append(replace(part, initial_qpos=values))
    if positions:
        raise ValueError(f"Unknown robot joints: {', '.join(positions)}")
    return model.replace(parts=tuple(parts))


def validate_packaged_behavior(package, manifest):
    """Check executable code against the simulator's trust list, independent of the delivered task."""
    spec = manifest.get("behavior", {})
    if "template_asset" in spec:
        raise ValueError(f"{package}: missing packaged behavior implementation")
    if script := spec.get("script"):
        path = package_path(package, script)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest not in BEHAVIOR_DIGESTS:
            raise ValueError(f"Unreviewed packaged behavior: {path} (SHA-256 {digest})")


def opening_object(asset, instance_id, **options):
    manifest = read_manifest(asset.package)
    if isinstance(asset, OpeningAsset):
        if asset.usd != asset.package / USD_ENTRY or asset.package.name != manifest["id"]:
            raise ValueError(f"Invalid packaged object entry for {instance_id}: {asset.usd}")
        validate_packaged_behavior(asset.package, manifest)
    elif "script" in manifest.get("behavior", {}) and not asset.package.resolve().is_relative_to(ASSETS):
        raise ValueError("Authoring requires a reviewed repository behavior.")
    result = SceneObject(instance_id, manifest["id"], asset_path=asset.usd, **options)
    if result.behavior_type:
        for key in result.behavior_type.config_files:
            if key in result.behavior_params:
                path = asset.package / result.behavior_params[key]
                if not path.resolve().is_relative_to(asset.package.resolve()) or not path.is_file():
                    raise ValueError(f"Behavior file {key} must refer to a packaged dependency.")
                result.behavior_params[key] = str(path)
    return result


def read_scene(path):
    """Read poses and the locked bindings from the compiled USD opening."""
    try:
        stage = Usd.Stage.Open(str(path))
    except Tf.ErrorException as error:
        raise ValueError(f"Could not open the USD scene: {error}") from error
    root = stage.GetDefaultPrim() if stage else None
    if not root or str(root.GetPath()) != "/Scene" or not root.GetCustomDataByKey(STATE):
        raise ValueError("The USD stage requires the Studio /Scene root and opening metadata.")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("The USD opening must be Z-up and use metres.")
    cache = UsdGeom.XformCache()
    instances = []
    identities = set()
    for prim in studio_prims(root):
        value = json.loads(prim.GetCustomDataByKey(INSTANCE))
        path = str(prim.GetPath())
        identity = value["instance_id"]
        if identity in identities:
            raise ValueError(f"Duplicate scene instance ID: {identity}.")
        identities.add(identity)
        kind = value["kind"]
        if not (
            kind == "object"
            and path.startswith("/Scene/Objects/")
            or (identity, kind, path)
            in (
                ("room", "room", "/Scene/Room"),
                ("robot", "robot", "/Scene/Robot"),
            )
        ):
            raise ValueError(f"Invalid instance {identity} of kind {kind}.")
        matrix = cache.GetLocalToWorldTransform(prim)
        transform = Gf.Transform(matrix)
        pose = _usd_pose(matrix)
        if (offset := prim.GetCustomDataByKey("studio_actor_offset")) is not None:
            pose = _compose(pose, _relative(tuple(json.loads(offset)), IDENTITY))
        scale = tuple(transform.GetScale())
        if not np.isfinite((*pose, *scale)).all() or min(scale) <= 0:
            raise ValueError(f"Instance {identity} must have a finite pose and positive scale.")
        instances.append(value | {"pose": pose, "scale": scale, "prim_path": path})
    return {"state": json.loads(root.GetCustomDataByKey(STATE)), "instances": instances}


def studio_prims(root):
    return (prim for prim in Usd.PrimRange(root) if prim.HasCustomDataKey(INSTANCE))


def _opening_cache_key(opening):
    resolved = Path(opening).resolve()
    stat = resolved.stat()
    # Fall back to a content digest when a file was modified within the current second
    # on filesystems that round timestamps to whole seconds.
    if stat.st_ctime_ns // 1_000_000_000 >= time_ns() // 1_000_000_000:
        return file_digest(resolved)
    return f"stat-{stat.st_dev:x}-{stat.st_ino:x}-{stat.st_size:x}-{stat.st_mtime_ns:x}-{stat.st_ctime_ns:x}"


def _unpack_opening(opening):
    """Materialize a USDZ for the native importers that read regular files."""
    target = OPENING_CACHE / _opening_cache_key(opening)
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("ab") as lock:
        flock(lock, LOCK_EX)
        if target.is_dir():
            return target
        with (
            TemporaryDirectory(dir=target.parent, prefix=".opening-") as temporary,
            ZipFile(opening, metadata_encoding="utf-8") as archive,
        ):
            staged = Path(temporary) / "scene"
            for name in archive.namelist():
                relative = Path(name)
                if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Invalid USDZ member: {name}")
                destination = staged / relative
                if name.endswith("/"):
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output)
            package_path(staged, "scene.usd")
            staged.rename(target)
    return target


def _decode_frozen(value, root, opening):
    if isinstance(value, list):
        return tuple(_decode_frozen(item, root, opening) for item in value)
    if not isinstance(value, dict):
        return value
    if "$task_path" in value:
        return package_path(root, value["$task_path"])
    if "$text_task_path" in value:
        return str(package_path(root, value["$text_task_path"]))
    if "$opening_path" in value:
        return package_path(opening, value["$opening_path"])
    if "$text_opening_path" in value:
        return str(package_path(opening, value["$text_opening_path"]))
    if "$float32" in value:
        return tuple(map(np.float32, value["$float32"]))
    if "$type" in value:
        kind = _FROZEN_TYPES[value["$type"]]
        state = _decode_frozen(value["state"], root, opening)
        if kind is Camera:
            state["blur"] = 0.0
            state["noise_std"] = 0.0
        if kind is Obj and (mechanism := state.pop("behavior_type", None)):
            asset_path = state.get("package_usd_path") or state.get("usd_path")
            if (
                not isinstance(asset_path, Path)
                or not asset_path.is_relative_to(opening)
                or asset_path.parts[-3:] != (state["asset"], *Path(USD_ENTRY).parts)
            ):
                raise ValueError(f"Missing packaged behavior entry for {state['asset']!r}")
            package = asset_path.parent.parent
            validate_packaged_behavior(package, read_manifest(package))
            behavior = OBJECTS.get(state["asset"], path=asset_path).package(asset_path).behavior
            if behavior is None or behavior.mechanism != mechanism:
                raise ValueError(f"{state['asset']} no longer provides frozen behavior {mechanism!r}")
            state["behavior_type"] = behavior
        if kind is Robot:
            raw_parts = value["state"].get("parts", ())
            package = state.get("package")
            if (
                not isinstance(package, Path)
                or package.name != state["id"]
                or not package.is_relative_to(opening)
            ):
                raise ValueError(f"Missing robot package in opening for {state['id']!r}")
            state["parts"] = _migrate_legacy_ik_postures(package, state["parts"], raw_parts)
        return kind(**state)
    return {key: _decode_frozen(item, root, opening) for key, item in value.items()}


def _opening_robot_manifest(package):
    spec = read_robot_manifest(package)
    for key in ("source", "visual_usd"):
        if key in spec:
            package_path(package, spec[key])
    return spec


def _migrate_legacy_ik_postures(package, parts, raw_parts):
    """Populate preset IK postures only for legacy frozen parts serialized without the field."""
    spec = _opening_robot_manifest(package)
    if not parts or len(parts) != len(raw_parts):
        return parts
    if all(isinstance(raw, dict) and "ik_posture" in raw.get("state", {}) for raw in raw_parts):
        return parts
    migrated = []
    for part, raw in zip(parts, raw_parts, strict=True):
        if isinstance(raw, dict) and "ik_posture" not in raw.get("state", {}):
            entry = next((g for g in spec["parts"] if g["name"] == part.name), None)
            if (
                entry is not None
                and entry["kind"] == part.kind
                and tuple(entry.get("joints", ())) == part.joints
            ):
                posture = parse_ik_posture(
                    entry.get("ik_posture"), len(part.joints), package / ROBOT_MANIFEST, part.name
                )
                if posture is not None:
                    part = replace(part, ik_posture=posture)
        migrated.append(part)
    return tuple(migrated)


def _room_behavior(furniture, binding):
    name = f"room/{furniture}"
    asset = OBJECTS.get(binding["asset_id"])
    package = asset.package()
    if package.behavior is None:
        raise ValueError(f"{name}: {asset.asset_id} has no packaged behavior")
    overrides = parse_joint_properties(
        name,
        asset.load_type,
        binding.get("joint_properties", ()),
        location=f"{name}.joint_properties",
    )
    overridden_names = {prop.name for prop in overrides}
    overridden_joints = {joint for prop in overrides for joint in prop.joint_names}
    base = tuple(
        prop
        for prop in asset.joint_properties
        if prop.name not in overridden_names and not (set(prop.joint_names) & overridden_joints)
    )
    properties = (*base, *overrides)
    return Obj(
        name,
        asset=asset.asset_id,
        usd_path=asset.usd_path,
        kind=asset.load_type,
        fixed=True,
        behavior=package.behavior.mechanism,
        behavior_type=package.behavior,
        behavior_params=package.instance_params(name, binding.get("behavior_params", {})),
        physics=(("joint_properties", tuple(freeze(asdict(prop)) for prop in properties)),)
        if properties
        else (),
    )
