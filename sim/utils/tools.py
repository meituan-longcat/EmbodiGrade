"""Robot tools served by an active simulation environment over MCP."""

import base64
import inspect
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass, replace
from functools import partial
from io import BytesIO
from itertools import groupby, product, repeat
from math import ceil
from time import perf_counter
from typing import get_args
from uuid import uuid4

import newton
import numpy as np
import trimesh
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

from sim import Command, CommandType
from sim.objects.behaviors import DiscreteState
from sim.physics.usd import joint_index
from sim.render import draw_cue, make_renderer
from sim.render.sensors import select_cameras
from sim.robots.kinematics import (
    FailureKind,
    MotionFailure,
    MotionResult,
    RigidCollisionQuery,
    SceneCollisionOptions,
    body_meshes,
    simultaneous_collisions,
    world_goal,
)
from sim.robots.planar import PlanarMotion, base_path, planar_matrices, planar_pose, planar_poses
from sim.utils import REPO, SETTLE_SECONDS, get, plain
from sim.utils.geometry import (
    column_matrices,
    inverse_transform_points,
    quat_angle,
    transform_points,
    unit,
)
from sim.world.privileged import collision_surfaces
from sim.world.scene_graph import node_collision_shapes, rigid_contact_loads

# Agent moves hold the final targets until the robot stops, for at most this long.
SETTLE_LIMIT_S = 2.0
SETTLED_JOINT_SPEED = 0.02  # rad/s for revolute position-controlled joints
SETTLED_FINGER_SPEED = 0.005  # m/s for prismatic fingers
FK_ROWS = 64

# The warm-up trajectory is computed and discarded; nothing moves.
WARMUP_LIFT_M = 0.02
MAX_OBSTACLES = 64
# Bound the allocation for a single dense path even on episodes without a frame limit.
MAX_PLAN_ROWS = 65536
FREE_QUERY_DESCRIPTION = " Free: it neither moves the robot nor uses the move budget."
PLANAR_BASE_ACTION = (
    "[dx, dy, dyaw] per row in metres, metres and radians. Each row adds a displacement in "
    "the previous target's axes (+X forward, +Y left), then turns about +Z. Start from the "
    "measured base at call time. A single row may specify the entire trip. Zero holds the "
    "target. Joint targets are absolute."
)
STANDARD_TOOLS = (
    "move",
    "plan",
    "solve_ik",
    "forward_kinematics",
    "info",
    "get_observation",
    "done",
)


SOLVER_TOOLS = (
    "grasp_candidates",
    "placement_candidates",
    "articulated_path",
    "move",
    "pick",
    "place",
    "push",
    "pour",
    "open_close",
    "press",
    "insert",
    "handover",
    "search",
    "behavior_states",
    "set_behavior_state",
)

POSITION_STEP_M = 0.012
ROTATION_STEP_RAD = 0.10
GEOMETRY_TOLERANCE_M = 0.002
CONTACT_TOLERANCE_M = 0.008
CONTACT_FORCE_N = 0.05
GRASP_PAD_DEPTHS = (0.72, 0.83, 0.92)


SOLVER_PREFIX = "solver_"
SOLVER_ACTIONS = frozenset(
    (
        "move",
        "pick",
        "place",
        "push",
        "pour",
        "open_close",
        "press",
        "insert",
        "handover",
        "set_behavior_state",
    )
)
SOLVER_ARGUMENT_TYPES = {
    "arm": "string",
    "subject": "string",
    "joint": "string",
    "snapshot": "string",
    "winner": "string",
    "donor": "string",
    "held": ["string", "null"],
    "fixture": ["string", "null"],
    "group": "string",
    "value": "string",
    "region": "object",
    "candidate": "object",
    "contacts": "array",
    "alternatives": "array",
    "pose": "array",
    "start_pose": "array",
    "approach_pose": ["array", "null"],
    "tool_point": ["array", "null"],
    "target_pose": "array",
    "lift": "array",
    "supports": "array",
    "contents": "array",
    "approach": "array",
    "preferred": "array",
    "position": "array",
    "yaws": "array",
    "payload_poses": "array",
    "displacement": "array",
    "stroke_direction": ["array", "null"],
    "pivot": "array",
    "axis": "array",
    "direction": "array",
    "retreat": ["array", "null"],
    "return_upright": "boolean",
    "target": "number",
    "joint_step": ["number", "null"],
    "max_stroke_m": ["number", "null"],
    "release_opening": ["number", "null"],
    "tolerance": ["number", "null"],
    "count": "integer",
    "grid": "integer",
    "samples": "integer",
    "pad_depths": "array",
    "seed": "integer",
}


WORLD_QUERIES = {
    "get_contacts": ("Current rigid contacts and world-space forces in N.", {}),
    "get_robot_state": ("Unnoised joint and end-effector state, with world-space tool poses.", {}),
    "get_collision_meshes": (
        "Newton collision triangles for the selected body IDs, with world-space body poses.",
        {"body_ids": {"type": "array", "items": {"type": "integer"}}},
    ),
    "list_checkpoints": ("List saved snapshot names and control frames.", {}),
}
NUMBER = {"type": "number"}
STRING = {"type": "string"}
BOOL = {"type": "boolean"}
VECTOR = {"type": "array", "items": NUMBER}


GOAL_FIELDS = {"target", "position", "quaternion_wxyz", "gripper", "use_torso"}


class PlanningFailure(ValueError):
    """An admitted request for which the planner could not produce a valid trajectory."""

    def __init__(self, reason: MotionFailure):
        super().__init__(reason.message)
        self.reason = reason


@dataclass(frozen=True)
class Goal:
    arm: str
    world_pose: np.ndarray | None
    cartesian: bool
    closure: float | None
    joint_positions: np.ndarray | None = None
    use_torso: bool = False
    use_torso_explicit: bool = False
    base_delta: np.ndarray | None = None


@dataclass(frozen=True)
class _SpecContext:
    num: dict
    goal: dict
    goals: dict
    goal_fields: str
    torso_note: str
    head_note: str
    motion_limits: str
    move: dict


class InvalidToolCall(ValueError):
    """A policy request that can be corrected on the current frame."""


class InvalidGoal(InvalidToolCall):
    def __init__(self, reason: MotionFailure):
        super().__init__(reason.message)
        self.reason = reason


class ToolCameras:
    """Render the cameras only when delivering a tool observation."""

    def __init__(self, env, seed, *, backend=None):
        self.env, self.seed = env, seed
        self.renderer = (
            make_renderer(env.task, env.physics, backend=backend) if env.task.robot.cameras else None
        )
        self.frame = None
        self.images = ()
        self._depths = ()

    def render(self, obs, *, cameras=None):
        env, seed = self.env, self.seed
        task, physics = env.task, env.physics
        selected = select_cameras(task.robot.cameras, cameras)
        if self.frame != physics.frame:
            self.frame = physics.frame
            self.images = ()
            self._depths = ()
        cached = self.images
        missing = tuple(cam for cam in selected if all(name != cam.name for name, _ in cached))
        if missing and self.renderer is not None:
            frames = (
                self.renderer.render(env)
                if missing == task.robot.cameras
                else self.renderer.render(env, cameras=tuple(cam.name for cam in missing))
            )
            rendered = []
            for cam, rgb in zip(missing, frames, strict=True):
                rgb = cam.sense(rgb, seed, physics.frame)
                rendered.append(
                    (cam.name, draw_cue(task.visual_cue, cam, rgb, env) if task.visual_cue else rgb)
                )
            cached = cached + tuple(rendered)
            self.images = cached
            if hasattr(self.renderer, "depth_frames"):
                new_depths = tuple(
                    (cam.name, self.renderer.depth_frames[cam.name])
                    for cam in missing
                    if cam.name in self.renderer.depth_frames
                )
                self._depths = self._depths + new_depths
        ordered = tuple(next(entry for entry in cached if entry[0] == cam.name) for cam in selected)
        return replace(obs, images=ordered)

    def depth(self, name):
        if self.frame != self.env.physics.frame:
            raise KeyError(name)
        match = next((frame for cam_name, frame in self._depths if cam_name == name), None)
        if match is None:
            raise KeyError(name)
        return match

    def close(self):
        if self.renderer is not None:
            self.renderer.close()


@dataclass(frozen=True)
class GraspCandidate:
    arm: str
    subject: str
    pose: np.ndarray
    approach_pose: np.ndarray
    subject_pose: np.ndarray
    contacts: np.ndarray
    jaw_width_m: float
    opening: float
    rank: float

    def at_pose(self, pose):
        """Express the same body-local hold in the object's current world frame."""
        return replace(
            self,
            pose=_compose(pose, _relative(self.subject_pose, self.pose)),
            approach_pose=_compose(pose, _relative(self.subject_pose, self.approach_pose)),
            subject_pose=pose,
            contacts=transform_points(pose, inverse_transform_points(self.subject_pose, self.contacts)),
        )


@dataclass
class GraspSearch:
    """Count the filters reached by one grasp search without changing its candidates."""

    generated: int = 0
    tested: int = 0
    ik_rejected: int = 0
    approach_rejected: int = 0
    path_rejected: int = 0
    payload_rejected: int = 0
    first_path_error: str | None = None


@dataclass(frozen=True)
class PlacementRegion:
    support: str
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class PlacementCandidate:
    subject: str
    support: str
    pose: np.ndarray
    stability_margin_m: float
    support_points: np.ndarray


@dataclass
class PlacementSearch:
    """Count rejected stable poses and record the first failed path check."""

    supported: int = 0
    collision_rejected: int = 0
    ik_rejected: int = 0
    path_rejected: int = 0
    first_path_error: str | None = None


@dataclass(frozen=True)
class ArmContact:
    arm: str
    pose: np.ndarray
    opening: float | None = None
    approach_pose: np.ndarray | None = None
    tool_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    follow_orientation: bool = True


@dataclass(frozen=True)
class ArticulatedPath:
    subject: str
    joint: str
    positions: np.ndarray
    arms: tuple[str, ...]
    tool_poses: np.ndarray


@dataclass(frozen=True)
class ActionResult:
    status: str
    rows: np.ndarray
    detail: str = ""


@dataclass(frozen=True)
class Trial:
    index: int
    candidate: object
    status: str
    rows: np.ndarray
    detail: str
    score: float
    success: bool
    failed: bool
    checks: tuple[tuple[str, bool, float], ...]
    elapsed_s: float


@dataclass(frozen=True)
class BranchResult:
    snapshot: str
    winner: int
    trials: tuple[Trial, ...]


@dataclass(frozen=True)
class SessionHooks:
    """Mirror robot actions and checkpoint changes in an owning harness."""

    action: Callable[[Command], None]
    save: Callable[[str], None]
    restore: Callable[[str], None]


@dataclass(frozen=True)
class _Load:
    arm: str
    subject: str
    contents: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Push:
    arm: str
    subject: str
    direction: np.ndarray


@dataclass(frozen=True)
class _Follow:
    contacts: tuple[str, ...] = ()
    load: _Load | None = None
    joint: ArticulatedPath | None = None
    load_contacts: tuple[str, ...] = ()
    push: _Push | None = None
    departing: bool = False
    scene_exclusions: tuple[str, ...] = ()
    release_contents: bool = False


class _MotionError(ValueError):
    pass


@dataclass(frozen=True)
class _Jaws:
    approach: np.ndarray
    closing: np.ndarray
    pad: np.ndarray
    minimum_m: float
    maximum_m: float


class _Geometry(RigidCollisionQuery):
    """Robot and object geometry for the grasp and manipulation tools."""

    def mesh(self, bodies):
        parts = self.env.privileged.collision_meshes(bodies)
        if not parts:
            raise ValueError("Expected rigid collision triangles")
        return trimesh.util.concatenate(
            [trimesh.Trimesh(transform_points(m.pose, m.vertices), m.faces) for m in parts]
        )

    def support_mesh(self, name):
        """Read the support's world mesh, including static shapes attached directly to the room."""
        if bodies := self.env.rigid_links(name):
            return self.mesh(bodies)
        shapes = node_collision_shapes(self.env, name)
        parts = collision_surfaces(self.env, shape_ids=shapes)
        if not parts:
            raise ValueError(f"No rigid collision triangles for support {name}.")
        return trimesh.util.concatenate([trimesh.Trimesh(part.points, part.faces) for part in parts])

    def jaws(self, arm, depths):
        env = self.env
        fingers = tuple(env.link_body(arm, finger) for finger in env.fingers(arm))
        if len(fingers) != 2:
            raise ValueError(f"{arm} needs two collision-bearing finger links")
        meshes = body_meshes(env, include_bodies=fingers)
        if {body for body, _, _ in meshes} != set(fingers):
            raise ValueError(f"{arm} needs collision triangles on both fingers")
        grip = env.gripper(arm)
        hint = tool_frame(env, env.part(arm), grip)["approach_axis"]
        approach = np.eye(3)["xyz".index(hint[1])] * (1 if hint[0] == "+" else -1)
        indices = list(env.binding(grip.name).coordinates)
        tool = env.eef_pose(arm)
        clouds = [
            tuple(
                inverse_transform_points(tool, transform_points(poses[body], vertices))
                for body, vertices, _ in meshes
            )
            for opening in (0.0, 1.0)
            for poses in (self.poses(((indices, grip.target(opening)),)),)
        ]
        a, b = clouds[1]
        spread = (b - clouds[0][1]).mean(axis=0) - (a - clouds[0][0]).mean(axis=0)
        closing = unit(spread - approach * (spread @ approach))
        bottom = max(min(a @ approach), min(b @ approach))
        tip = min(max(a @ approach), max(b @ approach))
        transverse = np.cross(closing, approach)
        shapes = [
            trimesh.Trimesh(points, faces) for points, (_, _, faces) in zip(clouds[1], meshes, strict=True)
        ]
        jaws = tuple(
            jaw
            for fraction in depths
            for depth in (bottom + fraction * (tip - bottom),)
            if (jaw := _jaw_section(shapes, depth, approach, transverse, closing, spread @ closing))
            is not None
        )
        if not jaws:
            raise ValueError(f"{arm} has no overlapping parallel-jaw pad sections")
        return jaws


class RobotTools:
    def __init__(
        self,
        env,
        obs,
        max_inference_steps,
        advance,
        *,
        cameras,
        depth=False,
        delay=None,
        navigation=False,
        plan_obstacles=False,
        on_success=None,
        on_admit=lambda charged: None,
        on_timing=lambda field, elapsed: None,
    ):
        self.env, self.cameras, self.advance = env, cameras, advance
        self.obs = cameras.render(obs) if cameras is not None else obs
        self.inference_steps_used, self.max_inference_steps = 0, max_inference_steps
        self.queries_used = 0
        self.delay = delay
        self.navigation = navigation
        self.plan_obstacles = plan_obstacles
        self.delay_rng = np.random.default_rng(delay["seed"]) if delay else None
        self.reason = None
        self.on_success = on_success
        self.on_admit, self.on_timing = on_admit, on_timing
        self.epoch = uuid4().hex
        robot = env.task.robot
        self.planar = robot.planar_base
        self.command = CommandType.MOBILE_QPOS if robot.mobile_control else CommandType.QPOS
        self.layout = {}
        self.parts = {p.name: p for p in robot.parts}
        self.arms = {p.name: p for p in robot.parts if p.kind == "arm"}
        self.grippers = {p.parent: p for p in robot.parts if p.kind == "gripper"}
        self.torso = next((p.name for p in robot.parts if p.name == "torso" and p.kind == "joints"), None)
        self.head = next((p.name for p in robot.parts if p.name == "head" and p.kind == "joints"), None)
        self.targets = tuple(dict.fromkeys((*self.arms, *filter(None, (self.torso, self.head)))))
        self._target_bodies = {name: _part_tip_body(env, name) for name in self.targets}
        lower, upper, start = [], [], 0
        model = env.physics.model
        lo, hi = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        self.joints = {}
        self.card_parts = []
        self.joint_columns = []
        self.grip_columns = []
        for name, names in self.command.layout(robot):
            n = len(names)
            sl = slice(start, start + n)
            self.layout[name] = sl
            p = self.parts.get(name)
            kind = p.kind if p else "wheel_velocity"
            fields = list(names)
            limits = None
            if p and kind != "base":
                b = env.binding(name)
                self.joints[name] = list(b.coordinates)
                dofs = list(b.dofs)
                limits = np.stack([lo[dofs], hi[dofs]], axis=1).tolist()
                if kind == "gripper":
                    lower.append(0.0)
                    upper.append(1.0)
                    self.grip_columns.append(start)
                    fields = ["closure"]
                else:
                    lower.extend(lo[dofs])
                    upper.extend(hi[dofs])
                    self.joint_columns.extend(range(start, start + n))
            else:
                lower.extend([-np.inf] * n)
                upper.extend([np.inf] * n)
            self.card_parts.append(
                dict(
                    name=name,
                    kind=kind,
                    slice=[start, start + n],
                    fields=fields,
                    joint_names=list(p.joints) if p else fields,
                    joint_limits=limits,
                    eef=p.eef if p else None,
                    parent=p.parent if p else None,
                )
            )
            if kind == "base":
                self.card_parts[-1]["fields"] = ["dx", "dy", "dyaw"]
                self.card_parts[-1]["description"] = PLANAR_BASE_ACTION
            start += n
        for entry in self.card_parts:
            arm = self.arms.get(entry["name"])
            gripper = self.grippers.get(entry["name"])
            # Only grippers with declared finger links have a finger geometry to describe.
            if arm is not None and gripper is not None and gripper.fingers:
                entry["tool"] = tool_frame(env, arm, gripper)
        # Fingertip point in each arm's tool frame, from the measured finger geometry.
        self.fingertips = {}
        for entry in self.card_parts:
            if "tool" in entry:
                axis = entry["tool"]["approach_axis"]
                offset = np.zeros(3)
                offset["xyz".index(axis[1])] = (1 if axis[0] == "+" else -1) * entry["tool"]["fingertip_m"]
                self.fingertips[entry["name"]] = offset
        self.settle_moves = False
        self.lower, self.upper = np.array(lower), np.array(upper)
        self.hold = env.physics.applied_qpos.astype(float).copy()
        if robot.drive_wheels:
            speeds = env.physics.control.joint_target_qd.numpy()[env.physics.drive_dofs]
            self.hold = np.r_[self.hold, speeds]
        self.hold[self.grip_columns] = 1 - self.hold[self.grip_columns]
        self.base_slice = self.layout[self.planar.name] if self.planar else None
        if self.planar:
            self.hold[self.base_slice] = 0
        self.depth = depth
        self.published_frame = None
        self.motion = None
        self.warmup = None

    def _chain(self, target, *, use_torso=False):
        upstream = self.torso if use_torso and self.torso is not None and target != self.torso else None
        return self.env.ik_chain(target, upstream=upstream, orientation_only=target == self.head)

    def _coupled_chain(self, targets):
        ordered = tuple(sorted(targets, key=lambda target: target != self.torso))
        upstream = self.torso if self.torso is not None and self.torso not in ordered else None
        orientation = (self.head,) if self.head is not None and self.head in ordered else False
        return self.env.ik_chain(ordered, upstream=upstream, orientation_only=orientation)

    def _chain_columns(self, planner):
        return [i for part in planner.parts for i in range(self.layout[part].start, self.layout[part].stop)]

    def _target_pose(self, target):
        return self.env.body_q[self._target_bodies[target]]

    def _unreachable_hint(self, reason, target, use_torso):
        if self.torso is not None and not use_torso and target != self.torso and reason.kind == "unreachable":
            return replace(reason, message=f"{reason.message} Try use_torso=true to bend the torso.")
        return reason

    def base(self):
        return column_matrices([self.env.physics.base_pose()])[0]

    def failure(self, reason):
        return failure_details(reason, np.linalg.inv(self.base()))

    def for_agents(self):
        """Agent episodes: moves wait for the robot to settle and planners warm up in the background."""
        self.settle_moves = True
        self.warm_planners()

    def warm_planners(self):
        """Prepare every arm's planner in the background while the agent starts.

        IK uses fixed seeds and is unchanged by the warm-up. cuRobo planning carries state between
        calls, so the first episode plan matches a second plan of a cold planner (about 2e-4 rad
        apart); runs stay deterministic. Robot motion and planning wait for the warm-up and count
        the wait as planning time.
        """
        chains = [self._chain(name, use_torso=self.torso is not None) for name in self.arms]
        pool = ThreadPoolExecutor(1, thread_name_prefix="planner-warmup")
        self.warmup = pool.submit(warm_chains, chains)
        pool.shutdown(wait=False)

    @property
    def id(self):
        return f"{self.epoch}-{self.inference_steps_used}"

    def status(self):
        p = self.env.physics
        limit = self.env.task.max_sim_steps
        return dict(
            sim_steps_used=p.frame,
            max_sim_steps=limit if limit > 0 else None,
            step_dt=p.control_dt,
            simulation_time=p.sim_time,
            inference_steps_used=self.inference_steps_used,
            max_inference_steps=self.max_inference_steps,
        )

    def settle_command(self):
        if not self.command.mobile:
            return None
        targets = self.hold.copy()
        targets[self.grip_columns] = 1 - targets[self.grip_columns]
        layout = CommandType.QPOS.layout(self.env.task.robot)
        return Command(CommandType.QPOS, np.concatenate([targets[self.layout[name]] for name, _ in layout]))

    def card(self):
        robot = self.env.task.robot
        units = dict(position="m", angle="rad")
        if self.planar:
            units["base_delta"] = "m,m,rad"
        if robot.drive_wheels:
            units["wheel_velocity"] = "rad/s"
        return dict(
            robot=robot.id,
            reference_frame="robot_base",
            quaternion_order="wxyz",
            axes={"robot_base": "X forward, Y left, Z up", "camera": "X right, Y down, Z forward"},
            units=units,
            step_dt=self.env.physics.control_dt,
            gripper="0 open, 1 closed",
            action_layout=self.card_parts,
            cameras=[
                dict(
                    name=c.name,
                    resolution=list(c.resolution),
                    intrinsics=c.intrinsics().tolist(),
                    mount=c.parent,
                    link=c.link,
                    depth=self.depth,
                )
                for c in self.env.task.robot.cameras
            ],
        )

    def allowed_tools(self):
        return (*STANDARD_TOOLS, "navigate") if self.navigation else STANDARD_TOOLS

    def specs(self):
        context = self._spec_context()
        parameters, camera_names = self._spec_parameters(context)
        descriptions = self._spec_descriptions(context, camera_names)
        if self.plan_obstacles:
            parameters["plan"]["properties"]["obstacles"] = obstacle_schema(
                "Optional collision boxes estimated by the caller from its observations."
            )
            descriptions["plan"] += " The planner can also avoid boxes supplied in obstacles."
        tools = [
            types.Tool(name=name, description=descriptions[name], inputSchema=schema)
            for name, schema in parameters.items()
        ]
        if self.navigation:
            tools.append(
                types.Tool(
                    name="navigate",
                    description="Move the base by a local displacement while holding the arm and gripper "
                    "targets. Uses one move and returns "
                    "whether the base reached the target and settled, plus the current observation.",
                    inputSchema=obj(
                        {
                            "target": dict(
                                array(context.num, 3, 3),
                                description="Local [dx, dy, dyaw] in metres and radians.",
                            )
                        },
                        ("target",),
                    ),
                )
            )
        return tools

    def _spec_context(self):
        base = " The planar base columns are " + PLANAR_BASE_ACTION if self.planar else ""
        num = {"type": "number"}
        target_label = "Part to command." if len(self.targets) > len(self.arms) else "Arm to command."
        goal_props = dict(
            target=dict(type="string", enum=list(self.targets), description=target_label),
            position=dict(
                array(num, 3, 3),
                description="Exactly 3 numbers, tool-frame origin XYZ in robot_base, in meters. "
                "This is not the fingertip "
                "position; brief/robot.md End effectors gives the fingertip offset."
                + (" Omit for head (orientation-only)." if self.head else ""),
            ),
            quaternion_wxyz=dict(
                array(num, 4, 4),
                description="Exactly 4 numbers, unit quaternion wxyz in robot_base. brief/robot.md "
                "End effectors gives the finger axes and a reachable fingers-down orientation.",
            ),
        )
        if self.grippers:
            goal_props["gripper"] = dict(
                type="number",
                minimum=0,
                maximum=1,
                description="Gripper closure in [0, 1], from fully open to fully closed. "
                "Supply gripper alone to move only the gripper.",
            )
        if self.torso is not None:
            goal_props["use_torso"] = dict(
                type="boolean",
                description="Optional. Defaults to true on arm goals (arms automatically bend the torso "
                "together, including simultaneous dual-arm goals) and false on head goals. Set false to "
                "hold the torso fixed.",
            )
        goal = obj(goal_props, ["target"])
        goal["anyOf"] = [
            {"required": [key]} for key in goal["properties"] if key not in ("target", "use_torso")
        ]
        motion_goal = goal
        count = len(self.targets)
        base_goal = ""
        if self.planar:
            count += 1
            base_goal = (
                f" For target='{self.planar.name}', position_xy=[dx, dy] (m) and yaw (rad) give the "
                "total displacement and turn in the call-start robot_base frame. Either may be omitted "
                "for zero. Omit the base to lock it, or list just its target to let IK move it for a "
                "pose goal. All end-effector poses are absolute in that same call-start frame."
            )
            motion_goal = {
                "anyOf": [
                    goal,
                    obj(
                        {
                            "target": dict(type="string", enum=[self.planar.name]),
                            "position_xy": dict(array(num, 2, 2), description="Forward and left in metres."),
                            "yaw": dict(num, description="Relative turn about +Z in radians."),
                        },
                        ["target"],
                    ),
                ]
            }
        goal_fields = (
            " needs target and at least one of position (exactly 3 numbers), "
            "quaternion_wxyz (exactly 4 numbers)" + (", or gripper in [0, 1]." if self.grippers else ".")
        )
        fields = (" Each non-base goal" if self.planar else " Each goal") + goal_fields
        goals = dict(
            array(motion_goal, 1, count),
            description="One goal per selected target."
            + fields
            + " An omitted pose component keeps its current value."
            + (" An omitted gripper keeps its command." if self.grippers else "")
            + base_goal,
        )
        torso_note = (
            " Arm goals automatically coordinate with the torso (including simultaneous dual-arm goals); "
            "pass use_torso=false to keep the torso fixed, or use target='torso' to pose the torso directly."
            if self.torso is not None
            else ""
        )
        head_note = (
            " target='head' is orientation-only (supply quaternion_wxyz, omit position)."
            if self.head is not None
            else ""
        )
        arm_limits = f" Supply 1 to {count} goals, at most one per target." + torso_note + head_note
        motion_limits = arm_limits + fields + base_goal
        row_limits = f" Actions require one or more rows of exactly {len(self.hold)} finite numbers each."
        if self.grippers:
            row_limits += " Gripper columns must be in [0, 1]."
        actions = dict(
            array(array(num, len(self.hold), len(self.hold)), 1),
            description="Whole-robot commands with absolute joint targets, executed one row per control step."
            + row_limits
            + " Columns follow Action columns in brief/robot.md. "
            "observation.hold_action is the current row. A joint may change by at most 1.0 between "
            "consecutive rows. With joint PD, a step exceeding an arm's speed limit starts a "
            "smooth trajectory on that arm. Later rows update its goal while it moves. "
            "Actions returned by plan can be passed unchanged." + base,
        )
        move = dict(obj({"goals": goals, "actions": actions}), minProperties=1, maxProperties=1)
        return _SpecContext(num, goal, goals, goal_fields, torso_note, head_note, motion_limits, move)

    def _spec_parameters(self, context):
        num = context.num
        goals = context.goals
        goal = context.goal
        move = context.move
        camera_names = [c.name for c in self.env.task.robot.cameras]
        observation_fields = {}
        if camera_names:
            observation_fields["cameras"] = dict(
                array({"type": "string", "enum": camera_names}, 1, len(camera_names)),
                uniqueItems=True,
                description="Distinct camera names for frame capture. Omit to read state alone.",
            )
        if self.depth:
            pixel = dict(
                array(dict(type="integer", minimum=0), 2, 2),
                description="Pixel [column, row] in the native image, zero-based from the top left.",
            )
            observation_fields["pixels"] = dict(
                obj(
                    {
                        "camera": dict(
                            type="string", enum=camera_names, description="Camera providing depth."
                        ),
                        "pixels": dict(
                            array(pixel, 1, 32), description="1 to 32 integer pixel pairs in order."
                        ),
                    },
                    ["camera", "pixels"],
                ),
                description="Back-project native pixels into robot_base.",
            )
        fk_props = {
            "target": dict(
                type="string",
                enum=list(self.targets),
                description="Target part to evaluate."
                if len(self.targets) > len(self.arms)
                else "Arm to evaluate.",
            ),
            "joint_positions": dict(
                array(array(num, 1), 1, FK_ROWS),
                description="Rows of the target's joint positions in its action column order, such "
                "as that part's columns of plan actions or solve_ik joint_positions.",
            ),
        }
        if self.torso is not None:
            fk_props["torso_joint_positions"] = dict(
                array(array(num, 1), 1, FK_ROWS),
                description="Optional rows of torso joint positions in action column order (same row "
                "count as joint_positions) to evaluate an arm or head together with the torso.",
            )
        parameters = {
            "move": move,
            "plan": obj({"goals": goals}, ["goals"]),
            "solve_ik": obj(
                {"candidates": dict(array(goal, 1), description="Independent goals to test in input order.")},
                ["candidates"],
            ),
            "forward_kinematics": obj(fk_props, ["target", "joint_positions"]),
            "info": obj({}),
            "get_observation": obj(observation_fields),
            "done": obj({}),
        }
        return parameters, camera_names

    def _spec_descriptions(self, context, camera_names):
        goal_fields = context.goal_fields
        torso_note = context.torso_note
        head_note = context.head_note
        motion_limits = context.motion_limits
        kinds = f" reason.kind is one of {', '.join(get_args(FailureKind))}."
        errors = (
            " An unreachable reason gives position_error_m and orientation_error_rad of the closest IK "
            "attempt and its reached_pose. That pose did not converge either, so it is not itself a "
            "reachable goal; it shows which way to change the position or orientation."
        )
        collisions = " Collision reasons list the colliding link pairs with penetration_m."
        failure = " On failure returns ok=false with error and reason." + kinds + errors + collisions
        free = FREE_QUERY_DESCRIPTION
        planning = (
            " The planner checks joint limits, gripper strokes and self-collision, including between arms "
            "that move together. It does not see the table, the scene or held objects, so a planned path "
            "can sweep through them: approach from a clear pre-grasp pose and move in short segments."
        )
        descriptions = {
            "move": (
                "Move the robot and return the observation afterwards. Every call uses one move from the "
                "budget, even when planning fails, so check uncertain goals with plan or solve_ik first. "
                "Give exactly one of goals or actions (see schema for fields and limits). "
                "For goals, listed arms are planned into one trajectory from the measured state and move "
                "together; gripper closure applies after the arm reaches its pose. actions execute one "
                "row per control step, such as those returned by plan. Simulation advances only during "
                "move calls."
                + (
                    f" After the last row the robot holds final targets until settled "
                    f"(at most {SETTLE_LIMIT_S:g} s)."
                    if self.settle_moves
                    else ""
                )
                + (
                    " The base follows the final displacement to a stop. motion.base_delta reports the "
                    "measured displacement; reached poses use the call-start frame and the new observation "
                    "uses the new base frame."
                    if self.planar
                    else ""
                )
                + " observation.motion reports frames_executed, status (executed, failed or stopped) "
                "and, for goals, each arm's reached_pose with position_error_m and orientation_error_rad."
                + planning
                + failure
            ),
            "plan": (
                "Plan goals into whole-robot actions from the measured state, exactly as move "
                "would, and return them without executing. Pass the returned actions to move to execute "
                "that trajectory. path gives, for each planned arm, tool_positions and "
                "fingertip_positions in robot_base for every row, so the swept path can be checked "
                "against the table and objects."
                + (
                    " See the goals schema for target fields and base delta semantics. "
                    "path also includes per-step base deltas."
                    if self.planar
                    else motion_limits
                )
                + free
                + planning
                + failure
            ),
            "solve_ik": (
                "Solve inverse kinematics for each candidate goal independently, starting from the current "
                "joints and at the current gripper opening. Returns target, reachable and joint_positions "
                "per candidate in input order; unreachable candidates include reason."
                + (
                    " When the torso moves with the target, also returns torso_joint_positions."
                    if self.torso is not None
                    else ""
                )
                + (" The base is held fixed." if self.planar else "")
                + " A candidate with a gripper closure is also checked for the gripper stroke. Test many "
                "positions and orientations in one call to find a reachable grasp; forward_kinematics shows "
                "where a solution puts the tool and fingertips. Supply one or more candidates."
                + " Each candidate"
                + goal_fields
                + torso_note
                + head_note
                + free
                + kinds
                + errors
                + collisions
            ),
            "forward_kinematics": (
                "Compute the tool pose (position and quaternion_wxyz) and the fingertip point in robot_base "
                f"for up to {FK_ROWS} rows of one arm's joint positions, at the current base pose. Joint "
                "limits and collisions are not checked. Use it to inspect hand-built actions or solve_ik "
                "solutions before moving." + free
            ),
            "info": (
                "Robot description: each arm's kinematic URDF (base_link root, tool_link tool), joint and "
                "link mapping, arm roots and camera calibration in robot_base." + free
            ),
            "get_observation": (
                "Current robot state and episode status. robot_state.arms gives each arm's eef_pose (the "
                "tool frame in robot_base) and gripper_closure (0 open, 1 closed); hold_action is the joint "
                "target row being held; status gives inference_steps_used out of max_inference_steps. "
                + (
                    "robot_state.base.delta is the last move's measured [dx, dy, dyaw]. "
                    if self.planar
                    else ""
                )
                + (
                    f" List 1 to {len(camera_names)} distinct camera names to save their current "
                    "frames as native-resolution JPEGs under cameras/. Use the exact paths returned. "
                    "Camera extrinsics are in robot_base."
                    if camera_names
                    else ""
                )
                + (" Back-project 1 to 32 integer [column, row] pairs into robot_base." if self.depth else "")
                + free
            ),
            "done": (
                "End the attempt immediately; no tool works afterwards. The final state is scored after any "
                "settling the task defines, so placed objects must rest stably. Call it only when every "
                "part of the task is complete."
            ),
        }
        return descriptions

    def server(self, call=None):
        """Create the official MCP Streamable HTTP session manager for this environment."""
        server = Server("robot")
        call = self.call if call is None else call

        @server.list_tools()
        async def list_tools():
            return self.specs()

        @server.call_tool(validate_input=False)
        async def call_tool(name, arguments):
            packet = call(name, arguments)
            if inspect.isawaitable(packet):
                packet = await packet
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text", text=json.dumps(packet, ensure_ascii=False, default=json_binary)
                    )
                ],
                isError=not packet["ok"],
            )

        return StreamableHTTPSessionManager(server, json_response=True, stateless=True)

    def robot_state(self):
        """Publish only local robot state, with base travel relative to the last move's start."""
        env = self.env
        base = self.base()
        inverse = np.linalg.inv(base)
        joint_q = env.physics.state_0.joint_q.numpy()
        joints = {
            name: dict(names=list(self.parts[name].joints), positions=joint_q[coords].tolist())
            for name, coords in self.joints.items()
        }
        arms = {}
        for name in self.arms:
            g = self.grippers.get(name)
            positions = joints[g.name]["positions"] if g else []
            arms[name] = dict(
                eef_pose=pose(inverse @ column_matrices([env.eef_pose(name)])[0]),
                gripper_joint_positions=positions,
                gripper_closure=float((positions[0] - g.open[0]) / (g.closed[0] - g.open[0])) if g else None,
            )
        if not self.planar:
            for names, coords in zip(env.task.robot.wheels, env.physics.wheel_coords, strict=True):
                if names:
                    joints.update(
                        {
                            n: dict(names=[n], positions=[float(joint_q[c])])
                            for n, c in zip(names, coords, strict=True)
                        }
                    )
        torso_state = next((dict(joints[n]) for n in ("torso", "leg") if n in joints), None)
        if torso_state is not None and self.torso is not None:
            torso_state["pose"] = pose(inverse @ column_matrices([self._target_pose(self.torso)])[0])
        state = dict(
            reference_frame="robot_base",
            joints=joints,
            arms=arms,
            torso=torso_state,
        )
        if self.planar:
            state["base"] = dict(
                reference_frame="move_start", delta=(self.motion or {}).get("base_delta", [0.0, 0.0, 0.0])
            )
        if self.head is not None and self.head in joints:
            state["head"] = dict(
                joints[self.head],
                pose=pose(inverse @ column_matrices([self._target_pose(self.head)])[0]),
            )
        return state

    def observation(self, views=()):
        inverse = np.linalg.inv(self.base())
        cameras = self.env.task.robot.cameras
        calibrations = {
            name: dict(
                plain(calibration),
                extrinsics=pose(inverse @ get(calibration, "extrinsics")),
            )
            for name, calibration in self.obs.cameras
        }
        observation = dict(
            robot_state=self.robot_state(),
            hold_action=self.hold.tolist(),
            status=self.status(),
            source_observation=self.id,
            cameras=calibrations,
            motion=self.motion,
        )
        if views:
            images = dict(self.obs.images)
            observation["images"] = [camera_jpeg(name, images[name]) for name in views]
        frame = self.env.physics.frame
        if self.published_frame != frame:
            if self.depth:
                depths = {}
                for c in cameras:
                    buf = BytesIO()
                    extrinsics = calibrations[c.name]["extrinsics"]
                    np.savez_compressed(
                        buf,
                        depth_m=self.cameras.depth(c.name),
                        intrinsics=c.intrinsics(),
                        camera_pose_position=extrinsics["position"],
                        camera_pose_quaternion_wxyz=extrinsics["quaternion_wxyz"],
                        reference_frame="robot_base",
                        source_observation=self.id,
                    )
                    depths[c.name] = buf.getvalue()
                observation["depth_frames"] = depths
            self.published_frame = frame
        return observation

    def views(self, names):
        known = [c.name for c in self.env.task.robot.cameras]
        if (
            not isinstance(names, list)
            or not names
            or any(name not in known for name in names)
            or len(set(names)) != len(names)
        ):
            raise InvalidToolCall(f"cameras must list distinct camera names from {known}")
        return names

    def pixels(self, request):
        if not isinstance(request, dict) or request.keys() != {"camera", "pixels"}:
            raise InvalidToolCall("pixels must contain camera and pixels")
        camera, pixels = request["camera"], request["pixels"]
        c = next((c for c in self.env.task.robot.cameras if c.name == camera), None)
        uv = numbers(pixels)
        if (
            c is None
            or uv.ndim != 2
            or uv.shape[1] != 2
            or not 1 <= len(uv) <= 32
            or uv.dtype.kind not in "iu"
        ):
            raise InvalidToolCall("expected camera name and 1–32 integer pixel pairs")
        if (uv < 0).any() or (uv >= c.resolution).any():
            raise InvalidToolCall("pixel outside native resolution")
        return c, uv

    def back_project(self, c, uv):
        z = self.cameras.depth(c.name)[uv[:, 1], uv[:, 0]]
        xyz = (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(c.intrinsics()).T) * z[:, None]
        matrix = np.linalg.inv(self.base()) @ self.env.camera_extrinsics(c)
        points = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        return dict(
            reference_frame="robot_base",
            points=[
                p.tolist() if c.clipping_range[0] <= d <= c.clipping_range[1] else None
                for p, d in zip(points, z, strict=True)
            ],
        )

    def goal(self, goal):
        if not isinstance(goal, dict) or set(goal) - GOAL_FIELDS:
            raise InvalidToolCall("unknown goal field")
        return self._pose_goal(goal)

    def _base_goal(self, raw):
        if raw.keys() - {"target", "position_xy", "yaw"}:
            raise InvalidToolCall("A base goal accepts only position_xy and yaw.")
        delta = None
        if len(raw) > 1:
            xy = vector(raw.get("position_xy", [0, 0]), 2)
            yaw = vector([raw.get("yaw", 0)], 1)
            delta = np.r_[xy, yaw]
            if np.any(np.abs(delta) > np.finfo(np.float32).max):
                raise InvalidToolCall("Base displacement exceeds the supported range.")
        return Goal(self.planar.name, None, False, None, base_delta=delta)

    def _pose_goal(self, goal, *, current_pose=None):
        target = goal.get("target")
        if not isinstance(target, str) or target not in self.targets:
            raise InvalidToolCall("specify one configured target and a goal field")
        explicit_torso = "use_torso" in goal
        default_torso = self.torso is not None and target in self.arms and "joint_positions" not in goal
        use_torso = goal.get("use_torso", default_torso)
        if type(use_torso) is not bool:
            raise InvalidToolCall("use_torso must be a boolean")
        if use_torso:
            if self.torso is None:
                raise InvalidToolCall("use_torso is only supported on robots with a torso")
            if target == self.torso:
                raise InvalidToolCall("use_torso does not apply when target is torso")
        if target == self.head and "position" in goal:
            raise InvalidToolCall("head target is orientation-only; omit position")
        has_pose = "position" in goal or "quaternion_wxyz" in goal
        closure = None
        if "gripper" in goal:
            closure = float(vector([goal["gripper"]], 1)[0])
            if target not in self.grippers or not 0 <= closure <= 1:
                raise InvalidToolCall("gripper requires a fitted gripper and closure in [0,1]")
        if not (has_pose or closure is not None or "joint_positions" in goal):
            raise InvalidToolCall("specify at least one goal field")
        if explicit_torso and not has_pose:
            raise InvalidToolCall("use_torso requires position or quaternion_wxyz")
        if not has_pose:
            use_torso = False
        base = self.base()
        current_pose = self._target_pose(target) if current_pose is None else current_pose
        matrix = np.linalg.inv(base) @ column_matrices([current_pose])[0]
        if "position" in goal:
            matrix[:3, 3] = vector(goal["position"], 3)
        if "quaternion_wxyz" in goal:
            q = vector(goal["quaternion_wxyz"], 4)
            if not np.isclose(np.linalg.norm(q), 1.0, atol=1e-5):
                raise InvalidToolCall("expected unit quaternion_wxyz")
            matrix[:3, :3] = Rotation.from_quat(q, scalar_first=True).as_matrix()
        world = base @ matrix
        if not (np.abs(world[:3, 3]) <= np.finfo(np.float32).max).all():
            raise InvalidToolCall("position is outside the supported range")
        return Goal(
            target,
            np.r_[world[:3, 3], Rotation.from_matrix(world[:3, :3]).as_quat()],
            has_pose,
            closure,
            use_torso=use_torso,
            use_torso_explicit=explicit_torso,
        )

    def _validate_goal_set(self, goals):
        if (
            self.planar
            and any(g.arm == self.planar.name and g.base_delta is None for g in goals)
            and not any(g.cartesian for g in goals)
        ):
            raise InvalidGoal(
                MotionFailure(
                    "invalid_goal",
                    self.planar.name,
                    "Supply position_xy or yaw, or pair an unlocked base with a pose goal.",
                )
            )
        if self.torso is None or len(goals) <= 1:
            return
        torso_cartesian = any(g.cartesian and (g.arm == self.torso or g.use_torso) for g in goals)
        torso_joint = any(g.arm == self.torso and g.joint_positions is not None for g in goals)
        if torso_cartesian or torso_joint:
            for goal in goals:
                if goal.cartesian and goal.use_torso_explicit and not goal.use_torso:
                    raise InvalidGoal(
                        MotionFailure(
                            "invalid_goal",
                            goal.arm,
                            "Cannot combine a torso-moving goal with use_torso=false in the same call.",
                        )
                    )
        if torso_joint:
            for goal in goals:
                if goal.cartesian:
                    raise InvalidGoal(
                        MotionFailure(
                            "invalid_goal",
                            goal.arm,
                            "Cannot combine a torso joint_positions goal with Cartesian goals in one call.",
                        )
                    )

    def goals(self, value, *, candidates=False, parse=None):
        if not isinstance(value, list) or not value:
            if candidates:
                raise InvalidToolCall("expected a nonempty list of candidates")
            raise InvalidGoal(MotionFailure("invalid_goal", None, "Expected at least one target goal."))
        parse = self.goal if parse is None else parse
        goals = []
        seen = set()
        for raw in value:
            try:
                if (
                    not candidates
                    and self.planar
                    and isinstance(raw, dict)
                    and raw.get("target") == self.planar.name
                ):
                    goal = self._base_goal(raw)
                else:
                    goal = parse(raw)
                if not candidates and goal.arm in seen:
                    raise InvalidToolCall("Each target may appear only once in goals.")
                seen.add(goal.arm)
                goals.append(goal)
            except InvalidToolCall as error:
                arm = raw.get("target") if isinstance(raw, dict) else None
                reason = MotionFailure("invalid_goal", arm if isinstance(arm, str) else None, str(error))
                if not candidates:
                    raise InvalidGoal(reason) from error
                goals.append(reason)
        if not candidates:
            self._validate_goal_set(goals)
        return goals

    def solve_ik(self, goals):
        result = [
            dict(target=goal.arm, reachable=False, joint_positions=None, reason=self.failure(goal))
            if isinstance(goal, MotionFailure)
            else None
            for goal in goals
        ]
        groups = dict.fromkeys((goal.arm, goal.use_torso) for goal in goals if isinstance(goal, Goal))
        for target, use_torso in groups:
            indices = [
                index
                for index, goal in enumerate(goals)
                if isinstance(goal, Goal) and goal.arm == target and goal.use_torso == use_torso
            ]
            planner = self._chain(target, use_torso=use_torso)
            candidates = [goals[index] for index in indices]
            solutions = planner.solve_many([goal.world_pose for goal in candidates])
            gripper_failed = []
            strokes = sorted(
                (goal.closure, offset)
                for offset, (goal, solution) in enumerate(zip(candidates, solutions, strict=True))
                if solution.reason is None and goal.closure is not None
            )
            for closure, group in groupby(strokes, key=lambda stroke: stroke[0]):
                offsets = [offset for _, offset in group]
                failures = planner.gripper_failures(
                    self.grippers[target], closure, [solutions[offset].joint_positions for offset in offsets]
                )
                for offset, reason in zip(offsets, failures, strict=True):
                    if reason is not None:
                        solutions[offset] = MotionResult(reason=reason)
                        gripper_failed.append(offset)
            # Preserve the exact unbiased reachable grasp set if a posture-biased IK fails gripper checks.
            if gripper_failed and planner.has_posture:
                fallback = planner.solve_many(
                    [candidates[offset].world_pose for offset in gripper_failed], use_posture=False
                )
                retry_strokes = sorted(
                    (candidates[offset].closure, idx, offset)
                    for idx, (offset, sol) in enumerate(zip(gripper_failed, fallback, strict=True))
                    if sol.reason is None
                )
                for closure, group in groupby(retry_strokes, key=lambda item: item[0]):
                    items = list(group)
                    failures = planner.gripper_failures(
                        self.grippers[target], closure, [fallback[idx].joint_positions for _, idx, _ in items]
                    )
                    for (_, idx, offset), reason in zip(items, failures, strict=True):
                        if reason is None:
                            solutions[offset] = fallback[idx]
            torso_dim = (
                self.layout[self.torso].stop - self.layout[self.torso].start
                if use_torso and self.torso is not None
                else 0
            )
            for index, solution in zip(indices, solutions, strict=True):
                q = solution.joint_positions
                candidate = dict(
                    target=target,
                    reachable=q is not None,
                    joint_positions=q[torso_dim:].tolist() if q is not None else None,
                )
                if torso_dim:
                    candidate["torso_joint_positions"] = q[:torso_dim].tolist() if q is not None else None
                if solution.reason is not None:
                    reason = self._unreachable_hint(solution.reason, target, use_torso)
                    candidate["reason"] = self.failure(reason)
                result[index] = candidate
        return dict(candidates=result)

    def plan(self, goals, *, obstacles=None):
        if self.planar and any(g.arm == self.planar.name for g in goals):
            return self._plan_mobile(goals, obstacles)
        plan_arm = self.plan_arm if obstacles is None else partial(self.plan_arm, obstacles=obstacles)
        plan_coupled = (
            self.plan_coupled if obstacles is None else partial(self.plan_coupled, obstacles=obstacles)
        )
        return self._plan(goals, plan_arm, plan_coupled, obstacles=obstacles)

    def _plan_with_free_base(self, goals, obstacles, speed_scale):
        cartesian, coupled = self._cartesian_targets(goals)
        names = tuple(g.arm for g in cartesian)
        upstream = (self.planar.name,)
        if self.torso and self.torso not in names and any(g.use_torso for g in cartesian):
            upstream += (self.torso,)
        orientation = (self.head,) if self.head in names else False
        chain = self.env.ik_chain(names, upstream=upstream, orientation_only=orientation)
        solution = chain.solve_mobile([g.world_pose for g in cartesian], obstacles=obstacles)
        if solution is None:
            raise PlanningFailure(
                MotionFailure("unreachable", self.planar.name, "No coordinated base and pose solution found.")
            )
        delta, joints = solution
        target = self.hold.copy()
        target[chain.command_coordinates[3:]] = joints
        fixed_boxes = None if delta.any() else obstacles

        # Retain the entire selected posture. Solving the arms again at the new
        # base could choose a different elbow branch or move an already aligned arm.
        def plan_joints(planner, poses=None, *, use_posture=False):
            q = target[planner.command_coordinates]
            if np.array_equal(q, self.env.joint_q[planner.coordinates]):
                return MotionResult(joint_positions=q[None, :])
            return planner.plan_joints(q, obstacles=fixed_boxes, speed_scale=speed_scale)

        def plan_arm(goal, *, use_posture):
            if not goal.cartesian:
                options = {"speed_scale": speed_scale} if speed_scale != 1 else {}
                return self.plan_arm(goal, obstacles=fixed_boxes, **options)
            planner = self._chain(goal.arm, use_torso=goal.use_torso)
            return self._arm_rows(goal, planner, plan_joints(planner))

        rows = self._plan_once(
            goals, cartesian, coupled, plan_arm, plan_joints, None, obstacles=fixed_boxes, use_posture=False
        )
        return delta, rows

    def _plan_mobile(self, goals, obstacles, *, speed_scale=1.0):
        """Solve call-start pose goals at the destination base and time all parts together."""
        base = next(g for g in goals if g.arm == self.planar.name)
        targets = [g for g in goals if g is not base]
        delta = base.base_delta
        if delta is None:
            delta, rows = self._plan_with_free_base(targets, obstacles, speed_scale)
        elif targets:
            # Express the goals as if the robot were stationary. The planned tool path
            # in the call-start frame is the product of the base path and this arm path.
            start = self.base()
            to_mount = start @ np.linalg.inv(start @ planar_matrices(delta)[0])
            adjusted = []
            for goal in targets:
                if goal.cartesian:
                    matrix = to_mount @ column_matrices([goal.world_pose])[0]
                    world = np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]
                    goal = replace(goal, world_pose=world)
                adjusted.append(goal)
            options = {"speed_scale": speed_scale} if speed_scale != 1 else {}
            try:
                rows = self.plan(adjusted, obstacles=None if delta.any() else obstacles, **options)
            except PlanningFailure as error:
                if error.reason.reached_pose is None:
                    raise
                matrix = np.linalg.inv(to_mount) @ column_matrices([error.reason.reached_pose])[0]
                reached = (*matrix[:3, 3], *Rotation.from_matrix(matrix[:3, :3]).as_quat())
                raise PlanningFailure(replace(error.reason, reached_pose=reached)) from error
        else:
            rows = self.hold[None, :].copy()
        if delta.any():
            path = self._base_path(delta, len(rows), speed_scale)
            count = len(path)
            if count != len(rows):
                sample = np.linspace(0, len(rows) - 1, count)
                indices = np.arange(len(rows))
                extended = np.column_stack([np.interp(sample, indices, column) for column in rows.T])
                extended[:, self.grip_columns] = rows[sample.astype(int)][:, self.grip_columns]
                rows = extended
            rows[:, self.base_slice] = path
            for goal in targets:
                if goal.closure is not None and goal.cartesian:
                    grip = self.layout[self.grippers[goal.arm].name]
                    rows[:-1, grip] = self.hold[grip]
        if obstacles and (delta.any() or not targets):
            self._check_base_path(rows, obstacles)
        return rows

    def _base_path(self, delta, min_steps=1, speed_scale=1.0):
        task = self.env.task
        try:
            return base_path(
                task.robot,
                delta,
                self.env.physics.control_dt,
                min_steps=min_steps,
                max_steps=task.max_sim_steps if task.max_sim_steps > 0 else MAX_PLAN_ROWS,
                speed_scale=speed_scale,
            )
        except ValueError as error:
            raise PlanningFailure(MotionFailure("plan_failed", self.planar.name, str(error))) from error

    def _check_base_path(self, rows, obstacles):
        """Check every moving link, including the chassis, against supplied world boxes."""
        planner = self._chain(next(iter(self.arms)))
        arms = [(planner, rows[:, self._chain_columns(planner)])]
        updates = []
        for name, coords in self.joints.items():
            part = self.parts[name]
            values = rows[:, self.layout[name]]
            if part.kind == "gripper":
                values = np.asarray(part.open) + values * (np.asarray(part.closed) - part.open)
            updates.append((coords, values))
        poses = planar_poses(rows[:, self.base_slice])
        poses[:, :2] = poses[:, :2] @ self.base()[:2, :2].T
        coordinates = list(self.env.binding(self.planar.name).coordinates)
        updates.append((coordinates, self.env.joint_q[coordinates] + poses))
        collisions = simultaneous_collisions(self.env, arms, updates, obstacles=obstacles, moving_base=True)
        if collisions:
            raise PlanningFailure(
                MotionFailure(
                    "plan_failed",
                    self.planar.name,
                    "The combined path collides. Try an intermediate base or arm goal.",
                    collisions=collisions,
                )
            )

    def _cartesian_targets(self, goals):
        cartesian = [g for g in goals if g.cartesian]
        coupled = len(cartesian) > 1 and any(g.arm == self.torso or g.use_torso for g in cartesian)
        return cartesian, coupled

    def _plan(self, goals, plan_arm, plan_coupled=None, *, combined_check=None, obstacles=None):
        try:
            self._validate_goal_set(goals)
        except InvalidGoal as error:
            raise PlanningFailure(error.reason) from error
        plan_coupled = self.plan_coupled if plan_coupled is None else plan_coupled
        cartesian, coupled = self._cartesian_targets(goals)
        has_posture = (
            self._coupled_chain([g.arm for g in cartesian]).has_posture
            if coupled
            else any(self._chain(g.arm, use_torso=g.use_torso).has_posture for g in cartesian)
        )
        try:
            return self._plan_once(
                goals,
                cartesian,
                coupled,
                plan_arm,
                plan_coupled,
                combined_check,
                obstacles=obstacles,
                use_posture=True,
            )
        except PlanningFailure as exc:
            if exc.reason.kind != "invalid_goal" and has_posture:
                return self._plan_once(
                    goals,
                    cartesian,
                    coupled,
                    plan_arm,
                    plan_coupled,
                    combined_check,
                    obstacles=obstacles,
                    use_posture=False,
                )
            raise

    def _plan_once(
        self,
        goals,
        cartesian,
        coupled,
        plan_arm,
        plan_coupled,
        combined_check,
        *,
        obstacles=None,
        use_posture,
    ):
        if len(goals) == 1:
            return plan_arm(goals[0], use_posture=use_posture)
        entries, strokes = [], []
        length = 1
        coupled_planner = None
        if coupled:
            coupled_planner = self._coupled_chain([g.arm for g in cartesian])
            goal_by_arm = {g.arm: g for g in cartesian}
            poses = tuple(goal_by_arm[target].world_pose for target in coupled_planner.targets)
            result = plan_coupled(coupled_planner, poses, use_posture=use_posture)
            if result.reason is not None:
                raise PlanningFailure(result.reason)
            q = result.joint_positions
            entries.append((coupled_planner, self._chain_columns(coupled_planner), q))
            length = max(length, len(q))
            for goal in cartesian:
                if goal.closure is not None:
                    gripper = self.grippers[goal.arm]
                    samples = coupled_planner.gripper_stroke(gripper, goal.closure)
                    if isinstance(samples, MotionFailure):
                        raise PlanningFailure(samples)
                    start = len(q) - 1
                    length = max(length, start + len(samples))
                    strokes.append((gripper, start, goal.closure, samples))
            remaining = [g for g in goals if not g.cartesian]
        else:
            remaining = list(goals)
        for goal in remaining:
            plan = plan_arm(goal, use_posture=use_posture)
            planner = self._chain(goal.arm, use_torso=goal.use_torso)
            columns = self._chain_columns(planner)
            entries.append((planner, columns, plan[:, columns]))
            length = max(length, len(plan))
            if goal.closure is not None:
                gripper = self.grippers[goal.arm]
                samples = planner.gripper_stroke(gripper, goal.closure)
                if isinstance(samples, MotionFailure):
                    raise PlanningFailure(samples)
                start = len(plan) - 1
                length = max(length, start + len(samples))
                strokes.append((gripper, start, goal.closure, samples))
        seen_columns = set()
        for _, columns, _ in entries:
            if seen_columns.intersection(columns):
                raise PlanningFailure(
                    MotionFailure("invalid_goal", None, "Multiple goals command the same robot joints.")
                )
            seen_columns.update(columns)
        rows = np.tile(self.hold, (length, 1))
        for _, columns, positions in entries:
            rows[:, columns] = positions[np.minimum(np.arange(length), len(positions) - 1)]
        gripper_paths = []
        for gripper, start, closure, samples in strokes:
            rows[start:, self.layout[gripper.name]] = closure
            sample_index = np.clip(np.arange(length) - start, 0, len(samples) - 1)
            gripper_paths.append((self.joints[gripper.name], samples[sample_index]))
        arms = [(planner, rows[:, columns]) for planner, columns, _ in entries]
        if (len(entries) > 1 or gripper_paths) and (
            collisions := simultaneous_collisions(
                self.env, arms, gripper_paths, obstacles=obstacles if len(entries) > 1 else ()
            )
        ):
            kind = "gripper_collision" if len(entries) == 1 and gripper_paths else "self_collision"
            message = (
                "The gripper stroke self-collides."
                if kind == "gripper_collision"
                else "The simultaneous trajectory self-collides."
            )
            raise PlanningFailure(MotionFailure(kind, None, message, collisions=collisions))
        if combined_check is not None:
            combined_check(arms, gripper_paths)
        try:
            return self.validate(rows)
        except InvalidToolCall as error:
            raise PlanningFailure(
                MotionFailure("plan_failed", None, f"Invalid planned trajectory: {error}")
            ) from error

    def plan_coupled(self, planner, poses, *, obstacles=None, use_posture=True):
        return planner.plan(poses, obstacles=obstacles, use_posture=use_posture)

    def plan_arm(self, goal, *, obstacles=None, use_posture=True):
        planner = self._chain(goal.arm, use_torso=goal.use_torso)
        result = (
            planner.plan(goal.world_pose, obstacles=obstacles, use_posture=use_posture)
            if goal.cartesian
            else None
        )
        return self._arm_rows(goal, planner, result)

    def _arm_rows(self, goal, planner, result):
        arm = goal.arm
        columns = self._chain_columns(planner)
        q = None
        if result is not None:
            if result.reason is not None:
                raise PlanningFailure(self._unreachable_hint(result.reason, arm, goal.use_torso))
            q = result.joint_positions
            rows = np.tile(self.hold, (len(q), 1))
            rows[:, columns] = q
        else:
            rows = np.empty((0, len(self.hold)))
        if goal.closure is not None:
            gripper = self.grippers[arm]
            arm_positions = q[-1] if q is not None else self.hold[columns]
            reason = planner.gripper_failures(gripper, goal.closure, (arm_positions,))[0]
            if reason is not None:
                raise PlanningFailure(reason)
            row = rows[-1].copy() if len(rows) else self.hold.copy()
            row[self.layout[gripper.name]] = goal.closure
            rows = np.vstack([rows, row])
        try:
            return self.validate(rows)
        except InvalidToolCall as error:
            raise PlanningFailure(
                MotionFailure("plan_failed", arm, f"Invalid planned trajectory: {error}")
            ) from error

    def validate(self, actions, *, start=None):
        a = numbers(actions)
        if (
            a.ndim != 2
            or not len(a)
            or a.shape[1] != len(self.hold)
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
        ):
            raise InvalidToolCall(f"expected nonempty rows of {len(self.hold)} finite numbers")
        if np.any(a < self.lower) or np.any(a > self.upper):
            raise InvalidToolCall("target outside robot limits")
        if self.planar:
            distance = np.abs(a[:, self.base_slice].astype(float)).sum(axis=0)
            travel = np.asarray(self.env.task.robot.max_vel) * self.env.physics.control_dt
            if np.any(distance > travel * max(MAX_PLAN_ROWS, len(a))):
                raise InvalidToolCall(
                    "Base displacement is too large for one motion. Split it into shorter moves."
                )
        start = self.hold if start is None else start
        if np.any(np.abs(np.diff(np.vstack([start, a])[:, self.joint_columns], axis=0)) > 1.0):
            raise InvalidToolCall("joint target changes by more than 1.0 in one row")
        return a

    def execute(self, actions, *, settle=True):
        motion = None
        if self.planar and actions[:, self.base_slice].any():
            deltas = actions[:, self.base_slice]
            if settle and len(deltas) == 1:
                deltas = self._base_path(deltas[0])
            motion = PlanarMotion(self.env, deltas)
        delays = (
            self.delay_rng.integers(self.delay["min_steps"], self.delay["max_steps"] + 1, size=len(actions))
            if self.delay_rng is not None
            else repeat(0, len(actions))
        )
        for index, (row, lag) in enumerate(zip(actions, delays, strict=True)):
            native = row.astype(float, copy=True)
            native[self.grip_columns] = 1 - native[self.grip_columns]
            if motion is not None:
                native[self.base_slice] = motion.command(index)
            self.obs, self.reason, applied = self.advance(self.obs, Command(self.command, native), lag)
            if applied:
                self.hold = row.copy()
                if self.planar:
                    self.hold[self.base_slice] = 0
            if self.reason:
                break
        if motion is not None and not self.reason:
            for index in range(len(actions), len(motion.poses)):
                if not self.drive(motion.command(index)):
                    break
        if settle and (self.settle_moves or motion is not None) and not self.reason:
            self.settle(motion)
        return motion

    def drive(self, velocity):
        """Apply one native base-controller output while keeping all upper-body targets."""
        native = self.hold.copy()
        native[self.grip_columns] = 1 - native[self.grip_columns]
        native[self.base_slice] = velocity
        self.obs, self.reason, _ = self.advance(self.obs, Command(self.command, native), 0)
        return self.reason is None

    def settle(self, motion=None):
        """Finish a rate-limited base move and allow up to SETTLE_LIMIT_S for settling."""
        physics = self.env.physics
        joints, fingers = [], []
        for name in self.joints:
            dofs = self.env.binding(name).dofs
            (fingers if self.parts[name].kind == "gripper" else joints).extend(dofs)
        native = self.hold.astype(float, copy=True)
        native[self.grip_columns] = 1 - native[self.grip_columns]
        duration = SETTLE_LIMIT_S
        if motion is not None and not motion.timed:
            duration += motion.trajectory.duration
        for _ in range(ceil(duration / physics.control_dt)):
            speed = np.abs(physics.state_0.joint_qd.numpy())
            if motion is not None:
                native[self.base_slice] = motion.command(-1)
            if (
                not (physics.whole_body is not None and physics.whole_body.moving)
                and speed[joints].max(initial=0) < SETTLED_JOINT_SPEED
                and speed[fingers].max(initial=0) < SETTLED_FINGER_SPEED
                and (
                    not self.planar
                    or (
                        not native[self.base_slice].any()
                        and not physics.base_command.any()
                        and speed[list(physics.base_binding.dofs)].max() < SETTLED_FINGER_SPEED
                    )
                )
            ):
                return
            self.obs, self.reason, _ = self.advance(self.obs, Command(self.command, native), 0)
            if self.reason:
                return
        if motion is not None and physics.base_command.any():
            self.drive(0)

    def tool_points(self, target, positions, *, use_torso=False):
        """robot_base tool transforms and fingertip points for rows of one chain's joint positions."""
        world = column_matrices(self._chain(target, use_torso=use_torso).tool_world_poses(positions))
        frames = np.linalg.inv(self.base()) @ world
        tips = (
            frames[:, :3, :3] @ self.fingertips[target] + frames[:, :3, 3]
            if target in self.fingertips
            else None
        )
        return frames, tips

    def path(self, rows, goals):
        """Tool and fingertip paths in the call-start frame, including motion of their base."""
        torso_sl = self.layout[self.torso] if self.torso is not None else None
        torso_moves = torso_sl is not None and (
            any(g.arm == self.torso or g.use_torso for g in goals)
            or bool(np.any(rows[:, torso_sl] != self.hold[torso_sl]))
        )
        path = {}
        travel = None
        if self.planar and any(goal.arm == self.planar.name for goal in goals):
            poses = planar_poses(rows[:, self.base_slice])
            travel = planar_matrices(poses)
            path[self.planar.name] = dict(deltas=rows[:, self.base_slice].tolist())
        for goal in goals:
            if goal.arm in path:
                continue
            use_torso = torso_moves and goal.arm != self.torso
            planner = self._chain(goal.arm, use_torso=use_torso)
            frames, tips = self.tool_points(
                goal.arm, rows[:, self._chain_columns(planner)], use_torso=use_torso
            )
            if travel is not None:
                frames = travel @ frames
                if tips is not None:
                    tips = np.einsum("nij,nj->ni", travel[:, :3, :3], tips) + travel[:, :3, 3]
            path[goal.arm] = dict(tool_positions=np.round(frames[:, :3, 3], 4).tolist())
            if tips is not None:
                path[goal.arm]["fingertip_positions"] = np.round(tips, 4).tolist()
        return path

    def forward_kinematics(self, target, positions):
        width = self.layout[target].stop - self.layout[target].start
        use_torso = self.torso is not None and target != self.torso and positions.shape[1] > width
        frames, tips = self.tool_points(target, positions, use_torso=use_torso)
        poses = [pose(frame) for frame in frames]
        if tips is not None:
            for item, tip in zip(poses, tips, strict=True):
                item["fingertip"] = tip.tolist()
        return dict(poses=poses)

    def fk_payload(self, arguments, *, max_rows=FK_ROWS):
        target = arguments["target"]
        if target not in self.targets:
            raise InvalidToolCall("target must be one of the configured targets")
        positions = numbers(arguments["joint_positions"])
        width = self.layout[target].stop - self.layout[target].start
        if (
            positions.ndim != 2
            or positions.shape[1] != width
            or not len(positions)
            or (max_rows is not None and len(positions) > max_rows)
            or positions.dtype.kind not in "iuf"
        ):
            count = "one or more" if max_rows is None else f"1 to {max_rows}"
            raise InvalidToolCall(f"joint_positions must be {count} rows of {width} numbers")
        if not np.isfinite(positions).all():
            raise InvalidToolCall("joint_positions must be finite")
        if "torso_joint_positions" not in arguments:
            return target, positions
        if self.torso is None or target == self.torso:
            raise InvalidToolCall("torso_joint_positions applies only to arm or head targets with a torso")
        torso_positions = numbers(arguments["torso_joint_positions"])
        torso_width = self.layout[self.torso].stop - self.layout[self.torso].start
        if (
            torso_positions.ndim != 2
            or torso_positions.shape != (len(positions), torso_width)
            or torso_positions.dtype.kind not in "iuf"
            or not np.isfinite(torso_positions).all()
        ):
            raise InvalidToolCall(
                f"torso_joint_positions must be {len(positions)} finite rows of {torso_width} numbers"
            )
        return target, np.hstack((torso_positions, positions))

    def timed(self, field, handler, *args):
        started = time.monotonic()
        try:
            return handler(*args)
        finally:
            self.on_timing(field, time.monotonic() - started)

    def admit(self, *, charged=False, query=False):
        if charged:
            self.inference_steps_used += 1
        if query:
            self.queries_used += 1
        self.on_admit(charged)

    def move(self, *, goals=(), actions=None):
        return self._move(goals, actions, self.plan)

    def navigate(self, target):
        """Route a call-relative displacement through the optional trusted navigator."""
        from sim.world.scene_graph import (  # noqa: PLC0415 (b) Load the planner only on use.
            NavigationError,
            execute_navigation,
            navigation_limits,
            plan_navigation,
        )

        try:
            navigation_limits(self.env)
        except NavigationError as error:
            raise InvalidToolCall(str(error)) from error
        origin = self.base()
        destination = origin @ planar_matrices(target)[0]
        target = planar_pose(destination)

        self.admit(charged=True)
        if self.warmup is not None:
            self.timed("planning_s", self.warmup.result)
        start = self.env.physics.frame

        reached = False
        for _ in range(ceil(SETTLE_SECONDS / self.env.physics.control_dt)):
            if not self.drive(0):
                break
        if self.reason is None:
            plan = self.timed("planning_s", plan_navigation, self.env, target)
            reached = self.timed(
                "execution_s", execute_navigation, self.env, plan.trajectory, self.drive
            ).reached

        frame = self._finish_motion(start)
        self.motion = dict(
            frames_executed=frame - start,
            targets=[],
            base_delta=planar_pose(np.linalg.inv(origin) @ self.base()).tolist(),
            status="stopped" if self.reason else ("executed" if reached else "failed"),
            failure_category="task_failure" if self.reason == "failure" else None,
        )
        if self.inference_steps_used >= self.max_inference_steps and self.reason is None:
            self.reason = "max_inference_steps"
        return dict(ok=True, result=dict(reached=reached, observation=self.observation()))

    def _finish_motion(self, start):
        # Confirm after the last applied target is in hold, before publishing poses and images.
        if self.reason == "success" and self.on_success is not None:
            self.obs, self.reason = self.on_success(self.obs)
        frame = self.env.physics.frame
        if frame != start and self.cameras is not None:
            self.obs = self.cameras.render(self.obs)
        return frame

    def _move(self, goals, actions, plan):
        self.admit(charged=True)
        start = self.env.physics.frame
        origin = self.base()
        targets = []
        error = None
        failure = None
        reason = None
        motion = None
        try:
            if goals:
                actions = self.timed("planning_s", plan, goals)
            motion = self.timed("execution_s", self.execute, actions)
        except PlanningFailure as exc:
            error = str(exc)
            failure = "planning_failed"
            reason = self.failure(exc.reason)
        frame = self._finish_motion(start)
        inverse = np.linalg.inv(origin)
        if self.planar:
            delta = motion.displacement() if motion is not None else planar_pose(inverse @ self.base())
        for goal in goals:
            if self.planar and goal.arm == self.planar.name:
                result = dict(target=goal.arm, reached_delta=delta.tolist())
                target = goal.base_delta
                if target is None and actions is not None:
                    target = planar_poses(actions[:, self.base_slice])[-1]
                    result["following"] = True
                if target is not None:
                    diff = delta - target
                    result.update(
                        position_error_m=float(np.linalg.norm(diff[:2])),
                        orientation_error_rad=float(abs(diff[2])),
                    )
                targets.append(result)
                continue
            actual = self._target_pose(goal.arm)
            pos = 0.0 if goal.arm == self.head else float(np.linalg.norm(actual[:3] - goal.world_pose[:3]))
            angle = quat_angle(actual[3:], goal.world_pose[3:])
            targets.append(
                dict(
                    target=goal.arm,
                    reached_pose=pose(inverse @ column_matrices([actual])[0]),
                    position_error_m=pos,
                    orientation_error_rad=angle,
                )
            )
        self.motion = dict(
            frames_executed=frame - start,
            targets=targets,
            status="failed" if failure else ("stopped" if self.reason else "executed"),
            failure_category=failure or ("task_failure" if self.reason == "failure" else None),
        )
        if self.planar:
            self.motion["base_delta"] = delta.tolist()
        if self.inference_steps_used >= self.max_inference_steps and not self.reason:
            self.reason = "max_inference_steps"
        result = dict(observation=self.observation())
        if error:
            reply = dict(ok=False, error=error, result=result)
            if reason is not None:
                reply["reason"] = reason
            return reply
        return dict(ok=True, result=result)

    def call(self, name, arguments):
        """Execute a tool at the current control frame and return its MCP payload."""
        try:
            if name not in self.allowed_tools():
                raise InvalidToolCall("unknown tool")
            if self.reason and not self._can_call_after_stop(name):
                raise InvalidToolCall("episode already ended")
            reply = self.request(name, arguments)
        except (InvalidToolCall, PlanningFailure) as error:
            reply = dict(ok=False, error=str(error))
            if isinstance(error, (InvalidGoal, PlanningFailure)):
                reply["reason"] = self.failure(error.reason)
        return dict(
            type="result",
            name=name,
            source_observation=self.id,
            status=self.status(),
            finished=bool(self.reason),
            stop_reason=self.reason,
            **reply,
        )

    def _can_call_after_stop(self, name):
        return False

    def request(self, name, arguments):
        if self.warmup is not None and name in ("move", "plan", "solve_ik", "forward_kinematics"):
            self.timed("planning_s", self.warmup.result)
        if name == "move":
            keys = set(arguments)
            if keys == {"actions"}:
                return self.move(actions=self.validate(arguments["actions"]))
            if keys == {"goals"}:
                return self.move(goals=self.goals(arguments["goals"]))
            raise InvalidToolCall("move requires exactly one of goals or actions")
        if name == "navigate":
            if arguments.keys() != {"target"}:
                raise InvalidToolCall("navigate requires a relative [dx, dy, dyaw].")
            return self.navigate(vector(arguments["target"], 3))
        if name == "done":
            if arguments:
                raise InvalidToolCall(f"{name} takes no arguments")
            self.admit()
            self.reason = name
            return dict(ok=True, result={})
        if name == "info":
            if arguments:
                raise InvalidToolCall("info takes no arguments")
            self.admit(query=True)
            return dict(ok=True, result=robot_info(self.env))
        if name == "plan":
            fields = {"goals", "obstacles"} if self.plan_obstacles else {"goals"}
            if "goals" not in arguments or arguments.keys() - fields:
                raise InvalidGoal(MotionFailure("invalid_goal", None, "Plan requires goals."))
            payload = self.goals(arguments["goals"])
            obstacles = self.parse_obstacles(arguments.get("obstacles"))
        elif name == "solve_ik" and arguments.keys() == {"candidates"}:
            payload = self.goals(arguments["candidates"], candidates=True)
        elif (
            name == "forward_kinematics"
            and {"target", "joint_positions"} <= arguments.keys()
            and arguments.keys()
            <= (
                {"target", "joint_positions", "torso_joint_positions"}
                if self.torso
                else {"target", "joint_positions"}
            )
        ):
            payload = self.fk_payload(arguments)
        elif name == "get_observation" and arguments.keys() <= (
            {"cameras", "pixels"} if self.depth else {"cameras"}
        ):
            views = self.views(arguments["cameras"]) if "cameras" in arguments else ()
            payload = self.pixels(arguments["pixels"]) if "pixels" in arguments else None
        else:
            raise InvalidToolCall(f"invalid arguments for {name}")
        self.admit(query=True)
        if name == "plan":
            plan = self.plan if obstacles is None else partial(self.plan, obstacles=obstacles)
            rows = self.timed("planning_s", plan, payload)
            result = dict(actions=rows.tolist(), path=self.path(rows, payload))
        elif name == "forward_kinematics":
            result = self.forward_kinematics(*payload)
        elif name == "solve_ik":
            result = self.timed("planning_s", self.solve_ik, payload)
        else:
            result = dict(observation=self.observation(views))
            if payload is not None:
                result["points"] = self.back_project(*payload)
        return dict(ok=True, result=result)

    def parse_obstacles(self, raw):
        """Validate caller-supplied boxes and transform them from robot_base into world space."""
        if raw is None:
            return None
        if not isinstance(raw, list) or len(raw) > MAX_OBSTACLES:
            raise InvalidToolCall(f"obstacles must be a list of at most {MAX_OBSTACLES} boxes")
        base = self.base()
        float32 = np.finfo(np.float32)
        seen = set()
        boxes = []
        for entry in raw:
            if not isinstance(entry, dict) or set(entry) != {"name", "dims", "pose"}:
                raise InvalidToolCall("each obstacle requires name, dims and pose")
            name = entry["name"]
            if not isinstance(name, str) or not name or name in seen:
                raise InvalidToolCall("obstacle names must be unique nonempty strings")
            seen.add(name)
            dims = vector(entry["dims"], 3)
            if np.any(dims <= 0):
                raise InvalidToolCall("obstacle dims must be positive")
            if np.any(dims > float32.max) or np.any(dims < float32.smallest_subnormal):
                raise InvalidToolCall("obstacle dims are outside the supported range")
            p = vector(entry["pose"], 7)
            if np.any(np.abs(p[:3]) > float32.max):
                raise InvalidToolCall("obstacle position is outside the supported range")
            quat = p[3:]
            if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-4):
                raise InvalidToolCall("obstacle pose quaternion must be unit wxyz")
            quat = quat / np.linalg.norm(quat)
            local = np.eye(4)
            local[:3, 3] = p[:3]
            local[:3, :3] = Rotation.from_quat(quat, scalar_first=True).as_matrix()
            world = base @ local
            if np.any(np.abs(world[:3, 3]) > float32.max):
                raise InvalidToolCall("obstacle position is outside the supported world-coordinate range")
            world_pose = np.r_[world[:3, 3], Rotation.from_matrix(world[:3, :3]).as_quat()]
            boxes.append((name, dims, world_pose))
        return tuple(boxes)


class RobotToolsPrivileged(RobotTools):
    """Scene ground truth, checkpoints and solver motions for a trusted simulator session."""

    SCENE_DESCRIPTION = (
        "Privileged: ground-truth poses, robot_base AABBs (bounds_base), oriented bounding boxes "
        "(obb_base, ready for plan obstacles), velocities, articulated joint positions/limits, "
        "link poses, and behavior states (e.g. lamp is_on) for scene objects."
    ) + FREE_QUERY_DESCRIPTION
    SCORE_DESCRIPTION = (
        "Privileged: live task verification score, per-node check status (passed, holds, credit, "
        "streak, description), norms, and diagnostics."
    ) + FREE_QUERY_DESCRIPTION
    OBSTACLES_DESCRIPTION = (
        "Optional box obstacles in robot_base for cuRobo collision avoidance. Use obb_base entries "
        "from get_scene_state."
    )

    def __init__(
        self,
        env,
        obs,
        max_inference_steps,
        advance,
        *,
        cameras,
        depth=False,
        delay=None,
        on_reset=None,
        on_checkpoint=None,
        on_rollback=None,
        on_admit=lambda charged: None,
        on_timing=lambda field, elapsed: None,
        hooks: SessionHooks | None = None,
    ):
        self.api = env.privileged
        if env.physics is None or (env.term is None and cameras is not None):
            raise ValueError(
                "Load a scene before creating a headless toolbox or an evaluated scene for camera tools"
            )
        super().__init__(
            env,
            obs,
            max_inference_steps,
            advance,
            cameras=cameras,
            depth=depth,
            delay=delay,
            on_admit=on_admit,
            on_timing=on_timing,
        )
        self.on_reset, self.on_checkpoint, self.on_rollback = on_reset, on_checkpoint, on_rollback
        self.physics, self.task = env.physics, env.task
        self.hooks = hooks
        self._row_size = sum(sl.stop - sl.start for sl in self.layout.values())
        self.geometry = _Geometry(env)
        self._jaws = {}

    def allowed_tools(self):
        names = list(super().allowed_tools())
        names.extend(("get_scene_state", "get_score"))
        if self.on_checkpoint is not None:
            names.append("save_checkpoint")
        if self.on_rollback is not None:
            names.append("rollback")
        if self.on_reset is not None:
            names.append("reset_episode")
        names.extend(SOLVER_PREFIX + name for name in SOLVER_TOOLS)
        names.extend(WORLD_QUERIES)
        return tuple(names)

    def specs(self):
        tools = {tool.name: tool for tool in super().specs()}
        goals = tools["plan"].inputSchema["properties"]["goals"]
        goal = goals["items"]["anyOf"][0] if self.planar else goals["items"]
        actions = tools["move"].inputSchema["properties"]["actions"]
        num = {"type": "number"}
        free = FREE_QUERY_DESCRIPTION
        parameters, descriptions = {}, {}
        obstacles = obstacle_schema(self.OBSTACLES_DESCRIPTION)
        speed_scale = dict(
            type="number",
            exclusiveMinimum=0,
            maximum=1,
            description="Optional timing scale in (0, 1], default 1.0. "
            "0.5 takes roughly twice as many control steps (slower near contact or while carrying).",
        )
        priv_goal = obj(
            {
                **goal["properties"],
                "joint_positions": dict(
                    array(num, 1),
                    description="Optional joint-space goal for this arm (mutually exclusive with "
                    "position and quaternion_wxyz).",
                ),
            },
            ["target"],
        )
        priv_goal["anyOf"] = [
            {"required": [key]} for key in priv_goal["properties"] if key not in ("target", "use_torso")
        ]
        if self.planar:
            priv_goal = {"anyOf": [priv_goal, goals["items"]["anyOf"][1]]}
        priv_goals = dict(
            array(priv_goal, 1, goals["maxItems"]),
            description=goals["description"]
            + " In privileged mode, a goal may specify joint_positions instead of pose.",
        )
        qpos_field = dict(
            array(num, len(self.hold), len(self.hold)),
            description="Full-robot target action row (same layout as hold_action) for joint-space "
            "planning with cuRobo. Mutually exclusive with goals.",
        )
        parameters["plan"] = dict(
            obj(
                {
                    "goals": priv_goals,
                    "qpos": qpos_field,
                    "obstacles": obstacles,
                    "speed_scale": speed_scale,
                }
            ),
            minProperties=1,
        )
        parameters["move"] = dict(
            obj(
                {
                    "goals": priv_goals,
                    "actions": actions,
                    "obstacles": obstacles,
                    "speed_scale": speed_scale,
                }
            ),
            minProperties=1,
        )
        tools["plan"].description += (
            " Privileged options: pass obstacles (box list in robot_base) for cuRobo collision "
            "avoidance, speed_scale in (0, 1] to scale timing, or joint_positions/qpos for "
            "collision-free joint-space planning."
        )
        tools["move"].description += (
            " Privileged options: when moving with goals, optional obstacles and speed_scale are "
            "supported. An automatic checkpoint ('last') is saved right before each move."
        )
        parameters["get_scene_state"] = obj(
            {
                "objects": dict(
                    array(dict(type="string"), 1),
                    uniqueItems=True,
                    description="Optional list of object instance_ids to return; omit for all objects.",
                )
            }
        )
        descriptions["get_scene_state"] = self.SCENE_DESCRIPTION
        parameters["get_score"] = obj(
            {
                "include_params": dict(
                    type="boolean",
                    description="Include raw task success.params when true (default false).",
                )
            }
        )
        descriptions["get_score"] = self.SCORE_DESCRIPTION
        if self.on_checkpoint is not None:
            parameters["save_checkpoint"] = obj(
                {"name": dict(type="string", minLength=1, description="Checkpoint label to save.")},
                ["name"],
            )
            descriptions["save_checkpoint"] = (
                "Privileged: save an exact snapshot of simulation physics, behaviors, task score, "
                "and recorded trajectory length under name so you can rollback later." + free
            )
        if self.on_rollback is not None:
            parameters["rollback"] = obj(
                {
                    "name": dict(
                        type="string",
                        minLength=1,
                        description=(
                            "Checkpoint name to restore (defaults to 'last', before the last move)."
                        ),
                    )
                }
            )
            descriptions["rollback"] = (
                "Privileged: restore simulation, behaviors, task score, and recorded trajectory "
                "back to a saved checkpoint (truncating rolled-back actions from the final witness)." + free
            )
        if self.on_reset is not None:
            parameters["reset_episode"] = obj({})
            descriptions["reset_episode"] = (
                "Privileged: reset the episode back to frame 0 and clear the recorded trajectory." + free
            )
        for name, schema in parameters.items():
            if name in tools:
                tools[name].inputSchema = schema
            else:
                tools[name] = types.Tool(name=name, description=descriptions[name], inputSchema=schema)
        for name in SOLVER_TOOLS:
            handler = self._solver_handler(name)
            parameters = inspect.signature(handler).parameters
            fields = {key: {"type": SOLVER_ARGUMENT_TYPES.get(key, "number")} for key in parameters}
            required = [
                key for key, parameter in parameters.items() if parameter.default is inspect.Parameter.empty
            ]
            tool = types.Tool(
                name=SOLVER_PREFIX + name,
                description=inspect.getdoc(handler),
                inputSchema=obj(fields, required),
            )
            _describe_solver_arguments(tool)
            tools[tool.name] = tool
        for name, (description, properties) in WORLD_QUERIES.items():
            tools[name] = types.Tool(
                name=name, description=description, inputSchema=obj(properties, properties)
            )
        return list(tools.values())

    def plan(self, goals, *, obstacles=None, speed_scale=1.0):
        if self.planar and any(g.arm == self.planar.name for g in goals):
            return self._plan_mobile(goals, obstacles, speed_scale=speed_scale)
        return self._plan(
            goals,
            partial(self.plan_arm, obstacles=obstacles, speed_scale=speed_scale),
            partial(self.plan_coupled, obstacles=obstacles, speed_scale=speed_scale),
            obstacles=obstacles,
        )

    def plan_coupled(self, planner, poses, *, obstacles=None, speed_scale=1.0, use_posture=True):
        return planner.plan(poses, obstacles=obstacles, speed_scale=speed_scale, use_posture=use_posture)

    def plan_arm(self, goal, *, obstacles=None, speed_scale=1.0, use_posture=True):
        planner = self._chain(goal.arm, use_torso=goal.use_torso)
        result = None
        if goal.cartesian:
            result = planner.plan(
                goal.world_pose, obstacles=obstacles, speed_scale=speed_scale, use_posture=use_posture
            )
        elif goal.joint_positions is not None:
            result = planner.plan_joints(goal.joint_positions, obstacles=obstacles, speed_scale=speed_scale)
        return self._arm_rows(goal, planner, result)

    def move(self, *, goals=(), actions=None, obstacles=None, speed_scale=1.0):
        if self.on_checkpoint is not None:
            self.on_checkpoint("last")
        return self._move(goals, actions, partial(self.plan, obstacles=obstacles, speed_scale=speed_scale))

    def request(self, name, arguments):
        if name.startswith(SOLVER_PREFIX):
            return self._solver_request(name.removeprefix(SOLVER_PREFIX), arguments)
        if name in WORLD_QUERIES:
            return self._world_request(name, arguments)
        if name in ("plan", "move") and self.warmup is not None:
            self.timed("planning_s", self.warmup.result)
        if name == "move":
            keys = set(arguments)
            if keys == {"actions"}:
                return self.move(actions=self.validate(arguments["actions"]))
            if "goals" in keys and keys <= {"goals", "obstacles", "speed_scale"}:
                return self.move(
                    goals=self.goals(arguments["goals"], parse=self._joint_goal),
                    obstacles=self.parse_obstacles(arguments.get("obstacles")),
                    speed_scale=self.parse_speed_scale(arguments.get("speed_scale")),
                )
            raise InvalidToolCall("move requires exactly one of goals or actions")
        if name == "plan":
            keys = set(arguments)
            has_goals, has_qpos = "goals" in keys, "qpos" in keys
            if has_goals == has_qpos or not keys <= {"goals", "qpos", "obstacles", "speed_scale"}:
                raise InvalidGoal(
                    MotionFailure("invalid_goal", None, "Plan requires exactly one of goals or qpos.")
                )
            obstacles = self.parse_obstacles(arguments.get("obstacles"))
            speed_scale = self.parse_speed_scale(arguments.get("speed_scale"))
            goals = (
                self.goals(arguments["goals"], parse=self._joint_goal)
                if has_goals
                else self.qpos_goals(arguments["qpos"])
            )
            self.admit(query=True)
            rows = self.timed(
                "planning_s", partial(self.plan, obstacles=obstacles, speed_scale=speed_scale), goals
            )
            return dict(
                ok=True, result=dict(actions=rows.tolist(), path=self.path(rows, goals), num_steps=len(rows))
            )
        if name == "get_scene_state":
            if not set(arguments) <= {"objects"}:
                raise InvalidToolCall("get_scene_state accepts only optional objects")
            self.admit(query=True)
            return dict(ok=True, result=self.scene_state(arguments.get("objects")))
        if name == "get_score":
            if not set(arguments) <= {"include_params"}:
                raise InvalidToolCall("get_score accepts only optional include_params")
            include_params = arguments.get("include_params", False)
            if not isinstance(include_params, bool):
                raise InvalidToolCall("include_params must be a boolean")
            self.admit(query=True)
            return dict(ok=True, result=self.score_state(include_params=include_params))
        if name == "save_checkpoint":
            if set(arguments) != {"name"} or not isinstance(arguments["name"], str) or not arguments["name"]:
                raise InvalidToolCall("save_checkpoint requires a nonempty name string")
            self.admit(query=True)
            return dict(ok=True, result=self.on_checkpoint(arguments["name"]))
        if name == "rollback":
            if not set(arguments) <= {"name"}:
                raise InvalidToolCall("rollback accepts only optional name")
            target = arguments.get("name", "last")
            if not isinstance(target, str) or not target:
                raise InvalidToolCall("rollback name must be a nonempty string")
            self.admit(query=True)
            return dict(ok=True, result=self.on_rollback(target))
        if name == "reset_episode":
            if arguments:
                raise InvalidToolCall("reset_episode takes no arguments")
            self.admit(query=True)
            return dict(ok=True, result=self.on_reset())
        return super().request(name, arguments)

    def parse_speed_scale(self, raw):
        if raw is None:
            return 1.0
        if type(raw) is bool or not isinstance(raw, (int, float)) or not np.isfinite(raw):
            raise InvalidToolCall("speed_scale must be a finite number in (0, 1]")
        value = float(raw)
        if not 0 < value <= 1.0:
            raise InvalidToolCall("speed_scale must be in (0, 1]")
        return value

    def qpos_goals(self, raw):
        target = vector(raw, len(self.hold))
        if np.any(target < self.lower) or np.any(target > self.upper):
            raise InvalidToolCall("qpos target outside robot limits")
        goals = []
        for name in self.targets:
            sl = self.layout[name]
            gripper = self.grippers.get(name)
            closure = float(target[self.layout[gripper.name]][0]) if gripper is not None else None
            goals.append(Goal(name, self._target_pose(name).copy(), False, closure, target[sl].copy()))
        if self.planar and target[self.base_slice].any():
            dx, dy, yaw = target[self.base_slice]
            goals.append(self._base_goal(dict(target=self.planar.name, position_xy=[dx, dy], yaw=yaw)))
        return goals

    def scene_state(self, names=None):
        env = self.env
        base = self.base()
        inverse = np.linalg.inv(base)
        rot_inv = inverse[:3, :3]
        behaviors = {b.obj.name: behavior_state(b) for b in env.physics.behaviors}
        all_objects = {o.name: o for o in env.task.all_objects}
        if names is None:
            selected = list(all_objects)
        else:
            if not isinstance(names, list) or not names or any(n not in all_objects for n in names):
                raise InvalidToolCall(f"objects must list names from {sorted(all_objects)}")
            selected = list(dict.fromkeys(names))
        objects = {}
        for name in selected:
            obj_spec = all_objects[name]
            world_pose = env.root_pose(name)
            mat_base = inverse @ column_matrices([world_pose])[0]
            entry = dict(
                asset_id=obj_spec.asset,
                kind=obj_spec.kind,
                fixed=bool(obj_spec.fixed),
                collision=bool(obj_spec.collision),
                pose=pose(mat_base),
                linear_velocity=(rot_inv @ env.lin_vel(name)).tolist(),
                angular_velocity=(rot_inv @ env.ang_vel(name)).tolist(),
            )
            if obj_spec.usd_path is not None:
                lo_local, hi_local = env.bounds_local(name)
                dims = hi_local - lo_local
                center_local = 0.5 * (lo_local + hi_local)
                center_base = mat_base[:3, :3] @ center_local + mat_base[:3, 3]
                quat_wxyz = Rotation.from_matrix(mat_base[:3, :3]).as_quat(scalar_first=True)
                corners_w = env.bounds_corners_world(name)
                corners_b = corners_w @ rot_inv.T + inverse[:3, 3]
                lo_b, hi_b = corners_b.min(axis=0), corners_b.max(axis=0)
                entry["bounds_base"] = dict(
                    min=lo_b.tolist(),
                    max=hi_b.tolist(),
                    center=(0.5 * (lo_b + hi_b)).tolist(),
                    size=(hi_b - lo_b).tolist(),
                )
                entry["obb_base"] = dict(
                    dims=dims.tolist(),
                    pose=[*center_base.tolist(), *quat_wxyz.tolist()],
                )
            if obj_spec.kind == "articulation":
                joints = {}
                for jname, _, _, low, high in env.object_joints(name):
                    q, qd = env.joint_state(name, jname)
                    joints[jname] = dict(
                        position=float(q), velocity=float(qd), limits=[float(low), float(high)]
                    )
                for jname, val in obj_spec.locked_joint_positions:
                    joints.setdefault(
                        jname, dict(position=float(val), velocity=0.0, limits=[float(val), float(val)])
                    )
                entry["joints"] = joints
                frames = env.rigid_links(name)
                if len(frames) > 1:
                    links = {}
                    for frame_idx in frames:
                        lname = env.rigid_labels[frame_idx].rsplit("/", 1)[-1]
                        lmat = inverse @ column_matrices([env.rigid_pose(frame_idx)])[0]
                        com_b = rot_inv @ env.body_center_of_mass(frame_idx) + inverse[:3, 3]
                        links[lname] = dict(pose=pose(lmat), com_position=com_b.tolist())
                    entry["links"] = links
            if name in behaviors:
                entry["behavior"] = behaviors[name]
            objects[name] = entry
        base_pose_w = pose(base)
        return dict(
            reference_frame="robot_base",
            frame=env.physics.frame,
            sim_time=env.physics.sim_time,
            robot_base_pose_w=[*base_pose_w["position"], *base_pose_w["quaternion_wxyz"]],
            objects=objects,
        )

    def score_state(self, *, include_params=False):
        term = self.env.term
        if term is None:
            return dict(available=False)
        result = term.result()
        descriptions = term.descriptions()
        for item in result["checks"]:
            if item["name"] in descriptions:
                item["description"] = descriptions[item["name"]]
        payload = dict(
            available=True,
            frame=self.env.physics.frame,
            goals_settled=bool(term.goals_settled()),
            failed=bool(term.failed),
            first_success_step=term.first_success_step,
            **result,
        )
        if include_params:
            payload["params"] = plain(self.env.task.success_params)
        return payload

    def world_scene_state(self, names=None):
        """Read the scene in world coordinates using the privileged Env interface."""
        try:
            return _json_value(self.api.scene(names))
        except (ValueError, KeyError, TypeError) as error:
            raise InvalidToolCall(str(error)) from error

    def world_score_state(self, *, include_params=False):
        """Read the full live scoring graph used by the authoring session."""
        score = self.api.score()
        if not include_params:
            for item in (*score["checks"], *score["norms"]):
                del item["params"]
        return _json_value(score | {"goals_settled": self.env.term.goals_settled()})

    def grasp_candidates(
        self,
        arm,
        subject,
        *,
        count=8,
        samples=120,
        seed=0,
        approach_m=0.07,
        preferred=(0, 0, -1),
        cone_deg=35,
        jaw_clearance_m=0.010,
        pad_depths=GRASP_PAD_DEPTHS,
        payload_poses=(),
        diagnostics: GraspSearch | None = None,
    ) -> tuple[GraspCandidate, ...]:
        """Rank antipodal samples with clear approaches and optional reachable payload poses."""
        self._active(require_score=False)
        if min(count, samples) < 1 or min(approach_m, jaw_clearance_m) <= 0 or not 0 < cone_deg < 90:
            raise ValueError("Expected positive sampling limits and a friction cone in (0, 90) degrees")
        bodies = self.env.rigid_links(subject)
        mesh = self.geometry.mesh(bodies)
        chain = self.env.ik_chain(arm)
        payload_poses = tuple(_pose(pose, arm) for pose in payload_poses)
        depths = tuple(pad_depths)
        if not depths or not all(0 < depth < 1 for depth in depths):
            raise ValueError("pad_depths must contain fractions in (0, 1)")
        sections = self._jaw_geometry(arm, depths)
        preferred = _direction(preferred)
        first = sections[0]
        local = np.column_stack((first.approach, first.closing, np.cross(first.approach, first.closing)))
        ranked = []
        reference = chain.pose()
        subject_pose = self.env.root_pose(subject).copy()
        center = (mesh.bounds[0] + mesh.bounds[1]) / 2
        for a, b, alignment in _opposing_pairs(
            mesh, samples, np.random.default_rng(seed), np.cos(np.deg2rad(cone_deg))
        ):
            width = np.linalg.norm(b - a)
            required = width + jaw_clearance_m
            midpoint = (a + b) / 2
            for jaws in sections:
                if not jaws.minimum_m < width or required > jaws.maximum_m:
                    continue
                opening = (required - jaws.minimum_m) / (jaws.maximum_m - jaws.minimum_m)
                for jaw in ((b - a) / width, (a - b) / width):
                    for approach in _approach_axes(preferred, jaw):
                        basis = np.column_stack((approach, jaw, np.cross(approach, jaw)))
                        rotation = Rotation.from_matrix(basis @ local.T)
                        pose = np.r_[midpoint - rotation.apply(jaws.pad), rotation.as_quat()]
                        start = pose.copy()
                        start[:3] -= approach_m * approach
                        score = (
                            alignment
                            + 0.7 * (approach @ preferred)
                            - 3 * np.linalg.norm(midpoint - center)
                            - 0.4 * np.linalg.norm(start[:3] - reference[:3])
                        )
                        ranked.append(
                            GraspCandidate(
                                arm,
                                subject,
                                pose,
                                start,
                                subject_pose,
                                np.stack((a, b)),
                                width,
                                opening,
                                score,
                            )
                        )
        ranked.sort(key=lambda candidate: candidate.rank, reverse=True)
        if (
            seed == 0
            and approach_m == 0.07
            and cone_deg == 35
            and jaw_clearance_m == 0.010
            and depths == GRASP_PAD_DEPTHS
            and np.array_equal(preferred, (0, 0, -1))
        ):
            ranked[:0] = [candidate.at_pose(subject_pose) for candidate in self._grasp_seeds(arm, subject)]
        if diagnostics is not None:
            diagnostics.generated = len(ranked)
        selected = []
        transit = _Follow()
        contact = _Follow((subject,))
        for start in range(0, len(ranked), 16):
            batch = ranked[start : start + 16]
            solutions = chain.solve_many(tuple(candidate.approach_pose for candidate in batch))
            for candidate, solution in zip(batch, solutions, strict=True):
                if diagnostics is not None:
                    diagnostics.tested += 1
                if solution.reason:
                    if diagnostics is not None:
                        diagnostics.ik_rejected += 1
                    continue
                if any(_near_grasp(candidate, other) for other in selected):
                    continue
                row = self._hold()
                row[self.layout[arm]] = solution.joint_positions
                row[self.layout[self.env.gripper(arm).name]] = candidate.opening
                at_approach = True
                try:
                    self._check_rows(row[None], (arm,), transit, sample_openings=True)
                    at_approach = False
                    segment = _cartesian_segment(candidate.approach_pose, candidate.pose)
                    rows = self._waypoint_rows((arm,), segment[:, None], row)
                    self._check_rows(rows, (arm,), contact, sample_openings=True)
                except _MotionError as error:
                    if diagnostics is not None:
                        if at_approach:
                            diagnostics.approach_rejected += 1
                        else:
                            diagnostics.path_rejected += 1
                        if diagnostics.first_path_error is None:
                            diagnostics.first_path_error = str(error)
                    continue
                if payload_poses:
                    local_tool = _relative(candidate.subject_pose, candidate.pose)
                    goals = tuple(_compose(pose, local_tool) for pose in payload_poses)
                    if any(result.reason for result in chain.solve_many(goals, rows[-1, self.layout[arm]])):
                        if diagnostics is not None:
                            diagnostics.payload_rejected += 1
                        continue
                selected.append(candidate)
                if len(selected) == count:
                    return tuple(selected)
        return tuple(selected)

    def placement_candidates(
        self,
        arm,
        subject,
        region: PlacementRegion,
        *,
        count=8,
        grid=3,
        yaws=(0.0, np.pi / 2),
        clearance_m=0.001,
        approach=(0, 0, 0.06),
        release_clearance_m=0.0,
        diagnostics: PlacementSearch | None = None,
    ) -> tuple[PlacementCandidate, ...]:
        """Find stable rigid poses with a reachable approach and descent for the current grasp."""
        self._active()
        if not self._grasped(arm, subject):
            raise ValueError(f"{arm} must hold {subject}")
        lo, hi = np.asarray(region.lower), np.asarray(region.upper)
        if (
            lo.shape != (3,)
            or hi.shape != (3,)
            or not np.isfinite((lo, hi)).all()
            or np.any(lo >= hi)
            or min(count, grid) < 1
            or not 0 < clearance_m <= 0.01
            or not len(yaws)
            or not np.isfinite(yaws).all()
            or region.support == subject
        ):
            raise ValueError("Expected a finite support region, yaw samples and positive sampling limits")
        body = self._rigid_body(subject)
        offset = _vector(approach, 3)
        release_clearance = _release_clearance(release_clearance_m)
        mesh, support = self.geometry.mesh((body,)), self.geometry.support_mesh(region.support)
        root = self.env.rigid_pose(body)
        vertices = inverse_transform_points(root, mesh.vertices)
        com = inverse_transform_points(root, self.env.body_center_of_mass(body))
        xy_samples = _search_xy((lo, hi), grid)
        selected = []
        current = Rotation.from_quat(root[3:])
        orientations = sorted(
            _stable_orientations(vertices, mesh.faces, com, current, yaws, clearance_m),
            key=lambda option: ((current.inv() * option[0]).magnitude(), -option[1]),
        )
        for orientation, margin in orientations:
            rotated = orientation.apply(vertices)
            bottom = rotated[:, 2].min()
            patch = np.unique(rotated[rotated[:, 2] <= bottom + clearance_m, :2], axis=0)
            planar_com = orientation.apply(com)[:2]
            center = patch.mean(axis=0)
            footprint = ConvexHull(patch)
            anchors = patch[footprint.vertices]
            edges = (anchors + np.roll(anchors, 1, axis=0)) / 2
            patch = np.vstack((anchors, edges, (2 * anchors + center) / 3, center))
            for xy in xy_samples:
                translation = xy - planar_com
                ground = _support_height(support, patch + translation, lo, hi, clearance_m)
                if ground is None:
                    continue
                height, samples = ground
                support_margin = _support_margin(samples[:, :2], xy)
                if support_margin <= 0:
                    continue
                pos = np.r_[translation, height - bottom + clearance_m]
                placed = rotated + pos
                if (
                    np.any(placed[:, :2] < lo[:2])
                    or np.any(placed[:, :2] > hi[:2])
                    or placed[:, 2].max() > hi[2]
                ):
                    continue
                pose = np.r_[pos, orientation.as_quat()]
                poses = self.env.body_q.copy()
                poses[body] = pose
                if diagnostics is not None:
                    diagnostics.supported += 1
                if self.geometry.contacts(poses).blocked((body,), {}, GEOMETRY_TOLERANCE_M):
                    if diagnostics is not None:
                        diagnostics.collision_rejected += 1
                    continue
                target = self._tool_for_object(arm, subject, pose + release_clearance)
                if not self._placement_reachable(arm, subject, region.support, target, offset, diagnostics):
                    continue
                selected.append(
                    PlacementCandidate(subject, region.support, pose, min(margin, support_margin), samples)
                )
                if len(selected) == count:
                    return tuple(selected)
        return tuple(selected)

    def articulated_path(
        self,
        subject,
        joint,
        target,
        contacts: Sequence[ArmContact],
        *,
        joint_step=None,
    ) -> ArticulatedPath:
        """Sample tool poses rigidly attached to the moving joint's child frame."""
        self._active()
        available = {name: (q, kind, lo, hi) for name, q, kind, lo, hi in self.physics.object_joints(subject)}
        if joint not in available:
            raise ValueError(f"{subject}/{joint} needs a bounded independent revolute or prismatic joint")
        q, kind, lo, hi = available[joint]
        if not lo <= target <= hi:
            raise ValueError(f"Joint target must be within [{lo:g}, {hi:g}]")
        arm_names = tuple(contact.arm for contact in contacts)
        if not 1 <= len(contacts) <= 2 or len(set(arm_names)) != len(contacts):
            raise ValueError("Supply one or two distinct arm contacts")
        current = float(self.env.joint_q[q])
        child = self._joint_child(subject, joint)
        initial = self.env.rigid_pose(child)
        tools = tuple(_pose(contact.pose, contact.arm) for contact in contacts)
        points = tuple(_vector(contact.tool_point, 3) for contact in contacts)
        if joint_step is None:
            if kind == newton.JointType.REVOLUTE:
                radius = max(
                    np.linalg.norm(
                        (pose[:3] if contact.follow_orientation else transform_points(pose, point))
                        - initial[:3]
                    )
                    for pose, point, contact in zip(tools, points, contacts, strict=True)
                )
                joint_step = min(ROTATION_STEP_RAD, POSITION_STEP_M / radius) if radius else ROTATION_STEP_RAD
            else:
                joint_step = POSITION_STEP_M
        if not np.isfinite(joint_step) or joint_step <= 0:
            raise ValueError("joint_step must be positive")
        positions = np.linspace(current, target, 1 + max(1, ceil(abs(target - current) / joint_step)))
        poses = tuple(
            tuple(
                _carry_contact(initial, frame, tool, point, contact.follow_orientation)
                for contact, tool, point in zip(contacts, tools, points, strict=True)
            )
            for position in positions
            for frame in (self.geometry.poses((((q,), position),))[child],)
        )
        return ArticulatedPath(subject, joint, positions, arm_names, np.asarray(poses))

    def move_world(self, arm, pose, *, held=None, contents=(), speed_scale=0.6) -> ActionResult:
        """Transit to a world tool pose with scene and optional measured payload collision checking."""
        if contents and held is None:
            raise ValueError("Contents require a held container")
        follow = _Follow(load=_Load(arm, held, tuple(contents)) if held is not None else None)
        return self._action(lambda rows: self._transit(rows, arm, pose, follow, speed_scale, phase="Move"))

    def pick(
        self,
        candidate: GraspCandidate,
        *,
        lift=(0, 0, 0.08),
        supports=(),
        contents=(),
        hold_s=0.35,
    ) -> ActionResult:
        """Approach an antipodal grasp, close, confirm force and lift the object."""
        arm, subject = candidate.arm, candidate.subject

        def run(rows):
            self._acquire(rows, candidate, hold_s)
            before = self.env.root_pose(subject).copy()
            target = self.env.eef_pose(arm).copy()
            displacement = _vector(lift, 3)
            target[:3] += displacement
            load = _Load(arm, subject, tuple(contents))
            options = _Follow(load=load, load_contacts=tuple(supports), departing=True)
            self._follow_to(rows, (ArmContact(arm, target),), options)
            self._require_grasp(arm, subject, phase="Lift")
            if np.linalg.norm(self.env.root_pose(subject)[:3] - before[:3] - displacement) > 0.025:
                raise _MotionError("Object did not follow the lift")

        return self._action(run)

    def place(
        self,
        arm,
        candidate: PlacementCandidate,
        *,
        approach=(0, 0, 0.06),
        contents=(),
        release_clearance_m=0.0,
        settle_s=0.4,
        tolerance_m=0.02,
        tolerance_rad=0.20,
    ) -> ActionResult:
        """Lower the measured payload to a stable candidate, release and retreat."""
        subject = candidate.subject
        release = _pose(candidate.pose, arm) + _release_clearance(release_clearance_m)
        follow = _Follow(load=_Load(arm, subject, tuple(contents)), load_contacts=(candidate.support,))

        def run(rows):
            self._require_grasp(arm, subject)
            offset = _vector(approach, 3)
            target = self._tool_for_object(arm, subject, release)
            prepose = target.copy()
            prepose[:3] += offset
            self._transit(rows, arm, prepose, _Follow(load=follow.load), 0.5, phase="Placement approach")
            target = self._tool_for_object(arm, subject, release)
            self._follow_to(rows, (ArmContact(arm, target),), follow)
            self._require_grasp(arm, subject, phase="Placement descent")
            self._grip(rows, arm, 1.0, settle_s)
            retreat = self.env.eef_pose(arm).copy()
            retreat[:3] += offset
            self._follow_to(rows, (ArmContact(arm, retreat),), _Follow((subject,)))
            self._wait(rows, settle_s)
            position, angle = _pose_error(self.env.root_pose(subject), candidate.pose)
            contact = self.env.object_contact(subject, candidate.support) or (
                not self.env.rigid_links(candidate.support)
                and any(
                    load.parent == candidate.support and load.upward > 0
                    for load in rigid_contact_loads(self.env, subject)
                )
            )
            if position > tolerance_m or angle > tolerance_rad or not contact:
                raise _MotionError(
                    f"Placement on {candidate.support} failed at pose error {position:.4f} m, {angle:.3f} rad"
                )

        return self._action(run)

    def push(
        self,
        arm,
        subject,
        start_pose,
        displacement,
        *,
        approach_pose=None,
        tolerance_m=0.005,
        stroke_direction=None,
        max_stroke_m=None,
        tool_point=None,
        retreat_m=0.0,
        settle_s=0.15,
    ) -> ActionResult:
        """Push a rigid object along a tool stroke and measure progress along the requested displacement."""
        delta = _vector(displacement, 3)
        direction = _direction(delta)
        distance = float(np.linalg.norm(delta))
        stroke_axis = direction if stroke_direction is None else _direction(stroke_direction)
        projection = 1.0 if stroke_direction is None else float(stroke_axis @ direction)
        if projection <= 0:
            raise ValueError("stroke_direction must project forward along displacement")
        required_stroke = distance / projection
        stroke = required_stroke if max_stroke_m is None else max_stroke_m
        if (
            not np.isfinite(stroke)
            or stroke < required_stroke
            or not np.isfinite(tolerance_m)
            or not 0 < tolerance_m < distance
        ):
            raise ValueError(
                "Expected max_stroke_m ≥ projected stroke length and a smaller positive tolerance_m"
            )
        if not np.isfinite(retreat_m) or retreat_m < 0:
            raise ValueError("Expected a nonnegative retreat_m")
        start = _pose(start_pose, arm)
        point = None if tool_point is None else _vector(tool_point, 3)

        def run(rows):
            initial = self.env.root_pose(subject).copy()
            tip = transform_points(start, point) if point is not None else None
            anchor = inverse_transform_points(initial, tip) if tip is not None else None
            self._reach_contacts(rows, subject, (ArmContact(arm, start_pose, approach_pose=approach_pose),))
            options = _Follow((subject,), push=_Push(arm, subject, stroke_axis))
            current = self.env.root_pose(subject)
            passed = float((current[:3] - initial[:3]) @ direction)
            travelled = 0.0
            while passed < distance - tolerance_m and travelled < stroke:
                travelled += min(POSITION_STEP_M, stroke - travelled, (distance - passed) / projection)
                target = start.copy()
                target[:3] += travelled * stroke_axis
                if anchor is not None:
                    drift = transform_points(current, anchor) - tip
                    target[:3] += drift - (drift @ stroke_axis) * stroke_axis
                try:
                    self._follow_to(rows, (ArmContact(arm, target),), options)
                except _MotionError as error:
                    raise _MotionError(f"Push at {passed:.4f}/{distance:.4f} m: {error}") from error
                current = self.env.root_pose(subject)
                passed = float((current[:3] - initial[:3]) @ direction)
            if retreat_m > 0 and passed >= distance - tolerance_m:
                retreat = self.env.eef_pose(arm).copy()
                retreat[:3] -= retreat_m * stroke_axis
                self._follow_to(rows, (ArmContact(arm, retreat),), _Follow((subject,)))
            self._wait(rows, settle_s)
            moved = self.env.root_pose(subject)[:3] - initial[:3]
            actual = float(moved @ direction)
            if actual < distance - tolerance_m:
                lateral = np.linalg.norm(moved - actual * direction)
                raise _MotionError(
                    f"Pushed {subject} {actual:.4f}/{distance:.4f} m with {travelled:.4f} m tool stroke "
                    f"and {lateral:.4f} m lateral movement"
                )

        return self._action(run)

    def pour(
        self,
        arm,
        subject,
        pivot,
        axis,
        angle_rad,
        *,
        contents=(),
        arc_clearance_m=0.0,
        hold_s=0.6,
        return_upright=True,
    ) -> ActionResult:
        """Tilt around a world axis, optionally elevating the middle of the arc for clearance."""
        pivot, axis = _vector(pivot, 3), _direction(axis)
        if not np.isfinite(angle_rad) or angle_rad == 0:
            raise ValueError("Expected a finite nonzero tilt angle")
        if not np.isfinite(arc_clearance_m) or arc_clearance_m < 0:
            raise ValueError("Expected a nonnegative arc_clearance_m")

        def run(rows):
            self._require_grasp(arm, subject)
            tool = self.env.eef_pose(arm).copy()
            payload = self.env.root_pose(subject).copy()
            poses = self._pour_poses(tool, pivot, axis, angle_rad, arc_clearance_m)
            options = _Follow(load=_Load(arm, subject, tuple(contents)), release_contents=True)
            self._follow(rows, (arm,), poses[:, None], options)
            self._wait(rows, hold_s)
            tilted = _compose(poses[-1], _relative(tool, payload))
            self._require_payload_pose(arm, subject, tilted, phase="Tilt", tolerance_m=0.025)
            if return_upright:
                self._follow(rows, (arm,), poses[::-1, None], options)
                self._require_payload_pose(arm, subject, payload, phase="Return upright", tolerance_m=0.025)

        return self._action(run)

    def open_close(
        self,
        subject,
        joint,
        target,
        contacts: Sequence[ArmContact],
        *,
        hold_s=0.30,
        tolerance=None,
    ) -> ActionResult:
        """Follow a handle or pusher through a bounded revolute or prismatic motion."""
        return self._action(
            lambda rows: self._actuate(rows, subject, joint, target, contacts, hold_s, tolerance)
        )

    def press(
        self,
        subject,
        joint,
        target,
        contacts: Sequence[ArmContact],
        *,
        hold_s=0.20,
        release_s=0.10,
        retract_m=0.025,
        tolerance=None,
    ) -> ActionResult:
        """Move a physical button past the requested coordinate, hold and withdraw."""
        return self._action(
            lambda rows: self._press(
                rows, subject, joint, target, contacts, hold_s, release_s, retract_m, tolerance
            )
        )

    def insert(
        self,
        arm,
        subject,
        target_pose,
        *,
        direction,
        distance_m,
        fixture=None,
        release_opening=None,
        settle_s=0.4,
    ) -> ActionResult:
        """Insert along a straight path, optionally releasing and withdrawing along the same axis."""
        axis = _direction(direction)
        if not np.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("Expected a positive insertion depth")
        if release_opening is not None and (
            not 0 < release_opening <= 1 or not np.isfinite(settle_s) or settle_s <= 0
        ):
            raise ValueError("Expected release_opening in (0, 1] and a positive settle time")

        def run(rows):
            self._require_grasp(arm, subject)
            intended = _pose(target_pose, arm)
            target = self._tool_for_object(arm, subject, intended)
            start = target.copy()
            start[:3] -= axis * distance_m
            load = _Load(arm, subject)
            self._transit(rows, arm, start, _Follow(load=load), 0.5, phase="Pre-insertion")
            target = self._tool_for_object(arm, subject, intended)
            options = _Follow(load=load, load_contacts=(fixture,) if fixture else ())
            self._follow_to(rows, (ArmContact(arm, target),), options)
            self._require_payload_pose(arm, subject, intended, phase="Insertion", tolerance_m=0.015)
            if release_opening is not None:
                self._grip(rows, arm, release_opening, settle_s)
                if self._grasped(arm, subject):
                    raise _MotionError(f"{arm} still grasps {subject} after opening to {release_opening:g}")
                retract = self.env.eef_pose(arm).copy()
                retract[:3] -= axis * distance_m
                self._follow_to(rows, (ArmContact(arm, retract),), _Follow((subject,)))
                self._wait(rows, settle_s)
                if fixture is not None and not self.env.object_contact(subject, fixture):
                    raise _MotionError(f"{subject} has no supporting contact with {fixture} after release")

        return self._action(run)

    def handover(self, donor, candidate: GraspCandidate, *, hold_s=0.35, retreat=None) -> ActionResult:
        """Transfer a held object after confirming simultaneous contacts on both grippers."""
        receiver, subject = candidate.arm, candidate.subject
        if donor == receiver:
            raise ValueError("Expected distinct donor and recipient arms")

        def run(rows):
            self._require_grasp(donor, subject)
            self._acquire(rows, candidate, hold_s, donor=donor)
            self._grip(rows, donor, 1.0, hold_s)
            self._require_grasp(receiver, subject, phase="Donor release")
            if self._grasped(donor, subject):
                raise _MotionError("Donor still holds the transferred object")
            if retreat is not None:
                target = self.env.eef_pose(donor).copy()
                target[:3] += _vector(retreat, 3)
                self._follow_to(rows, (ArmContact(donor, target),), _Follow((subject,)))
                self._require_grasp(receiver, subject, phase="Donor retreat")

        return self._action(run)

    def behavior_states(self, subject) -> tuple[DiscreteState, ...]:
        """Read the public physical transitions of a mechanism."""
        self._active()
        return self.env.behavior(subject).discrete_states(self.physics)

    def save_snapshot(self, name):
        self._active()
        result = self.api.save_snapshot(name)
        if self.hooks is not None:
            self.hooks.save(name)
        return result

    def restore_snapshot(self, name):
        self._active()
        result = self.api.restore_snapshot(name)
        if self.hooks is not None:
            self.hooks.restore(name)
        return result

    def set_behavior_state(
        self,
        subject,
        group,
        value,
        contacts: Sequence[tuple[str, Sequence[ArmContact]]],
        *,
        retract_m=0.025,
    ) -> ActionResult:
        """Execute a published behavior transition using caller-specified robot contact poses."""

        def run(rows):
            states = self.behavior_states(subject)
            state = next((item for item in states if (item.group, item.value) == (group, value)), None)
            if state is None:
                raise ValueError(f"Unknown discrete state {subject}/{group}/{value}")
            try:
                state.check(states)
            except ValueError as error:
                raise _MotionError(str(error)) from error
            for motion in state.actuations:
                arms = next((arms for joint, arms in contacts if joint == motion.joint), None)
                if arms is None:
                    raise ValueError(f"Supply tool poses for contact with {subject}/{motion.joint}")
                if motion.release_position is None:
                    self._actuate(rows, subject, motion.joint, motion.position, arms, motion.hold_s, None)
                else:
                    self._wait(rows, motion.release_s)
                    release_error = self._joint_tolerance(subject, motion.joint, None)
                    actual, _ = self.env.joint_state(subject, motion.joint)
                    if abs(actual - motion.release_position) > release_error:
                        raise _MotionError(f"{subject}/{motion.joint} is not at its released position")
                    self._press(
                        rows,
                        subject,
                        motion.joint,
                        motion.position,
                        arms,
                        motion.hold_s,
                        motion.release_s,
                        retract_m,
                        None,
                    )
                    actual, _ = self.env.joint_state(subject, motion.joint)
                    if abs(actual - motion.release_position) > release_error:
                        raise _MotionError(
                            f"{subject}/{motion.joint} did not return to its released position"
                        )
            if not any(
                item.current and (item.group, item.value) == (group, value)
                for item in self.behavior_states(subject)
            ):
                raise _MotionError(f"Mechanism did not reach {group}/{value}")

        return self._action(run)

    def search(
        self,
        snapshot,
        winner,
        candidates: Sequence,
        attempt: Callable[[object], ActionResult],
    ) -> BranchResult:
        """Try each supplied alternative from one checkpoint and retain the best live score."""
        self._active()
        if not candidates or snapshot == winner:
            raise ValueError("Supply alternatives and a separate winner snapshot name")
        trials, best = [], None
        try:
            for index, candidate in enumerate(candidates):
                self.restore_snapshot(snapshot)
                started = perf_counter()
                result = attempt(candidate)
                score = self.api.score()
                trial = Trial(
                    index,
                    candidate,
                    result.status,
                    result.rows,
                    result.detail,
                    score["score"],
                    score["success"],
                    score["failed"],
                    tuple((c["name"], c["passed"], c["credit"]) for c in score["checks"]),
                    perf_counter() - started,
                )
                trials.append(trial)
                rank = (trial.success, trial.score, not trial.failed, trial.status == "ok", -index)
                if best is None or rank > best:
                    self.save_snapshot(winner)
                    best, best_index = rank, index
            self.restore_snapshot(winner)
        except Exception:
            self.restore_snapshot(snapshot)
            raise
        return BranchResult(winner, best_index, tuple(trials))

    def _can_call_after_stop(self, name):
        return name.startswith(SOLVER_PREFIX) or name in (
            "rollback",
            "reset_episode",
            "get_score",
            "get_scene_state",
            *WORLD_QUERIES,
        )

    def _joint_goal(self, goal):
        if not isinstance(goal, dict) or set(goal) - GOAL_FIELDS - {"joint_positions"}:
            raise InvalidToolCall("unknown goal field")
        if "joint_positions" not in goal:
            return self._pose_goal(goal)
        target = goal.get("target")
        if not isinstance(target, str) or target not in self.targets:
            raise InvalidToolCall("specify one configured target and a goal field")
        if "position" in goal or "quaternion_wxyz" in goal:
            raise InvalidToolCall("specify pose or joint_positions, not both")
        if "use_torso" in goal:
            raise InvalidToolCall("use_torso does not apply with joint_positions")
        parsed = self._pose_goal(goal)
        sl = self.layout[target]
        positions = vector(goal["joint_positions"], sl.stop - sl.start)
        if np.any(positions < self.lower[sl]) or np.any(positions > self.upper[sl]):
            raise InvalidToolCall("joint_positions outside target limits")
        return replace(parsed, joint_positions=positions)

    def _world_request(self, name, arguments):
        queries = {
            "get_robot_state": self.api.robot,
            "get_contacts": self.api.contacts,
            "get_collision_meshes": self.api.collision_meshes,
            "list_checkpoints": self.api.list_snapshots,
        }
        try:
            if name == "get_collision_meshes" and not arguments.get("body_ids"):
                raise ValueError("Provide a nonempty body_ids list from the scene or robot query.")
            result = _json_value(queries[name](**arguments))
        except (ValueError, KeyError, TypeError) as error:
            raise InvalidToolCall(str(error)) from error
        self.admit(query=True)
        return dict(ok=True, result=result)

    def _solver_handler(self, name):
        if name == "move":
            return self.move_world
        if name == "search":
            return self._search_alternatives
        return getattr(self, name)

    def _solver_request(self, name, arguments):
        charged = name in SOLVER_ACTIONS or name == "search"
        if charged and (self.reason or self.inference_steps_used >= self.max_inference_steps):
            raise InvalidToolCall("episode already ended or inference budget exhausted")
        try:
            if self.warmup is not None:
                self.warmup.result()
            result = self._invoke_solver(name, arguments)
            payload = _solver_payload(result)
            if isinstance(result, (ActionResult, BranchResult)):
                payload["command_type"] = self.command.value
                self.hold = self._hold()
                self.hold[self.grip_columns] = 1 - self.hold[self.grip_columns]
                self.obs = self.env.observe(render=False)
            self.admit(charged=charged, query=not charged)
            if charged:
                self._update_stop_reason()
            if isinstance(result, ActionResult) and result.status != "ok":
                return dict(ok=False, result=payload, error=result.detail)
            return dict(ok=True, result=payload)
        except (ValueError, TypeError, KeyError, StopIteration) as error:
            raise InvalidToolCall(str(error) or type(error).__name__) from error

    def _update_stop_reason(self):
        env = self.env
        if env.term.goals_settled():
            self.reason = "success"
        elif env.term.failed:
            self.reason = "failure"
        elif 0 < env.task.max_sim_steps <= env.physics.frame:
            self.reason = "max_sim_steps"
        elif self.inference_steps_used >= self.max_inference_steps:
            self.reason = "max_inference_steps"

    def _invoke_solver(self, name, arguments):
        kwargs = dict(arguments)
        if name in ("pick", "handover"):
            kwargs["candidate"] = _with_arrays(
                GraspCandidate, kwargs["candidate"], ("pose", "approach_pose", "subject_pose", "contacts")
            )
        elif name == "place":
            kwargs["candidate"] = _with_arrays(
                PlacementCandidate, kwargs["candidate"], ("pose", "support_points")
            )
        elif name == "placement_candidates":
            kwargs["region"] = _with_arrays(PlacementRegion, kwargs["region"], ("lower", "upper"))
        if name in ("articulated_path", "open_close", "press"):
            kwargs["contacts"] = tuple(ArmContact(**contact) for contact in kwargs["contacts"])
        elif name == "set_behavior_state":
            kwargs["contacts"] = tuple(
                (joint, tuple(ArmContact(**contact) for contact in contacts))
                for joint, contacts in kwargs["contacts"]
            )
        return self._solver_handler(name)(**kwargs)

    def _search_alternatives(self, snapshot, winner, alternatives):
        """Replay supplied action sequences from a snapshot and keep the best score."""
        plans = tuple(tuple((item["name"], item["arguments"]) for item in plan) for plan in alternatives)
        if any(not plan or any(name not in SOLVER_ACTIONS for name, _ in plan) for plan in plans):
            raise ValueError("Each alternative must contain one or more solver action calls")

        def attempt(plan):
            rows = []
            for name, arguments in plan:
                result = self._invoke_solver(name, arguments)
                rows.append(result.rows)
                if result.status != "ok":
                    break
            return ActionResult(result.status, np.concatenate(rows), result.detail)

        return self.search(snapshot, winner, plans, attempt)

    def _active(self, *, require_score=True):
        if (
            self.env.privileged is not self.api
            or self.env.physics is not self.physics
            or self.env.task is not self.task
            or (require_score and self.env.term is None)
        ):
            raise RuntimeError("This toolbox belongs to a different simulator scene")

    def _action(self, perform):
        self._active()
        rows = []
        try:
            perform(rows)
        except ValueError as error:
            if not rows and not isinstance(error, _MotionError):
                raise
            return ActionResult("failed", np.asarray(rows).reshape(-1, self._row_size), str(error))
        return ActionResult("ok", np.asarray(rows).reshape(-1, self._row_size))

    def _grasp_seeds(self, arm, subject):
        return ()

    def _hold(self):
        native = self.physics.applied_qpos
        rows = []
        start = 0
        for part in self.env.task.robot.parts:
            end = start + part.action_dim
            if part.name in self.layout:
                rows.extend(np.zeros(part.action_dim) if part.kind == "base" else native[start:end])
            start = end
        if self.command.mobile:
            rows.extend(np.zeros(len(self.env.task.robot.drive_wheels)))
        return np.asarray(rows, dtype=float)

    def _execute(self, history, rows):
        for row in rows:
            limit = self.env.task.max_sim_steps
            if self.env.term.failed or 0 < limit <= self.physics.frame:
                raise _MotionError("Episode reached a terminal failure or control-frame limit")
            command = Command(self.command, row)
            self.env.advance(command)
            history.append(row.copy())
            self.env.term.update(self.env)
            if self.hooks is not None:
                self.hooks.action(command)
        if self.env.term.failed:
            raise _MotionError("A scoring norm terminated the episode")

    def _wait(self, rows, duration, row=None):
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("Expected a nonnegative hold time")
        if row is None:
            row = self._hold()
        self._execute(rows, np.repeat(row[None], ceil(duration / self.physics.control_dt), axis=0))

    def _jaw_geometry(self, arm, depths):
        key = (arm, depths)
        if key not in self._jaws:
            self._jaws[key] = self.geometry.jaws(arm, depths)
        return self._jaws[key]

    def _rigid_body(self, name):
        bodies = self.env.rigid_links(name)
        if len(bodies) != 1 or bodies[0] >= self.physics.model.body_count:
            raise ValueError(f"{name} needs to be a single dynamic rigid body")
        return bodies[0]

    def _joint_child(self, subject, joint):
        model = self.physics.model
        joints = next(joints for name, _, joints, _ in self.physics.objects if name == subject)
        return int(model.joint_child.numpy()[joint_index(model, joints, joint)])

    def _fingers(self, arm):
        return tuple(self.env.link_body(arm, finger) for finger in self.env.fingers(arm))

    def _grasped(self, arm, subject):
        forces = self.env.finger_contacts(arm, subject)
        return len(forces) >= 2 and min(forces) >= CONTACT_FORCE_N

    def _require_grasp(self, arm, subject, *, phase="Grasp check"):
        forces = self.env.finger_contacts(arm, subject)
        if len(forces) < 2 or min(forces) < CONTACT_FORCE_N:
            raise _MotionError(
                f"{phase}: {arm} has no two-finger grasp of {subject}; "
                f"finger forces {[round(force, 3) for force in forces]} N at frame {self.physics.frame}"
            )

    def _require_payload_pose(self, arm, subject, target, *, phase, tolerance_m):
        self._require_grasp(arm, subject, phase=phase)
        position, angle = _pose_error(self.env.root_pose(subject), target)
        if position > tolerance_m or angle > 0.20:
            raise _MotionError(
                f"{phase}: {subject} stopped {position:.4f} m and {angle:.3f} rad from the target"
            )

    def _tool_for_object(self, arm, subject, target):
        return _compose(target, _relative(self.env.root_pose(subject), self.env.eef_pose(arm)))

    def _pour_poses(self, tool, pivot, axis, angle, clearance):
        radius = np.linalg.norm(np.cross(tool[:3] - pivot, axis))
        translation_bound = abs(angle) * radius + 4 * clearance
        count = max(1, ceil(abs(angle) / ROTATION_STEP_RAD), ceil(translation_bound / POSITION_STEP_M))
        progress = np.linspace(0, 1, count + 1)
        rotation = Rotation.from_rotvec((angle * progress)[:, None] * axis)
        position = pivot + rotation.apply(tool[:3] - pivot)
        position[:, 2] += 4 * clearance * progress * (1 - progress)
        return np.column_stack((position, (rotation * Rotation.from_quat(tool[3:])).as_quat()))

    def _placement_reachable(self, arm, subject, support, target, offset, diagnostics):
        load = _Load(arm, subject)
        approach = target.copy()
        approach[:3] += offset
        result = self.env.ik_chain(arm).solve(approach)
        if result.reason:
            if diagnostics is not None:
                diagnostics.ik_rejected += 1
            return False
        row = self._hold()
        row[self.layout[arm]] = result.joint_positions
        try:
            self._check_rows(row[None], (arm,), _Follow(load=load))
            segment = _cartesian_segment(approach, target)
            rows = self._waypoint_rows((arm,), segment[:, None], row)
            self._check_rows(rows, (arm,), _Follow(load=load, load_contacts=(support,)))
        except _MotionError as error:
            if diagnostics is not None:
                diagnostics.path_rejected += 1
                if diagnostics.first_path_error is None:
                    diagnostics.first_path_error = str(error)
            return False
        return True

    def _contents(self, load):
        if not load.contents:
            return ()
        env = self.env
        container = env.root_pose(load.subject)
        mesh = self.geometry.mesh(env.rigid_links(load.subject))
        points = inverse_transform_points(container, mesh.vertices)
        lower, upper = points.min(axis=0), points.max(axis=0)
        selected = []
        for name, body in self._content_bodies(load):
            center = inverse_transform_points(container, env.body_center_of_mass(body))
            if np.all(lower <= center) and np.all(center <= upper):
                selected.append((name, body))
        return tuple(selected)

    def _content_bodies(self, load):
        groups = dict(self.env.task.rigid_groups)
        names = dict.fromkeys(name for key in load.contents for name in groups.get(key, (key,)))
        if load.subject in names:
            raise ValueError("A container cannot be its own contents")
        return tuple((name, self._rigid_body(name)) for name in names)

    def _transit(self, history, arm, target, follow, speed, *, phase="Contact approach"):
        chain = self.env.ik_chain(arm)
        exclusions = (*follow.contacts, *follow.scene_exclusions)
        if follow.load is not None:
            self._require_grasp(arm, follow.load.subject, phase=phase)
            exclusions = (*exclusions, *(name for name, _ in self._contents(follow.load)))
        result = chain.plan(
            target,
            speed_scale=speed,
            privileged_scene=SceneCollisionOptions(exclusions, follow.load.subject if follow.load else None),
        )
        if result.reason:
            if result.reason.kind != "plan_failed":
                raise _MotionError(f"{phase}, {arm}: {_failure_detail(result.reason)}")
            target_ik = chain.solve(target)
            if target_ik.reason:
                raise _MotionError(f"{phase}, {arm}, goal IK: {_failure_detail(target_ik.reason)}")
            row = self._hold()
            row[self.layout[arm]] = target_ik.joint_positions
            try:
                self._check_rows(row[None], (arm,), follow)
            except _MotionError as error:
                raise _MotionError(f"{phase}, {arm}, goal geometry: {error}") from error
            point = ", ".join(f"{value:.3f}" for value in target[:3])
            raise _MotionError(f"{phase}, {arm}, goal at ({point}) m: {result.reason.message}")
        rows = np.tile(self._hold(), (len(result.joint_positions), 1))
        rows[:, self.layout[arm]] = result.joint_positions
        self._check_rows(rows, (arm,), follow)
        self._execute(history, rows)
        self._wait(history, 0.10)
        if follow.load is not None:
            self._require_grasp(arm, follow.load.subject, phase=phase)

    def _grip(self, history, arm, opening, hold):
        if not 0 <= opening <= 1:
            raise ValueError("Expected an opening in [0, 1]")
        grip = self.env.gripper(arm)
        chain = self.env.ik_chain(arm)
        row = self._hold()
        reason = chain.gripper_failures(grip, 1 - opening, (row[self.layout[arm]],))[0]
        if reason:
            raise _MotionError(reason.message)
        row[self.layout[grip.name]] = opening
        self._execute(history, (row,))
        self._wait(history, hold, row)

    def _acquire(self, rows, candidate, hold, *, donor=None):
        arm, subject = candidate.arm, candidate.subject
        self._grip(rows, arm, candidate.opening, 0.10)
        approach = _relative(candidate.subject_pose, candidate.approach_pose)
        target = _relative(candidate.subject_pose, candidate.pose)
        # During transfer the held target and the donor fingers already touch.
        # Keep the donor in the world and verify the receiving arm against the
        # held target with exact collision rows after broad-phase planning.
        transit = _Follow(scene_exclusions=(subject,) if donor is not None else ())
        phase = "Handover receiver approach" if donor is not None else "Grasp approach"
        self._transit(rows, arm, _compose(self.env.root_pose(subject), approach), transit, 0.5, phase=phase)
        if donor is not None:
            self._require_grasp(donor, subject, phase=phase)
        self._follow_to(
            rows, (ArmContact(arm, _compose(self.env.root_pose(subject), target)),), _Follow((subject,))
        )
        self._grip(rows, arm, 0.0, hold)
        self._require_grasp(
            arm, subject, phase="Receiver closure" if donor is not None else "Gripper closure"
        )
        if donor is not None:
            self._require_grasp(donor, subject, phase="Receiver closure")

    def _waypoint_rows(self, arms, poses, initial, *, offsets=None):
        row = initial.copy()
        chains = tuple(self.env.ik_chain(arm) for arm in arms)
        paths = []
        for segment, waypoints in enumerate(poses):
            if segment == 0:
                continue
            target = row.copy()
            count = 1
            for chain, pose in zip(chains, waypoints, strict=True):
                arm_slice = self.layout[chain.part.name]
                result = chain.solve(pose, seed=row[arm_slice])
                if result.reason:
                    raise _MotionError(
                        f"{chain.part.name}, waypoint {segment}/{len(poses) - 1}: "
                        f"{_failure_detail(result.reason)}"
                    )
                q = result.joint_positions
                delta = np.abs(q - row[arm_slice])
                if (jump := np.max(delta)) > 0.35:
                    raise _MotionError(
                        f"{chain.part.name}, waypoint {segment}/{len(poses) - 1}: "
                        f"IK changes {chain.names[delta.argmax()]} by {jump:.3f} rad"
                    )
                dofs = [dof for part in chain.parts for dof in self.env.binding(part).dofs]
                stride = self.physics.model.joint_velocity_limit.numpy()[dofs] * self.physics.control_dt
                if np.any(stride <= 0):
                    raise _MotionError(f"{chain.part.name} has a nonpositive joint velocity limit")
                count = max(count, ceil(np.max(delta / (chain.part.contact_speed_fraction * stride))))
                target[arm_slice] = q
            paths.extend(np.linspace(row, target, count + 1)[1:])
            if offsets is not None:
                offsets.append(count)
            row = target
        return np.asarray(paths)

    def _follow_to(self, history, contacts, follow):
        segments = tuple(
            _cartesian_segment(self.env.eef_pose(contact.arm), _pose(contact.pose, contact.arm))
            for contact in contacts
        )
        count = max(map(len, segments))
        waypoints = np.stack([_resample(segment, count) for segment in segments], axis=1)
        self._follow(history, tuple(contact.arm for contact in contacts), waypoints, follow)

    def _follow(self, history, arms, poses, follow):
        initial = self._hold()
        for arm in arms:
            initial[self.layout[arm]] = self.env.joint_q[self.env.ik_chain(arm).coordinates]
        offsets = []
        rows = self._waypoint_rows(arms, poses, initial, offsets=offsets)
        predicted = ()
        if follow.joint is not None:
            path = follow.joint
            q = next(q for name, q, *_ in self.physics.object_joints(path.subject) if name == path.joint)
            predicted = tuple(
                (((q,), p),)
                for a, b, n in zip(path.positions[:-1], path.positions[1:], offsets, strict=True)
                for p in np.linspace(a, b, n + 1)[1:]
            )
        self._check_rows(rows, arms, follow, predicted)
        self._execute(history, rows)
        self._wait(history, 0.10)
        for arm, target in zip(arms, poses[-1], strict=True):
            position, angle = _pose_error(self.env.eef_pose(arm), target)
            if position > 0.018 or angle > 0.20:
                raise _MotionError(f"{arm} missed the final waypoint by {position:.4f} m and {angle:.3f} rad")

    def _check_rows(self, rows, arms, follow, predicted=(), *, sample_openings=False):
        env = self.env
        chains = tuple(env.ik_chain(arm) for arm in arms)
        parts = tuple(env.gripper(arm) for arm in arms) if sample_openings else ()
        fingers = {arm: self._fingers(arm) for arm in arms}
        moving = {i for chain in chains for i, offset in enumerate(chain.link_offsets) if offset is not None}
        controlled = {arm: set(fingers[arm]) | {env.link_body(arm, env.part(arm).eef)} for arm in arms}
        contact_bodies = (
            self._joint_descendants(follow.joint.subject, follow.joint.joint)
            if follow.joint is not None
            else tuple(body for name in follow.contacts for body in env.rigid_links(name))
        )
        allowed = {
            frozenset((a, b)): CONTACT_TOLERANCE_M
            for arm in arms
            for a in controlled[arm]
            for b in contact_bodies
        }
        # The rigid geometry can be disabled for robot self collision in simulation.
        # CuRobo still checks self collision for single trajectories and combined arm rows.
        if len(arms) > 1 and simultaneous_collisions(
            env,
            [(chain, rows[:, self.layout[arm]]) for chain, arm in zip(chains, arms, strict=True)],
            (),
        ):
            raise _MotionError("The simultaneous robot trajectory self-collides")
        if follow.joint is not None:
            mechanism = set(env.rigid_links(follow.joint.subject))
            initial = self.geometry.contacts(env.body_q)
            for pair, gap in zip(initial.bodies, initial.gap_m, strict=True):
                key = frozenset(pair)
                if key <= mechanism:
                    allowed[key] = max(allowed.get(key, CONTACT_TOLERANCE_M), -gap + GEOMETRY_TOLERANCE_M)
                elif key in allowed and env.contact_force((int(pair[0]),), (int(pair[1]),)) > CONTACT_FORCE_N:
                    allowed[key] = max(allowed[key], -gap + GEOMETRY_TOLERANCE_M)
            moving.update(contact_bodies)
        payload = None
        contents = ()
        if follow.load is not None:
            load = follow.load
            payload = self._rigid_body(load.subject)
            tool = env.link_body(load.arm, env.part(load.arm).eef)
            relative = _relative(env.rigid_pose(tool), env.rigid_pose(payload))
            moving.add(payload)
            if follow.release_contents:
                # Loose bodies move during the tilt, including material that already left the container.
                allowed.update(
                    {
                        frozenset((body, part)): None
                        for _, body in self._content_bodies(load)
                        for part in moving
                    }
                )
            else:
                contents = tuple(
                    (body, _relative(env.rigid_pose(tool), env.rigid_pose(body)))
                    for _, body in self._contents(load)
                )
            moving.update(body for body, _ in contents)
            inside = {payload, *(body for body, _ in contents)}
            if contents:
                initial = self.geometry.contacts(env.body_q)
                for pair, gap in zip(initial.bodies, initial.gap_m, strict=True):
                    if set(pair) <= inside:
                        key = frozenset(pair)
                        allowed[key] = max(allowed.get(key, CONTACT_TOLERANCE_M), -gap + GEOMETRY_TOLERANCE_M)
            allowed.update({frozenset((i, payload)): CONTACT_TOLERANCE_M for i in fingers[load.arm]})
            for surface in follow.load_contacts:
                allowed.update(
                    {frozenset((i, payload)): CONTACT_TOLERANCE_M for i in env.rigid_links(surface)}
                )
            if follow.departing:
                surfaces = {
                    body
                    for name in follow.load_contacts
                    for body in env.rigid_links(name)
                    if env.normal_contact_pairs((payload,), (body,))[0, 0, 2] > CONTACT_FORCE_N
                }
                initial = self.geometry.contacts(env.body_q)
                for pair, gap in zip(initial.bodies, initial.gap_m, strict=True):
                    key = frozenset(pair)
                    if payload in key and key & surfaces:
                        allowed[key] = max(allowed[key], -gap + GEOMETRY_TOLERANCE_M)
        push_body = None
        if follow.push is not None:
            push = follow.push
            push_body = self._rigid_body(push.subject)
            push_tool = env.link_body(push.arm, env.part(push.arm).eef)
            push_pose, push_origin = env.rigid_pose(push_body), env.rigid_pose(push_tool)[:3]
            moving.add(push_body)
        for index, row in enumerate(rows):
            changes = [
                (chain.coordinates, row[self.layout[arm]]) for arm, chain in zip(arms, chains, strict=True)
            ]
            changes.extend(
                (list(env.binding(part.name).coordinates), part.target(row[self.layout[part.name]][0]))
                for part in parts
            )
            if predicted:
                changes.extend(predicted[index])
            poses = self.geometry.poses(changes)
            if payload is not None:
                poses[payload] = _compose(poses[tool], relative)
                for body, offset in contents:
                    poses[body] = _compose(poses[tool], offset)
                if (
                    follow.departing
                    and surfaces
                    and poses[payload, 2] < env.body_q[payload, 2] - GEOMETRY_TOLERANCE_M
                ):
                    raise _MotionError("The lift would move the payload farther into its support")
            if push_body is not None:
                distance = (poses[push_tool, :3] - push_origin) @ push.direction
                poses[push_body] = push_pose
                poses[push_body, :3] += distance * push.direction
            blocked = self.geometry.contacts(poses).blocked(moving, allowed, GEOMETRY_TOLERANCE_M)
            if blocked is not None:
                pair, depth = blocked
                names = [self.physics.model.shape_label[shape] for shape in pair]
                raise _MotionError(f"Collision in row {index} ({depth:.4f} m): {' / '.join(names)}")

    def _actuate(self, rows, subject, joint, target, contacts, hold, tolerance, *, momentary=False):
        approach_path = self.articulated_path(subject, joint, target, contacts)
        child = self._joint_child(subject, joint)
        before = self.env.rigid_pose(child).copy()
        tolerance = self._joint_tolerance(subject, joint, tolerance)
        self._reach_contacts(rows, subject, contacts)
        current = self.env.rigid_pose(child)
        contact_poses = tuple(
            ArmContact(
                contact.arm,
                _carry_contact(before, current, pose, contact.tool_point, contact.follow_orientation),
                tool_point=contact.tool_point,
                follow_orientation=contact.follow_orientation,
            )
            for contact, pose in zip(contacts, approach_path.tool_poses[0], strict=True)
        )
        path = self.articulated_path(subject, joint, target, contact_poses)
        if momentary:
            self._press_stroke(rows, path, tolerance)
        else:
            self._follow(rows, path.arms, path.tool_poses, _Follow(joint=path))
        self._wait(rows, hold)
        for contact in contacts:
            if contact.opening is not None:
                self._require_grasp(contact.arm, subject)
        actual, _ = self.env.joint_state(subject, joint)
        if abs(actual - target) > tolerance:
            raise _MotionError(
                f"{subject}/{joint} reached {actual:.5g}; requested {target:.5g} ± {tolerance:.5g}"
            )
        return path

    def _press_stroke(self, rows, path, tolerance):
        subject, joint = path.subject, path.joint
        target = path.positions[-1]
        direction = np.sign(target - path.positions[0])
        for position, poses in zip(path.positions[1:], path.tool_poses[1:], strict=True):
            measured, _ = self.env.joint_state(subject, joint)
            if abs(measured - target) <= tolerance:
                break
            if direction * (position - measured) <= 0:
                continue
            start = tuple(self.env.eef_pose(arm) for arm in path.arms)
            section = ArticulatedPath(
                subject, joint, np.array((measured, position)), path.arms, np.stack((start, poses))
            )
            try:
                self._follow(rows, path.arms, section.tool_poses, _Follow(joint=section))
            except _MotionError as error:
                raise _MotionError(
                    f"{subject}/{joint} at {measured:.5g}, next {position:.5g}, target {target:.5g}: {error}"
                ) from error

    def _joint_descendants(self, subject, joint):
        model = self.physics.model
        descendants = {self._joint_child(subject, joint)}
        for parent, child in zip(model.joint_parent.numpy(), model.joint_child.numpy(), strict=True):
            if parent in descendants:
                descendants.add(int(child))
        return descendants

    def _reach_contacts(self, rows, subject, contacts):
        for contact in contacts:
            current, target = self.env.eef_pose(contact.arm), _pose(contact.pose, contact.arm)
            position, angle = _pose_error(current, target)
            if position > 0.003 or angle > 0.03:
                if contact.approach_pose is None:
                    self._transit(rows, contact.arm, target, _Follow((subject,)), 0.5)
                else:
                    self._transit(rows, contact.arm, contact.approach_pose, _Follow(), 0.5)
                    self._follow_to(rows, (contact,), _Follow((subject,)))
            if contact.opening is not None:
                self._grip(rows, contact.arm, contact.opening, 0.2)
                self._require_grasp(contact.arm, subject)

    def _press(self, rows, subject, joint, target, contacts, hold, release, retreat, tolerance):
        if not np.isfinite(retreat) or retreat <= 0:
            raise ValueError("Expected a positive retraction distance")
        if abs(self.env.joint_state(subject, joint)[0] - target) < 1e-6:
            raise _MotionError(f"{subject}/{joint} is already at the pressed coordinate")
        path = self._actuate(rows, subject, joint, target, contacts, hold, tolerance, momentary=True)
        arms = []
        for index, contact in enumerate(contacts):
            if contact.approach_pose is not None:
                delta = _pose(contact.approach_pose, contact.arm)[:3] - _pose(contact.pose, contact.arm)[:3]
            else:
                delta = path.tool_poses[0, index, :3] - path.tool_poses[-1, index, :3]
            away = self.env.eef_pose(contact.arm).copy()
            away[:3] += retreat * _direction(delta)
            arms.append(ArmContact(contact.arm, away))
        self._follow_to(rows, arms, _Follow((subject,)))
        self._wait(rows, release)

    def _joint_tolerance(self, subject, joint, tolerance):
        _, _, kind, lo, hi = next(row for row in self.physics.object_joints(subject) if row[0] == joint)
        if tolerance is None:
            return min((hi - lo) * 0.10, 0.005 if kind == newton.JointType.PRISMATIC else 0.04)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Expected a positive joint tolerance")
        return tolerance


def numbers(value):
    try:
        array = np.asarray(value)
        has_bool = isinstance(value, list) and any(
            type(x) is bool for x in np.asarray(value, dtype=object).flat
        )
    except (ValueError, TypeError, OverflowError) as error:
        raise InvalidToolCall("expected a rectangular numeric array") from error
    if has_bool:
        raise InvalidToolCall("expected numbers, not booleans")
    return array


def pose(matrix):
    return dict(
        position=matrix[:3, 3].tolist(),
        quaternion_wxyz=Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True).tolist(),
    )


def model_source(path):
    if path is None:
        return None
    suffix = path.suffix.lower()
    return dict(
        format="mjcf" if suffix == ".xml" else suffix.lstrip("."),
        path=str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name,
    )


def arm_urdf(env, part, world_to_base):
    robot = env.task.robot
    chain = env.ik_chain(part.name)
    root = chain.root_pose()
    return dict(
        source=model_source(part.source or robot.assembly_usd or robot.source),
        urdf=chain.urdf.read_text(),
        base_link="root",
        tool_link="tool",
        root_pose=pose(world_to_base @ column_matrices([[*root.p, *root.q]])[0]),
        eef_link=part.eef,
        joint_names=part.joints,
        urdf_joint_names=chain.names,
        urdf_link_names=dict(chain.link_names),
    )


def robot_info(env):
    """Serialize the robot model and optical calibration at the current control frame."""
    robot = env.task.robot
    source = robot.assembly_usd or robot.source
    world_to_base = np.linalg.inv(column_matrices([env.physics.base_pose()])[0])
    cameras = {}
    for cam in robot.cameras:
        camera_to_world = env.camera_extrinsics(cam)
        cameras[cam.name] = dict(
            resolution=list(cam.resolution),
            intrinsics=cam.intrinsics().tolist(),
            camera_to_robot_base=(world_to_base @ camera_to_world).tolist(),
        )
    return dict(
        robot=robot.id,
        source=model_source(source),
        urdf=source.read_text(encoding="utf-8")
        if source is not None and source.suffix.lower() == ".urdf"
        else None,
        reference_frame="robot_base",
        arms={part.name: arm_urdf(env, part, world_to_base) for part in robot.arms},
        cameras=cameras,
    )


def vector(value, size):
    a = numbers(value)
    if a.shape != (size,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise InvalidToolCall(f"expected {size} finite numbers")
    return a.astype(float)


def array(items, low, high=None):
    return dict(type="array", items=items, minItems=low, **({"maxItems": high} if high is not None else {}))


def obj(properties, required=()):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def obstacle_schema(description):
    num = {"type": "number"}
    obstacle = obj(
        {
            "name": dict(type="string", minLength=1, description="Unique box obstacle name."),
            "dims": dict(array(num, 3, 3), description="Box side lengths [dx, dy, dz] in meters."),
            "pose": dict(
                array(num, 7, 7),
                description="Box center and orientation [x, y, z, qw, qx, qy, qz] in robot_base.",
            ),
        },
        ("name", "dims", "pose"),
    )
    return dict(array(obstacle, 0, MAX_OBSTACLES), description=description)


def failure_schema():
    number = dict(type="number", minimum=0)
    collision = obj(
        dict(links=array(dict(type="string"), 2, 2), penetration_m=number),
        ("links", "penetration_m"),
    )
    return obj(
        dict(
            kind=dict(type="string", enum=list(get_args(FailureKind))),
            arm=dict(type=["string", "null"]),
            message=dict(type="string"),
            position_error_m=number,
            orientation_error_rad=dict(number, maximum=np.pi),
            collisions=array(collision, 1),
            reached_pose=obj(
                dict(
                    position=array(dict(type="number"), 3, 3),
                    quaternion_wxyz=array(dict(type="number"), 4, 4),
                ),
                ("position", "quaternion_wxyz"),
            ),
        ),
        ("kind", "arm", "message"),
    )


def failure_details(reason, to_base):
    """A failure as JSON, with the closest reached tool pose in robot_base."""
    details = asdict(reason)
    if reason.reached_pose is not None:
        details["reached_pose"] = pose(to_base @ column_matrices([reason.reached_pose])[0])
    return {key: value for key, value in details.items() if key == "arm" or value not in (None, ())}


def json_binary(value):
    if isinstance(value, bytes):
        return {"encoding": "base64", "data": base64.b64encode(value).decode("ascii")}
    raise TypeError(type(value).__name__)


def camera_jpeg(name, rgb):
    """One camera's frame as a native-resolution JPEG."""
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
    return dict(camera=name, resolution=[rgb.shape[1], rgb.shape[0]], jpeg=buffer.getvalue())


def behavior_state(behavior):
    """Read a behavior's declared recording_fields as plain JSON-serializable values."""
    state = {}
    for name in getattr(behavior, "recording_fields", ()):
        value = behavior
        for part in name.split("."):
            value = getattr(value, part)
        if hasattr(value, "numpy"):
            value = value.numpy()
        if isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, np.generic):
            value = value.item()
        elif hasattr(value, "name") and not isinstance(value, (str, bytes)):
            value = value.name
        state[name] = plain(value) if isinstance(value, tuple) else value
    return state


def warm_chains(chains):
    """Build each chain's planner, then solve IK and plan once near its current tool pose."""
    for chain in chains:
        pose = np.array(chain.pose(), dtype=float)
        chain.solve_many((pose,))
        pose[2] += WARMUP_LIFT_M
        chain.plan(pose)


def fingertip_openings(env):
    """Measure full-open clearance at the most distal grasp section of each parallel gripper."""
    geometry = _Geometry(env)
    return tuple(
        (part.name, geometry.jaws(part.parent, GRASP_PAD_DEPTHS[-1:])[0].maximum_m)
        for part in env.task.robot.parts
        if part.kind == "gripper" and len(env.binding(part.name).fingers) == 2
    )


def grasp_openings(env, gripper, resolution_m):
    """Sample nonzero jaw openings at the measured clearance resolution."""
    width = dict(fingertip_openings(env))[gripper]
    intervals = max(1, ceil(width / resolution_m))
    return (step / intervals for step in range(intervals, 0, -1))


def grasp_pad_basis(env, arm):
    """Measure a distal opposed finger section in the tool frame for a pinch goal."""
    (jaw,) = _Geometry(env).jaws(arm, GRASP_PAD_DEPTHS[-1:])
    axes = np.column_stack((jaw.approach, jaw.closing, np.cross(jaw.approach, jaw.closing)))
    return jaw.pad, axes


def tool_frame(env, arm, gripper):
    """Finger direction, closing axis and fingertip reach in the tool frame, from the finger geometry."""
    to_tool = np.linalg.inv(column_matrices([env.eef_pose(arm.name)])[0])
    fingers = [env.link_body(arm.name, link) for link in env.binding(gripper.name).fingers]
    points = []
    for body, vertices, _ in body_meshes(env, include_bodies=fingers):
        frame = to_tool @ column_matrices([env.body_q[body]])[0]
        points.append(vertices @ frame[:3, :3].T + frame[:3, 3])
    points = np.vstack(points)
    row, axis = np.unravel_index(np.abs(points).argmax(), points.shape)
    origins = (to_tool @ column_matrices([env.body_q[finger] for finger in fingers]))[:, :3, 3]
    closing = int(np.abs(origins[0] - origins[-1]).argmax())
    return dict(
        approach_axis=("+" if points[row, axis] > 0 else "-") + "xyz"[axis],
        closing_axis="xyz"[closing],
        fingertip_m=round(float(abs(points[row, axis])), 3),
        fingers_down_wxyz=list(arm.fingers_down) or None,
    )


def _vector(value, length):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {length} finite coordinates")
    return result


def _release_clearance(value):
    if not np.isfinite(value) or value < 0:
        raise ValueError("Expected a nonnegative release clearance")
    return np.array((0, 0, value, 0, 0, 0, 0))


def _failure_detail(reason):
    parts = [reason.message]
    if reason.position_error_m is not None:
        parts.append(f"nearest position error {reason.position_error_m:.4f} m")
    if reason.orientation_error_rad is not None:
        parts.append(f"nearest orientation error {reason.orientation_error_rad:.3f} rad")
    parts.extend(f"{' / '.join(c.links)} ({c.penetration_m:.4f} m)" for c in reason.collisions)
    return "; ".join(parts)


def _carry_contact(before, after, pose, point, follow_orientation):
    if follow_orientation:
        return _compose(after, _relative(before, pose))
    offset = Rotation.from_quat(pose[3:]).apply(point)
    anchor = inverse_transform_points(before, pose[:3] + offset)
    return np.r_[transform_points(after, anchor) - offset, pose[3:]]


def _direction(value):
    vector = _vector(value, 3)
    if np.linalg.norm(vector) < 1e-8:
        raise ValueError("Expected a nonzero direction")
    return unit(vector)


def _pose(value, arm):
    pose = _vector(value, 7)
    if not isinstance(world_goal(pose, arm), np.ndarray):
        raise ValueError("Expected XYZ and a unit XYZW quaternion")
    return pose


def _near_grasp(a, b):
    return np.linalg.norm(a.pose[:3] - b.pose[:3]) < 0.015 and abs(a.pose[3:] @ b.pose[3:]) > 0.98


def _cartesian_segment(start, end):
    angle = (Rotation.from_quat(start[3:]).inv() * Rotation.from_quat(end[3:])).magnitude()
    steps = max(
        1, ceil(np.linalg.norm(end[:3] - start[:3]) / POSITION_STEP_M), ceil(angle / ROTATION_STEP_RAD)
    )
    return _resample(np.stack((start, end)), steps + 1)


def _resample(path, count):
    old = np.linspace(0, 1, len(path))
    new = np.linspace(0, 1, count)
    xyz = np.column_stack([np.interp(new, old, col) for col in path[:, :3].T])
    rotation = Slerp(old, Rotation.from_quat(path[:, 3:]))(new)
    return np.column_stack((xyz, rotation.as_quat()))


def _support_height(mesh, xy, lo, hi, tolerance):
    origins = np.column_stack((xy, np.full(len(xy), hi[2] + tolerance)))
    down = np.tile((0, 0, -1), (len(xy), 1))
    points, rays, faces = mesh.ray.intersects_location(origins, down, multiple_hits=True)
    support = np.full(len(xy), -np.inf)
    valid = (points[:, 2] >= lo[2]) & (mesh.face_normals[faces, 2] > 0.95)
    np.maximum.at(support, rays[valid], points[valid, 2])
    if not np.isfinite(support).any():
        return None
    height = float(support.max())
    contact = support >= height - tolerance
    return height, np.column_stack((xy[contact], support[contact]))


def _support_margin(points, center):
    relative = points - center
    # Use the precision of the original world coordinates to classify flat contact patches.
    precision = len(points) * np.spacing(np.abs(points).max(initial=0.0))
    if len(points) < 3 or np.linalg.matrix_rank(relative - relative[0], tol=precision) < 2:
        return 0.0
    return float(-ConvexHull(relative).equations[:, 2].max())


def _jaw_section(shapes, depth, approach, transverse, closing, stroke):
    slices = [trimesh.intersections.mesh_plane(shape, approach, depth * approach) for shape in shapes]
    if not all(len(section) for section in slices):
        return None
    sections = [section.reshape(-1, 3) @ transverse for section in slices]
    lo, hi = max(section.min() for section in sections), min(section.max() for section in sections)
    if lo >= hi:
        return None
    samples = sorted(np.linspace(lo, hi, 17)[1:-1], key=lambda x: abs(x - (lo + hi) / 2))
    for position in samples:
        first, second = (_section_hits(section, transverse, position, closing) for section in slices)
        if len(first) and len(second):
            inner = (first.max(), second.min())
            opened = inner[1] - inner[0]
            if opened > 0 and stroke > 0:
                pad = depth * approach + position * transverse + closing * np.mean(inner)
                return _Jaws(approach, closing, pad, float(opened - stroke), float(opened))
    return None


def _section_hits(segments, transverse, position, closing):
    a, b = (segments @ transverse).T
    selected = ((a <= position) & (b > position)) | ((b <= position) & (a > position))
    fraction = (position - a[selected]) / (b[selected] - a[selected])
    ends = segments[selected] @ closing
    return ends[:, 0] + fraction * (ends[:, 1] - ends[:, 0])


def _opposing_pairs(mesh, samples, rng, cone_cosine):
    points, face = trimesh.sample.sample_surface(mesh, samples, seed=rng)
    normals = mesh.face_normals[face]
    # A ray may cross both walls of a hollow body. Sample aligned exit faces along the entire ray.
    origins = points + 1e-6 * normals
    locations, rays, triangles = mesh.ray.intersects_location(origins, -normals, multiple_hits=True)
    depths = np.einsum("ij,ij->i", origins[rays] - locations, normals[rays])
    order = np.lexsort((depths, rays))
    for i in order:
        ray = rays[i]
        if depths[i] <= 1e-5:
            continue
        alignment = float(-normals[ray] @ mesh.face_normals[triangles[i]])
        if alignment >= cone_cosine:
            yield points[ray], locations[i], alignment


def _approach_axes(preferred, jaw):
    axes = [preferred, *np.eye(3), *-np.eye(3)]
    seen = []
    for axis in axes:
        orthogonal = axis - (axis @ jaw) * jaw
        if np.linalg.norm(orthogonal) < 1e-6:
            continue
        direction = unit(orthogonal)
        if all(direction @ previous < 0.99 for previous in seen):
            seen.append(direction)
            yield direction


def _stable_orientations(vertices, faces, com, current, yaws, contact_tolerance):
    hull = ConvexHull(vertices)
    mesh = trimesh.Trimesh(vertices, faces)
    normals = [current.inv().apply((0, 0, -1))]
    for normal in hull.equations[:, :3]:
        if all(normal @ other < 1 - 1e-6 for other in normals):
            normals.append(normal)
    for normal in normals:
        align, _ = Rotation.align_vectors(((0, 0, -1),), (current.apply(normal),))
        aligned = align * current
        aligned_vertices = aligned.apply(mesh.vertices)
        bottom = aligned_vertices[:, 2].min()
        patch = np.unique(aligned_vertices[aligned_vertices[:, 2] <= bottom + contact_tolerance, :2], axis=0)
        if len(patch) < 3 or np.linalg.matrix_rank(patch - patch[0]) != 2:
            continue
        footprint = ConvexHull(patch)
        center = aligned.apply(com)[:2]
        margin = -np.max(footprint.equations[:, :2] @ center + footprint.equations[:, 2])
        if margin <= 0:
            continue
        for yaw in yaws:
            yield Rotation.from_rotvec((0, 0, yaw)) * aligned, float(margin)


def _search_xy(bounds, count):
    lower, upper = bounds
    offsets = np.linspace(-0.5, 0.5, count + 2)[1:-1]
    offsets = sorted(product(offsets, repeat=2), key=np.linalg.norm)
    return (lower[:2] + upper[:2]) / 2 + np.asarray(offsets) * (upper[:2] - lower[:2])


def _compose(first, second):
    rotation = Rotation.from_quat(first[3:])
    return np.r_[
        rotation.apply(second[:3]) + first[:3], (rotation * Rotation.from_quat(second[3:])).as_quat()
    ]


def _relative(first, second):
    rotation = Rotation.from_quat(first[3:]).inv()
    return np.r_[
        rotation.apply(second[:3] - first[:3]), (rotation * Rotation.from_quat(second[3:])).as_quat()
    ]


def _pose_error(actual, target):
    """Return world position and orientation errors in metres and radians."""
    position = np.linalg.norm(actual[:3] - target[:3])
    angle = (Rotation.from_quat(actual[3:]).inv() * Rotation.from_quat(target[3:])).magnitude()
    return position, angle


def _with_arrays(cls, record, fields):
    return cls(**(dict(record) | {field: np.asarray(record[field], dtype=float) for field in fields}))


def _solver_payload(value):
    if is_dataclass(value):
        return _solver_payload(asdict(value))
    if isinstance(value, dict):
        return {key: _solver_payload(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_solver_payload(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _describe_solver_arguments(tool):
    """Supply the element schemas the MCP model needs to encode structured solver arguments."""
    properties = tool.inputSchema["properties"]
    for name, spec in properties.items():
        if spec["type"] in ("array", ["array", "null"]):
            spec["items"] = STRING if name in ("contents", "supports") else NUMBER
    if tool.name == "solver_grasp_candidates":
        properties["payload_poses"] = {"type": "array", "items": VECTOR}
    if "region" in properties:
        fields = {"support": STRING, "lower": VECTOR, "upper": VECTOR}
        properties["region"] = obj(fields, fields)
    if "candidate" in properties:
        if tool.name == "solver_place":
            fields = {
                "subject": STRING,
                "support": STRING,
                "pose": VECTOR,
                "stability_margin_m": NUMBER,
                "support_points": {"type": "array", "items": VECTOR},
            }
        else:
            fields = {
                "arm": STRING,
                "subject": STRING,
                "pose": VECTOR,
                "approach_pose": VECTOR,
                "subject_pose": VECTOR,
                "contacts": {"type": "array", "items": VECTOR},
                "jaw_width_m": NUMBER,
                "opening": NUMBER,
                "rank": NUMBER,
            }
        properties["candidate"] = obj(fields, fields)
    if "contacts" in properties:
        contact = obj(
            {
                "arm": STRING,
                "pose": VECTOR,
                "opening": {"type": ["number", "null"]},
                "approach_pose": {"type": ["array", "null"], "items": NUMBER},
                "tool_point": VECTOR,
                "follow_orientation": BOOL,
            },
            required=("arm", "pose"),
        )
        if tool.name == "solver_set_behavior_state":
            contact = {"type": "array", "items": {"anyOf": [STRING, {"type": "array", "items": contact}]}}
        properties["contacts"]["items"] = contact
    if "alternatives" in properties:
        fields = {"name": STRING | {"enum": sorted(SOLVER_ACTIONS)}, "arguments": {"type": "object"}}
        action = obj(fields, fields)
        properties["alternatives"]["items"] = {"type": "array", "items": action}


def _part_tip_body(env, part_name):
    """Return the Newton rigid body whose pose a part's IK chain controls, without building cuRobo."""
    part = env.part(part_name)
    if part.eef:
        return env.link_body(part_name, part.eef)
    model = env.physics.model
    coords = env.binding(part_name).coordinates
    q_start = model.joint_q_start.numpy()
    kinds = model.joint_type.numpy()
    movable = np.flatnonzero(np.isin(kinds, (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)))
    joint = movable[np.searchsorted(q_start[movable], coords[-1])]
    return int(model.joint_child.numpy()[joint])


def _json_value(value):
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
