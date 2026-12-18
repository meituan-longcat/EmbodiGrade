"""One world for any Task: simulation lifecycle, observations and shared scene state.

Used by every client (Gymnasium, policy server, tools, EnvPool). Owns one Physics, an optional renderer,
IK solvers and the scoring callback supplied by the client.
"""

import gc
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, Self

import gymnasium as gym
import numpy as np
import warp as wp
from gymnasium import spaces
from pxr import Gf, Usd, UsdGeom

from sim.physics.simulation import Physics
from sim.physics.snapshot import PhysicsSnapshot, decode_checkpoint_value, encode_checkpoint_value
from sim.physics.usd import compose_room, reference_stage
from sim.render import draw_cue, make_renderer
from sim.robots.command import Command, CommandType
from sim.robots.kinematics import Kinematics, MotionFailure, MotionResult
from sim.utils import get, plain
from sim.utils.geometry import IDENTITY, transform, transform_points


class Scoring(Protocol):
    """Drive an episode and preserve its state across privileged snapshots."""

    reward: float
    success: bool
    failed: bool
    first_success_step: int | None

    @property
    def physics_substep(self) -> Callable[["Env", int], None] | None: ...
    def reset(self, env: "Env") -> None: ...
    def update(self, env: "Env") -> None: ...
    def result(self) -> dict: ...
    def inspect(self) -> dict: ...
    def descriptions(self) -> dict[str, str]: ...
    def goals_settled(self) -> bool: ...
    def cue_target(self) -> str | None: ...
    def clone(self) -> Self: ...


@dataclass
class Observation:
    """Named sections. Extrinsics map optical sensor coordinates into the world."""

    images: tuple[tuple[str, np.ndarray], ...] | None
    cameras: tuple | None
    robot: tuple | None
    task: tuple | None

    @property
    def base_pose(self) -> np.ndarray:
        """World XYZ + XYZW of the robot rig."""
        return np.asarray(get(self.robot, "base_pose"), np.float32)

    @property
    def base_velocity(self) -> np.ndarray:
        """Measured body-frame planar vx, vy and yaw rate."""
        return np.asarray(get(self.robot, "base_velocity"), np.float32)

    @property
    def eef(self) -> np.ndarray:
        """World XYZ + XYZW, one row per arm in YAML order."""
        states = get(self.robot or (), "eef")
        if states is None:
            raise ValueError("robot.eef was excluded from this observation")
        return np.asarray([get(state, "world") for _, state in states], np.float32).reshape(-1, 7)

    @property
    def qpos(self) -> np.ndarray:
        """Measured non-base coordinates in QPOS command order, including observation noise."""
        values = get(self.robot or (), "qpos")
        if values is None:
            raise ValueError("robot.qpos was excluded from this observation")
        return values

    def policy_state(self):
        """Numeric observation shared by Gymnasium and the WebSocket policy."""
        return {
            "qpos": self.qpos,
            "eef": self.eef,
            "base_pose": self.base_pose,
            "base_velocity": self.base_velocity,
            **({"images": dict(self.images)} if self.images else {}),
        }

    def to_dict(self):
        return {
            name: plain(value) if value else {}
            for name in ("images", "cameras", "robot", "task")
            if (value := getattr(self, name)) is not None
        }


Obs = Observation


def box(shape):
    return spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)


def exclude_fields(pairs, exclusions, prefix=""):
    result = []
    for key, value in pairs:
        path = f"{prefix}.{key}" if prefix else key
        if path in exclusions:
            continue
        if (
            isinstance(value, tuple)
            and value
            and all(isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str) for v in value)
        ):
            value = exclude_fields(value, exclusions, path)
        result.append((key, value))
    return tuple(result)


@lru_cache(maxsize=4096)
def local_bounds(usd_path, scale, body_path):
    stage = reference_stage("Asset", usd_path, IDENTITY, scale, actor_pose=True)
    root = stage.GetPrimAtPath("/Asset")
    body = (
        stage.GetPrimAtPath("/Asset/" + body_path.split("/", 2)[2])
        if body_path and body_path.count("/") > 1
        else root
    )
    return _bounds_in_frame(root, (body if body.IsValid() else root) if body_path else None)


@lru_cache(maxsize=4096)
def _room_bounds(usd_path, room_path, shared, variants, name, body_path):
    stage = Usd.Stage.CreateInMemory()
    compose_room(stage, usd_path, room_path, shared, variants)
    root = stage.GetPrimAtPath(f"{room_path}/furniture/{name.removeprefix('room/')}")
    return _bounds_in_frame(root, stage.GetPrimAtPath(body_path))


def _bounds_in_frame(root, body):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(root)
    if body is not None:
        frame = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(body))
        frame.SetScale(Gf.Vec3d(1))
        box.Transform(frame.GetMatrix().GetInverse())
    box = box.ComputeAlignedRange()
    return np.array(box.GetMin()), np.array(box.GetMax())


class Env(gym.Env):
    """One Newton scene, with fixed Gymnasium spaces when constructed with a task."""

    def __init__(
        self,
        task=None,
        *,
        images=None,
        command_type=None,
        render=None,
        obs_exclude=None,
        seed=0,
        visuals=False,
        device=None,
        privileged=False,
        scoring: Scoring | None = None,
    ):
        if images is not None and render is not None and images != render:
            raise ValueError("images and render must agree when both are specified")
        if render is None:
            render = images if images is not None else task is None
        self.render_enabled = render
        self.obs_exclude = tuple(obs_exclude or ())
        self.seed = seed
        self.visuals = visuals
        self.device = device
        self.task = self.physics = self.renderer = self.term = None
        self._privileged = None
        if privileged:
            from sim.world.privileged import _PrivilegedSession  # noqa: PLC0415 Load only in solver sessions.

            self._privileged = _PrivilegedSession(self)
        self._ik_chains = ()
        self._policy_task = task
        self._policy_scoring = scoring
        if task is not None:
            try:
                self._init_policy(task, command_type)
            except Exception:
                self.close()
                raise

    @property
    def privileged(self):
        """Return the solver interface of an explicitly privileged session."""
        if self._privileged is None:
            raise PermissionError("This simulator session has no privileged interface")
        return self._privileged

    def _init_policy(self, task, command_type):
        robot = task.robot
        default_type = CommandType.MOBILE_QPOS if robot.mobile_control else CommandType.QPOS
        self.command_type = CommandType(command_type or default_type)
        if self.command_type.cartesian:
            raise ValueError("Gymnasium actions require a joint command")
        layout = self.command_type.layout(robot)
        required = ["robot.qpos", "robot.eef", "robot.base_pose", "robot.base_velocity"]
        required.extend(f"robot.eef.{part.name}.world" for part in robot.parts if part.kind == "arm")
        for path in self.obs_exclude:
            if any(key == path or key.startswith(path + ".") for key in required):
                raise ValueError(f"Gymnasium observations require {path}")
        cameras = tuple(
            cam
            for cam in task.image_sensors
            if self.render_enabled
            and "images" not in self.obs_exclude
            and f"images.{cam.name}" not in self.obs_exclude
        )
        self.reset_scene(task, render=False, scoring=self._policy_scoring)
        model = self.physics.model
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        low, high = [], []
        for name, _ in layout:
            if name == "wheels" and robot.drive_wheels:
                limits = model.joint_velocity_limit.numpy()[self.physics.drive_dofs]
                low.extend(-limits)
                high.extend(limits)
                continue
            part = self.part(name)
            if part.kind == "gripper":
                low.append(0)
                high.append(1)
            elif part.kind == "base":
                low.extend(-np.asarray(robot.max_vel))
                high.extend(robot.max_vel)
            else:
                dofs = list(self.binding(name).dofs)
                low.extend(lower[dofs])
                high.extend(upper[dofs])
        self.action_space = spaces.Box(np.asarray(low, np.float32), np.asarray(high, np.float32))
        self.observation_space = spaces.Dict(
            qpos=box((sum(p.action_dim for p in robot.parts if p.kind != "base"),)),
            eef=box((sum(p.kind == "arm" for p in robot.parts), 7)),
            base_pose=box((7,)),
            base_velocity=box((3,)),
        )
        if cameras:
            self.observation_space["images"] = spaces.Dict(
                {cam.name: spaces.Box(0, 255, (*reversed(cam.resolution), 3), np.uint8) for cam in cameras}
            )

    def reset(self, *, seed=None, options=None):
        if self._policy_task is None:
            raise ValueError("Pass a task to Env(task) for Gymnasium, or use reset_scene(task)")
        super().reset(seed=seed)
        if seed is not None:
            self.seed = seed
        return self.reset_scene(self._policy_task, scoring=self._policy_scoring).policy_state(), {}

    def can_reuse_scene(self, task, *, reuse_rigid_poses=False):
        """Check whether a reset can retain the current scene model."""
        return self._scene_reset_roots(task, reuse_rigid_poses) is not None

    def _scene_reset_roots(self, task, reuse_rigid_poses):
        if self.physics is None:
            return None
        return self.physics.scene_reset_roots(
            task, reuse_rigid_poses=reuse_rigid_poses and not self.render_enabled
        )

    def reset_scene(
        self, task, state=(), *, render=True, scoring: Scoring | None = None, reuse_rigid_poses=False
    ):
        """Load or reuse a scene, optionally restore its recorded state, and return an Observation."""
        root_poses = self._scene_reset_roots(task, reuse_rigid_poses)
        rebuild = root_poses is None
        if rebuild:
            self.close()
        try:
            if rebuild:
                visuals = self.visuals or bool(
                    self.render_enabled and task.robot.source and task.robot.visual_usd
                )
                self.physics = Physics(task, device=self.device, visuals=visuals)
                if self.render_enabled:
                    self.renderer = make_renderer(task, self.physics)
            self.task = task
            self.physics.task = task
            self.physics.reset(root_poses=root_poses or ())
            if state:
                self.physics.restore(state)
            self.labels = tuple(self.physics.model.body_label)
            self.refresh()
            if not rebuild and hasattr(self.renderer, "reset"):
                self.renderer.reset()
            self.term: Scoring | None = scoring
            if self.term is not None:
                self.term.reset(self)
            self.previous_action = self.physics.applied_qpos.copy() if state else None
            if self._privileged is not None:
                self._privileged._clear_snapshots()
            return self.observe(render)
        except Exception:
            self.close()
            raise

    def step(self, action, render=True, *, evaluate=None):
        """Advance one control frame. Env(task) returns policy data and Env() returns an Observation."""
        policy = self._policy_task is not None
        if evaluate is None:
            evaluate = self.term is not None
        if policy:
            if self.task is not self._policy_task:
                raise gym.error.ResetNeeded("Call reset() on Env(task) before a Gymnasium step")
            if (self.term is not None and not evaluate) or (
                not render and "images" in self.observation_space
            ):
                raise ValueError("A Gymnasium step requires configured scoring and observations")
            action = Command(self.command_type, action)
        elif self.task is None or (evaluate and self.term is None):
            raise gym.error.ResetNeeded(
                "Call reset_scene(task) with matching evaluation settings before step"
            )
        if evaluate and self.term is None:
            raise ValueError("Evaluation requires a scoring callback")
        self.advance(action, evaluate=evaluate)
        if not evaluate:
            obs = self.observe(render)
            if policy:
                return obs.policy_state(), 0.0, False, 0 < self.task.max_sim_steps <= self.physics.frame, {}
            return obs, 0.0, False, False, None
        self.term.update(self)
        info = self.term.result()
        info["failed"] = self.term.failed
        obs = self.observe(render)
        return (
            obs.policy_state() if policy else obs,
            self.term.reward,
            self.term.success or self.term.failed,
            0 < self.task.max_sim_steps <= self.physics.frame,
            info,
        )

    def advance(self, action, *, evaluate=True):
        """Step physics and refresh the host state for interactive clients."""
        if isinstance(action, Command):
            action, wheels = action.resolve(self)
            if wheels is not None:
                self.set_wheel_speeds(wheels)
        observer = self.term.physics_substep if evaluate and self.term is not None else None
        self.physics.step(
            action, observe_substep=None if observer is None else lambda substep: observer(self, substep)
        )
        self.previous_action = self.physics.applied_qpos.copy()
        self.refresh()

    def close(self):
        self._ik_chains = ()
        if self._privileged is not None:
            self._privileged._clear_snapshots()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.physics = self.task = self.term = None
        # Newton models and the MuJoCo contact callback are reference cycles; a long-lived process rarely runs
        # a full collection, so return their device memory now instead of accumulating scenes until OOM.
        gc.collect()

    def checkpoint(self) -> dict:
        """Capture a cross-process serializable checkpoint of physics, action, and scoring state."""
        if self.physics is None:
            raise RuntimeError("Load a simulator scene before creating a checkpoint")
        return {
            "schema_version": 1,
            "physics": PhysicsSnapshot.capture_dict(self.physics),
            "previous_action": None if self.previous_action is None else self.previous_action.copy(),
            "term": _checkpoint_term(self.term),
        }

    def restore_checkpoint(self, data: dict) -> None:
        """Restore a cross-process checkpoint onto the live environment."""
        if self.physics is None:
            raise RuntimeError("Load a simulator scene before restoring a checkpoint")
        if data.get("schema_version") != 1:
            raise ValueError(f"Unsupported Env checkpoint schema_version: {data.get('schema_version')!r}")
        PhysicsSnapshot.restore_dict(self.physics, data["physics"])
        prev = data.get("previous_action")
        self.previous_action = None if prev is None else np.array(prev, copy=True)
        term_data = data.get("term")
        if self.term is not None and term_data is not None:
            _restore_term(self.term, term_data)
        self.refresh(recording=False)
        if hasattr(self.renderer, "reset"):
            self.renderer.reset()
        if self._privileged is not None:
            self._privileged._clear_snapshots()

    def refresh(self, *, recording=True):
        body_q, body_qd, self.joint_q, self.joint_qd, self.forces = self.physics.read_host_state(
            recording=recording
        )
        self.body_q = body_q.astype(float)
        self.body_qd = body_qd.astype(float)

    def observe(self, render=True):
        physics, task = self.physics, self.task
        images = ()
        if render and self.renderer is not None and "images" not in self.obs_exclude:
            images = []
            for cam, rgb in zip(task.robot.cameras, self.renderer.render(self), strict=True):
                rgb = cam.sense(rgb, self.seed, physics.frame)
                images.append(
                    (cam.name, draw_cue(task.visual_cue, cam, rgb, self) if task.visual_cue else rgb)
                )
            images = tuple(images)
        host_state = physics.host_state
        body_q = host_state[0]
        base_pose = physics.base_pose(body_q)
        base_vel = physics.base_velocity(host_state=host_state)
        qpos = physics.read_qpos(host_state=host_state)
        joint_sigma, gripper_sigma, seed = task.state_noise
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(physics.frame,)))
        noise = rng.normal(0, joint_sigma, qpos.shape).astype(np.float32)
        offset = 0
        for g in task.robot.parts if "robot" not in self.obs_exclude else ():
            if g.kind == "gripper":
                noise[offset] = rng.normal(0, gripper_sigma)
            offset += g.action_dim
        qpos = qpos + noise
        groups, eefs, fingers, openings = [], [], [], []
        offset = 0
        for g in task.robot.parts if "robot" not in self.obs_exclude else ():
            dofs = list(physics.bindings[g.name].dofs)
            velocity = base_vel if g.kind == "base" else self.joint_qd[dofs]
            if g.kind == "gripper":
                velocity = velocity[:1] / (g.open[0] - g.closed[0])
                openings.append((g.parent, float(qpos[offset])))
            state = (("position", qpos[offset : offset + g.action_dim]), ("velocity", velocity))
            groups.append((g.name, state))
            offset += g.action_dim
            if g.kind != "arm":
                continue
            pose = self.eef_pose(g.name)
            rel_base = wp.transform_multiply(wp.transform_inverse(transform(base_pose)), transform(pose))
            state = (
                ("world", pose.copy()),
                ("base", np.array([*rel_base.p, *rel_base.q])),
                ("velocity", self.eef_velocity(g.name).copy()),
            )
            eefs.append((g.name, state))
            indices = [self.link_body(g.name, f) for f in self.fingers(g.name)]
            forces = (
                self.forces[indices].sum(axis=1) if self.forces is not None else np.zeros((len(indices), 3))
            )
            fingers.append((g.name, tuple(forces)))
        cameras = []
        for cam in task.robot.cameras if "cameras" not in self.obs_exclude else ():
            pose = self.camera_extrinsics(cam)
            cameras.append((cam.name, (("intrinsics", cam.intrinsics()), ("extrinsics", pose))))
        positions = [
            get(state, "position")
            for part, (_, state) in zip(task.robot.parts, groups, strict=False)
            if part.kind != "base"
        ]
        robot = (
            ("qpos", np.concatenate(positions) if positions else np.empty(0, np.float32)),
            ("groups", tuple(groups)),
            ("gripper_opening", tuple(openings)),
            ("eef", tuple(eefs)),
            ("finger_contact_forces", tuple(fingers)),
            ("previous_action", self.previous_action),
            ("base_pose", base_pose),
            ("base_velocity", base_vel),
        )
        task_state = (
            ("prompt", task.prompt),
            ("case_id", task.case_id),
            ("step", physics.frame),
            ("time", physics.sim_time),
        )
        sections = (
            ("images", images),
            ("cameras", tuple(cameras)),
            ("robot", robot),
            ("task", task_state),
        )
        filtered = exclude_fields(sections, self.obs_exclude)
        return Observation(*(get(filtered, name) for name in ("images", "cameras", "robot", "task")))

    def camera_extrinsics(self, cam):
        parent = (
            self.robot_base_pose()
            if cam.parent is None
            else self.link_pose(
                self.task.robot.parts[0].name if cam.parent == "robot" else cam.parent, cam.link
            )
        )
        return cam.extrinsics(parent)

    def solve_ik(self, arm, pose, *, seed=None) -> MotionResult:
        """Solve a world XYZ + XYZW end-effector target in the arm's configured joint order.

        Use the active servo target or measured arm coordinates as the default seed.
        Check self-collision at the measured gripper opening.
        """
        if self.task is None:
            raise RuntimeError("reset the environment before solving IK")
        if not isinstance(arm, str) or not any(
            p.name == arm and p.kind == "arm" for p in self.task.robot.parts
        ):
            return MotionResult(
                reason=MotionFailure(
                    "invalid_goal", arm if isinstance(arm, str) else None, "Expected a configured arm."
                )
            )
        return self.ik_chain(arm).solve(pose, seed)

    def ik_chain(self, name, *, upstream=None, orientation_only=False):
        key = (name, upstream, orientation_only)
        chain = get(self._ik_chains, key)
        if chain is None:
            chain = Kinematics(self, name, upstream=upstream, orientation_only=orientation_only)
            self._ik_chains += ((key, chain),)
        return chain

    def set_wheel_speeds(self, speeds):
        """Set physical wheel motor rates (rad/s) in the robot preset's drive order until changed or reset."""
        self.physics.set_wheel_speeds(speeds)

    def binding(self, name):
        return self.physics.bindings[name]

    def part(self, name):
        return next(p for p in self.task.robot.parts if p.name == name)

    def link_body(self, name, link):
        if isinstance(self.physics, Physics):
            key = (name, link)
            cached = self.physics._link_body_cache.get(key)
            if cached is not None:
                return cached
            frame = next(
                frame
                for frame in self.physics.rigid_links(name)
                if self.physics.rigid_labels[frame].endswith("/" + link)
            )
            self.physics._link_body_cache[key] = frame
            return frame
        return next(
            frame
            for frame in self.physics.rigid_links(name)
            if self.physics.rigid_labels[frame].endswith("/" + link)
        )

    def link_pose(self, name, link):
        return self.rigid_pose(self.link_body(name, link))

    def eef_pose(self, arm):
        return self.link_pose(arm, self.part(arm).eef)

    def eef_velocity(self, arm):
        return self.body_qd[self.link_body(arm, self.part(arm).eef)]

    def fingers(self, arm):
        return self.physics.fingers(arm)

    def gripper(self, arm):
        return next(p for p in self.task.robot.parts if p.kind == "gripper" and p.parent == arm)

    def behavior(self, name):
        return next(b for b in self.physics.behaviors if b.obj.name == name)

    def bodies(self, name):
        return self.physics.bodies(name)

    def rigid_links(self, name):
        return self.physics.rigid_links(name)

    @property
    def rigid_labels(self):
        return self.physics.rigid_labels

    def root_body(self, name):
        bodies = self.bodies(name)
        return bodies[0] if bodies else None

    def rigid_pose(self, frame):
        return self.physics.rigid_pose(frame, self.body_q)

    def rigid_velocity(self, frame):
        return self.physics.rigid_velocity(frame, self.body_qd)

    def root_pose(self, name):
        frames = self.physics.rigid_links(name)
        return self.rigid_pose(frames[0]) if frames else np.asarray(self.task.object(name).pose, float)

    def lin_vel(self, name):
        b = self.root_body(name)
        return np.zeros(3) if b is None else self.body_qd[b][:3]

    def ang_vel(self, name):
        b = self.root_body(name)
        return np.zeros(3) if b is None else self.body_qd[b][3:]

    def joint_indices(self, subject, joint):
        placed = next(p for p in self.physics.objects if p[0] == subject)
        model = self.physics.model
        j = next(j for j in placed[2] if model.joint_label[j].rsplit("/", 1)[-1] == joint)
        if isinstance(self.physics, Physics):
            return j, int(self.physics.q_start[j]), int(self.physics.qd_start[j])
        return j, int(model.joint_q_start.numpy()[j]), int(model.joint_qd_start.numpy()[j])

    def joint_state(self, subject, joint):
        locked = get(self.task.object(subject).locked_joint_positions, joint)
        if locked is not None:
            return locked, 0.0
        _, q, qd = self.joint_indices(subject, joint)
        return float(self.joint_q[q]), float(self.joint_qd[qd])

    def particle_positions(self, name):
        members = get(self.task.rigid_groups, name)
        if members is not None:
            return np.asarray([self.root_pose(member)[:3] for member in members])
        return self.physics.particles(name)[0].numpy()

    def particle_velocities(self, name):
        members = get(self.task.rigid_groups, name)
        if members is not None:
            return np.asarray([self.lin_vel(member) for member in members])
        return self.physics.particles(name)[1].numpy()

    def bounds_local(self, name):
        obj = self.task.object(name)
        frames = self.physics.rigid_links(name)
        label = self.physics.rigid_labels[frames[0]] if frames else None
        if obj in self.task.room_behaviors:
            task = self.task
            return _room_bounds(
                task.scene_usd, task.scene_prim, task.scene_shared, task.room_variants, name, label
            )
        return local_bounds(str(obj.usd_path), obj.scale, label)

    def bounds_corners_world(self, name):
        lo, hi = self.bounds_local(name)
        corners = np.where(np.indices((2, 2, 2)).reshape(3, -1).T, hi, lo)
        return transform_points(self.root_pose(name), corners)

    def contact_force(self, bodies_a, bodies_b):
        return self.physics.contact_force(bodies_a, bodies_b)

    def finger_contacts(self, arm, name):
        if self.physics.has_cloth(name):
            return [
                self.physics.cloth_contact_force((self.link_body(arm, f),), name) for f in self.fingers(arm)
            ]
        bodies = self.physics.rigid_links(name)
        return [self.contact_force((self.link_body(arm, f),), bodies) for f in self.fingers(arm)]

    def object_contact(self, a, b):
        return self.physics.object_contact(a, b)

    def robot_base_pose(self):
        """Robot base XYZ and XYZW in world coordinates."""
        if isinstance(self.physics, Physics):
            return self.physics.base_pose(self.body_q)
        return self.physics.base_pose()

    def body_masses(self, bodies):
        return self.physics.rigid_masses(bodies)

    def attached_body_pose(self, body, local):
        """Compose a body-local pose with the current body pose."""
        world = wp.transform_multiply(transform(self.rigid_pose(body)), transform(local))
        return np.array((*world.p, *world.q))

    def body_center_of_mass(self, body):
        """World centre of mass of one Newton body."""
        physics = self.physics
        center = (
            physics.body_com[body]
            if body < physics.model.body_count
            else physics.static_frames[body - physics.model.body_count].center
        )
        return transform_points(self.rigid_pose(body), center)

    def scene_behavior(self, name):
        """Find a scene mechanism by its authored behavior name."""
        return next(b for b in self.physics.behaviors if get(b.obj.behavior_params, "name") == name)

    # Contact state

    def normal_contact_pairs(self, bodies, others):
        """Normal-only world force on each requesting body, by counterpart."""
        if self.forces is None:
            return np.zeros((len(bodies), len(others), 3), dtype=np.float32)
        physics = self.physics
        cached = getattr(self, "_normal_contact_cache", None)
        if cached is None or cached[0] is not self.forces or cached[1] != physics.frame:
            friction = physics.contact_sensor.force_matrix_friction.numpy().reshape(self.forces.shape)
            cached = self.forces, physics.frame, self.forces - friction
            self._normal_contact_cache = cached
        count = physics.model.body_count
        a, b = np.asarray(bodies, dtype=int), np.asarray(others, dtype=int)
        dynamic_a, dynamic_b = np.flatnonzero(a < count), np.flatnonzero(b < count)
        if len(dynamic_a) == len(a) and len(dynamic_b) == len(b):
            return cached[2][np.ix_(a, b)]
        result = physics.fixed_contact_pairs(a, b, normal=True)
        result[np.ix_(dynamic_a, dynamic_b)] = cached[2][np.ix_(a[dynamic_a], b[dynamic_b])]
        return result

    def normal_contact_history(self, bodies, others, substeps=None):
        """Normal force rows for the requested physics substeps, oldest first."""
        physics = self.physics
        substeps = physics.decimation if substeps is None else substeps
        sensor = physics.history_sensor
        if sensor is None or not 0 < substeps <= physics.decimation:
            raise ValueError(f"Contact history of {substeps} physics steps is unavailable")
        cached = getattr(self, "_normal_contact_history_cache", None)
        if cached is None or cached[0] is not self.body_q or cached[1] != physics.frame:
            cached = (
                self.body_q,
                physics.frame,
                physics.contact_history.numpy(),
                int(physics.history_cursor.numpy()[0]),
            )
            self._normal_contact_history_cache = cached
        _, _, forces, cursor = cached
        rows = [sensor.sensing_indices.index(body) for body in bodies]
        slots = np.arange(cursor - substeps, cursor) % physics.decimation
        frames = physics.shape_frames[sensor.counterpart_indices[0]]
        result = np.empty((substeps, len(rows), len(others), 3), dtype=forces.dtype)
        for index, frame in enumerate(others):
            result[:, :, index] = forces[np.ix_(slots, rows, np.flatnonzero(frames == frame))].sum(axis=2)
        return result

    def rigid_contact_arrays(self):
        """Return body IDs, force on the first body, and the authored contact normal."""
        if self.forces is None:
            ids = np.empty(0, dtype=int)
            vectors = np.empty((0, 3), dtype=np.float32)
            return ids, ids, vectors, vectors
        if getattr(self, "_rigid_contact_pose", None) is not self.body_q:
            self._rigid_contact_arrays = self.physics.rigid_contact_rows()
            self._rigid_contact_pose = self.body_q
        return self._rigid_contact_arrays

    def total_normal_contact_force(self, bodies):
        live = [b for b in bodies if b < self.physics.model.body_count]
        force = self.physics.normal_contact_force(live) if live else np.zeros(3)
        if len(live) != len(bodies):
            first, second, forces, normals = self.rigid_contact_arrays()
            unit = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.divide(normals, unit, out=np.zeros_like(normals), where=unit != 0)
            normal_force = (forces * normals).sum(axis=1)[:, None] * normals
            fixed = set(bodies) - set(live)
            force = force + normal_force[np.isin(first, tuple(fixed))].sum(axis=0)
            force = force - normal_force[np.isin(second, tuple(fixed))].sum(axis=0)
        return force

    def rigid_contact_normal_loads(self, first, second):
        """Contact row indices and normal loads for one body pair."""
        a, b, force, normal = self.rigid_contact_arrays()
        rows = np.flatnonzero(((a == first) & (b == second)) | ((a == second) & (b == first)))
        loads = np.abs((force[rows] * normal[rows]).sum(axis=1))
        return rows, loads

    # Joint state

    def object_joints(self, name):
        """Names, coordinates, kinds and limits of bounded scalar joints."""
        return self.physics.object_joints(name)

    def cloth_positions(self, name):
        """Live cloth nodes in world coordinates."""
        return self.physics.cloth(name)[0].numpy()


_GRAPH_SCORE_ATTRS = (
    "step",
    "_stable",
    "success",
    "failed",
    "_required_met",
    "first_success_step",
    "score",
    "reward",
    "outcome",
    "diagnostics",
    "_states",
    "_violations",
    "state",
    "_placement_frames",
    "_substep",
)


def _checkpoint_term(term):
    if term is None:
        return None
    if hasattr(term, "checkpoint") and hasattr(term, "restore_checkpoint"):
        return {"kind": "custom", "data": term.checkpoint()}
    if all(hasattr(term, attr) for attr in _GRAPH_SCORE_ATTRS):
        return {
            "kind": "graph_score",
            "attrs": {attr: encode_checkpoint_value(getattr(term, attr)) for attr in _GRAPH_SCORE_ATTRS},
        }
    return None


def _restore_term(term, data: dict) -> None:
    kind = data.get("kind")
    if kind == "custom":
        term.restore_checkpoint(data["data"])
        return
    if kind == "graph_score":
        for attr, raw in data["attrs"].items():
            setattr(term, attr, decode_checkpoint_value(raw))
        return
    raise ValueError(f"Unsupported term checkpoint kind: {kind!r}")


GymEnv = Env
