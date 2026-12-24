"""Action-driven simulator execution and observation publication."""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import gymnasium as gym
import numpy as np
import zmq

from eva_sim.content.robots import Robot
from eva_sim.core.control import (
    ExecutionControlState,
    RecordingActiveError,
    SceneRebuildRequired,
    SimulationState,
    WireAction,
    WireObservation,
    route_actions,
)
from eva_sim.tasks import Scene
from eva_sim.tasks.env import EvaSimEnv
logger = logging.getLogger("eva_sim.run")


@dataclasses.dataclass
class _SameFrameImageCache:
    """Cache final policy images for exactly one runtime scene frame."""

    runtime: object | None = None
    scene_revision: int | None = None
    frame_id: int | None = None
    images: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)

    def matches(self, runtime: object, scene_revision: int, frame_id: int) -> bool:
        """Return whether the cache belongs to the requested simulation frame."""
        return (
            self.runtime is runtime
            and self.scene_revision == scene_revision
            and self.frame_id == frame_id
        )

    def store(
        self,
        runtime: object,
        scene_revision: int,
        frame_id: int,
        images: dict[str, np.ndarray],
    ) -> None:
        """Replace the cache with one frame's fully processed images."""
        self.runtime = runtime
        self.scene_revision = scene_revision
        self.frame_id = frame_id
        self.images = images

    def reset(self) -> None:
        """Invalidate all cached frame identity and image data."""
        self.runtime = None
        self.scene_revision = None
        self.frame_id = None
        self.images = {}


def _wire_observation(
    observation,
    capture_time: float,
    robot: Robot,
    sim_state: dict,
    state_noise_seed: int | None = None,
    state_noise_joint_sigma_rad: float = 0.0,
    state_noise_gripper_sigma_normalized: float = 0.0,
) -> WireObservation:
    """Build a Client observation with the completed action's execution feedback."""
    qpos = observation.qpos
    if state_noise_seed is not None:
        # Index noise by simulation frame so heartbeats and dropped sends cannot shift it.
        state_noise_rng = np.random.default_rng(
            np.random.SeedSequence(state_noise_seed, spawn_key=(int(observation.frame_id),))
        )
        noise = state_noise_rng.normal(
            0.0, state_noise_joint_sigma_rad, size=qpos.shape
        ).astype(np.float32)
        offset = 0
        for arm in robot.arms.values():
            noise[offset + arm.action_dim - 1] = state_noise_rng.normal(
                0.0, state_noise_gripper_sigma_normalized
            )
            offset += arm.action_dim
        qpos = qpos + noise
    qpos = robot.runtime_to_external_qpos(qpos)
    return WireObservation(
        t=capture_time,
        images=observation.images,
        state=robot.split_qpos(qpos),
        sim_state=sim_state,
    )


class SimulationNode:
    """Own transport, per-episode action timing, and policy observations."""

    def __init__(self, args, manager, control_server, task, render_profile) -> None:
        self.args = args
        self.manager = manager
        self.control_server = control_server
        self.task = task
        self.render_profile = render_profile
        context = zmq.Context.instance()
        self.observation_socket = context.socket(zmq.PUB)
        self.observation_socket.setsockopt(zmq.SNDHWM, 1024)
        self.observation_socket.bind(self.args.obs_endpoint)
        self.action_socket = context.socket(zmq.SUB)
        self.action_socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.action_socket.setsockopt(zmq.RCVHWM, 16)
        self.action_socket.bind(self.args.action_endpoint)
        control_endpoint = (
            f"http://127.0.0.1:{self.args.control_port}"
            if self.control_server is not None
            else "disabled"
        )
        logger.info(
            "node ready task=%s robot=%s scenes=%d obs=%s action=%s control=%s "
            "pacing=%s physics_hz=%.1f control_hz=%.1f max_episode_steps=%d "
            "termination_policy=%s auto_start=%s action_timeout=%.1f image_mode=%s "
            "render_profile=%s same_frame_cache=%s simulation_seed=%s device=%s",
            self.task.name,
            self.args.robot,
            len(self.manager.scenes),
            self.args.obs_endpoint,
            self.args.action_endpoint,
            control_endpoint,
            self.args.pacing,
            1.0 / self.manager.env.runtime.physics_dt,
            1.0 / self.manager.env.runtime.control_dt,
            self.manager.max_episode_steps,
            self.args.termination_policy,
            self.args.auto_start,
            self.args.action_timeout,
            self.args.image_mode,
            self.args.render_profile,
            self.args.image_mode != "disabled",
            self.args.simulation_seed,
            self.manager.env.runtime.device,
        )

        self.step_count = 0
        self.render_count = 0
        self.render_cache_hits = 0
        self.render_refresh_count = 0
        self.render_cache = _SameFrameImageCache()
        self.terminal_publish_pending = False
        self.control = ExecutionControlState(termination_policy=self.args.termination_policy)
        self.control.reset(
            auto_start=self.args.auto_start,
            now=time.monotonic(),
            start_paused=self.args.start_paused,
        )
        self.observation = self.manager.env.runtime.observe({})
        self.motion = None
        self.applied_action_time = None
        self.next_observation_at = 0.0
        self._delay_rng = None
        self._delay_step_bounds = (0, 0)
        self._state_noise_seed = None
        self._state_noise_joint_sigma_rad = 0.0
        self._state_noise_gripper_sigma_normalized = 0.0
        self._pending_action = None
        self._pending_action_time = None
        self._pending_delay_steps = 0
        self._configure_episode_perturbations()

    def _configure_episode_perturbations(self) -> None:
        """Reset deterministic execution-delay and policy-state-noise streams."""
        perturbations = self.manager.env.runtime.task.scene.environment.get(
            "eval_perturbations", {}
        )
        delay = perturbations.get("action_delay")
        if delay is None:
            self._delay_rng = None
            self._delay_step_bounds = (0, 0)
        else:
            self._delay_rng = np.random.default_rng(delay["seed"])
            self._delay_step_bounds = (delay["min_steps"], delay["max_steps"])

        noise = perturbations.get("state_noise")
        if noise is None:
            self._state_noise_seed = None
            self._state_noise_joint_sigma_rad = 0.0
            self._state_noise_gripper_sigma_normalized = 0.0
        else:
            self._state_noise_seed = noise["seed"]
            self._state_noise_joint_sigma_rad = noise["joint_sigma_rad"]
            self._state_noise_gripper_sigma_normalized = noise["gripper_sigma_normalized"]

        self._pending_action = None
        self._pending_action_time = None
        self._pending_delay_steps = 0

    def publish_control_status(self) -> None:
        if self.control_server is None:
            return
        completed = self.control.state is SimulationState.COMPLETED
        result = None
        if completed:
            result = {
                "task_result": self.observation.task_result,
                "stop_reason": self.control.stop_reason,
                "frame_id": int(self.observation.frame_id),
            }
        self.control_server.update_status(
            {
                "ready": True,
                "state": self.control.state.value,
                "termination_policy": self.control.termination_policy,
                "pacing": self.args.pacing,
                "auto_start": bool(self.args.auto_start),
                "world_instance_id": self.manager.world_instance_id,
                "scene_revision": int(self.manager.scene_revision),
                "collection_reset_requested": self.manager.collection_reset_requested,
                "task_item_index": int(self.manager.task_item_index),
                "scene_id": self.manager.scenes[self.manager.task_item_index].scene_id,
                "task_id": self.manager.scenes[self.manager.task_item_index].task_id,
                "render_profile": self.args.render_profile,
                "layout_index": int(self.manager.layout_index),
                "prompt": self.manager.env.runtime.task.prompt,
                # SceneManager replaces, never mutates, this scene snapshot on reset.
                "metadata": self.manager.metadata,
                "frame_id": int(self.observation.frame_id),
                "evaluation_steps": int(self.control.evaluation_steps),
                "physics_active": bool(self.control.physics_active),
                "stop_reason": self.control.stop_reason,
                "result": result,
                "prepared_frame0": bool(
                    self.control.state is SimulationState.PAUSED
                    and self.observation.frame_id == 0
                    and not self.control.physics_active
                ),
            }
        )

    def _world_status(self) -> dict[str, object]:
        """Return the small status payload used to acknowledge world commands."""
        return {
            "state": self.control.state.value,
            "physics_active": bool(self.control.physics_active),
            "world_instance_id": self.manager.world_instance_id,
            "scene_revision": int(self.manager.scene_revision),
            "task_item_index": int(self.manager.task_item_index),
            "layout_index": int(self.manager.layout_index),
            "frame_id": int(self.observation.frame_id),
            "prepared_frame0": bool(
                self.control.state is SimulationState.PAUSED
                and self.observation.frame_id == 0
                and not self.control.physics_active
            ),
        }

    def _reset_after_scene_change(self, *, start_paused: bool) -> None:
        """Reset node-owned episode state after resetting or rebuilding the scene."""
        self.render_cache.reset()
        self.applied_action_time = None
        self.terminal_publish_pending = False
        self.control.reset(
            auto_start=self.args.auto_start,
            now=time.monotonic(),
            start_paused=start_paused,
        )
        self._configure_episode_perturbations()
        self._pending_action = None
        self._pending_action_time = None
        self._pending_delay_steps = 0
        env = self.manager.env
        self.manager.qpos_action = env.runtime.read_qpos()
        self.observation = env.runtime.observe(
            {}, evaluate_task=self.control.task_evaluation_enabled
        )

    def _apply_world_request(
        self, action: str, payload: dict[str, object]
    ) -> dict[str, object]:
        """Apply a synchronous prepare or pause request on the simulator thread."""
        if action == "pause":
            self.control.pause()
            self._pending_action = None
            self._pending_action_time = None
            self._pending_delay_steps = 0
            self.motion = None
            self.publish_control_status()
            return self._world_status()
        if action != "prepare":
            raise ValueError(f"unknown world request: {action!r}")
        allow_rebuild = payload.get("allow_rebuild", True)
        if type(allow_rebuild) is not bool:
            raise ValueError("allow_rebuild must be a boolean")
        self.manager.request_reset(
            task_item_index=payload.get("task_item_index"),
            layout_index=payload.get("layout_index"),
        )
        try:
            changed = self.manager.apply_pending(
                allow_rebuild=allow_rebuild,
                on_progress=self.control_server.set_phase if self.control_server else None,
            )
        except SceneRebuildRequired:
            self.publish_control_status()
            raise
        if not changed:
            raise RuntimeError("world prepare did not reset a scene")
        self._reset_after_scene_change(start_paused=True)
        self.publish_control_status()
        return self._world_status()

    def receive(self):
        """Apply lifecycle requests and select the next command from the transport."""
        self.motion = None
        if self.control_server is not None:
            self.control_server.apply_world_requests(self._apply_world_request)
            self.control_server.apply_requests(self.manager)
        start_requested = self.manager.consume_start()
        reset_applied = self.manager.apply_pending(
            on_progress=self.control_server.set_phase if self.control_server else None,
        )
        env = self.manager.env
        received_messages = []
        while True:
            try:
                received_messages.append(WireAction.unpack(self.action_socket.recv(zmq.NOBLOCK)))
            except zmq.Again:
                break
        routed = route_actions(received_messages, self.manager.world_instance_id)
        if routed.motion_messages:
            logger.debug(
                "action received count=%d newest_t=%.9f state=%s frame=%d",
                len(routed.motion_messages), routed.motion_messages[-1].t,
                self.control.state.value, self.manager.env.runtime.frame_id,
            )

        if routed.lifecycle_messages:
            logger.debug(
                "ignored %d Client lifecycle messages; use SIM control API",
                len(routed.lifecycle_messages),
            )

        if reset_applied:
            self._reset_after_scene_change(start_paused=self.args.start_paused)
            start_requested = False


        motion_messages = () if reset_applied else routed.motion_messages
        if not self.control.physics_active and motion_messages:
            logger.info(
                "discarded %d motion messages while state=%s",
                len(motion_messages),
                self.control.state.value,
            )
            motion_messages = ()
        was_paused = self.control.state is SimulationState.PAUSED
        started_from_paused = False
        if start_requested:
            try:
                if self.control.start(time.monotonic()):
                    started_from_paused = was_paused
                    logger.info(
                        "formal evaluation started task_item=%d layout=%d",
                        self.manager.task_item_index,
                        self.manager.layout_index,
                    )
            except RuntimeError as error:
                logger.warning("ignored invalid start request: %s", error)

        if started_from_paused:
            # Everything drained above predates this activation. Wait for the next
            # transport batch so an old teleop action cannot enter a fresh world.
            motion_messages = ()

        newest_motion = motion_messages[-1] if motion_messages else None
        if self.args.pacing == "lockstep" and len(motion_messages) > 1:
            raise RuntimeError("lockstep requires waiting for each action acknowledgement")
        if newest_motion is not None and self.control.physics_active:
            self.motion = newest_motion
            self.control.accept_motion(time.monotonic())
            self._pending_action = env.runtime.task.robot.external_to_runtime_qpos(
                newest_motion.action
            )
            self._pending_action_time = newest_motion.t
            if self._delay_rng is None:
                self._pending_delay_steps = 0
            else:
                lower, upper = self._delay_step_bounds
                self._pending_delay_steps = int(self._delay_rng.integers(lower, upper + 1))

        if self.control.task_evaluation_enabled and self.control.action_timed_out(
            time.monotonic(), self.args.action_timeout
        ):
            self.control.complete("action_timeout")
            self.terminal_publish_pending = True
            logger.warning(
                "episode stopped task_item=%d layout=%d steps=%d reason=%s",
                self.manager.task_item_index,
                self.manager.layout_index,
                self.control.evaluation_steps,
                self.control.stop_reason,
            )

        return routed, reset_applied

    def render_observation(self, routed, reset_applied):
        """Refresh requested images once per scene frame and reuse duplicate requests."""
        env = self.manager.env
        cache_valid = self.render_cache.matches(
            env.runtime,
            self.manager.scene_revision,
            self.observation.frame_id,
        )
        always_render_needed = self.args.image_mode == "always" and not cache_valid
        should_render = always_render_needed or (
            self.args.image_mode == "on-demand" and routed.render_requested
        )
        render_started = time.perf_counter() if should_render else None
        published_observation = self.observation
        if self.args.image_mode == "always" and cache_valid:
            published_observation = dataclasses.replace(
                self.observation,
                images=self.render_cache.images,
            )
        if should_render:
            if cache_valid:
                images = self.render_cache.images
                self.render_cache_hits += 1
            else:
                logger.debug("observation render enter frame=%d", self.observation.frame_id)
                images = env.runtime.refresh_render()
                logger.debug("observation render exit frame=%d", self.observation.frame_id)
                self.render_refresh_count += (
                    int(self.render_profile.get("accumulation_frames", 1))
                    if self.render_profile is not None and images
                    else int(bool(images))
                )
                self.render_cache.store(
                    env.runtime,
                    self.manager.scene_revision,
                    self.observation.frame_id,
                    images,
                )
            published_observation = dataclasses.replace(self.observation, images=images)
        if render_started is not None:
            render_duration = time.perf_counter() - render_started
            self.control.exclude_action_timeout_duration(render_duration)
            if render_duration >= 5.0:
                logger.warning(
                    "slow render cycle duration=%.3fs accumulation=%d frame_id=%d",
                    render_duration,
                    int(self.render_profile.get("accumulation_frames", 1))
                    if self.render_profile is not None
                    else 1,
                    published_observation.frame_id,
                )
        if reset_applied:
            self.observation = published_observation
            logger.info(
                "reset ready task_item=%d layout=%d frame_id=%d",
                self.manager.task_item_index,
                self.manager.layout_index,
                self.observation.frame_id,
            )
        self.render_count += int(should_render and bool(env.runtime.camera_names))
        return published_observation

    def publish_observation(self, published_observation, reset_applied, render_requested: bool):
        """Publish feedback, including an ACK only after its physical step finishes."""
        env = self.manager.env
        now = time.monotonic()
        if (
            self.args.pacing == "lockstep"
            and self.motion is None
            and not render_requested
            and not reset_applied
            and not self.terminal_publish_pending
            and now < self.next_observation_at
        ):
            return
        self.next_observation_at = now + env.runtime.control_dt
        if (
            self.control.physics_active
            or self.terminal_publish_pending
            or self.args.pacing == "lockstep"
        ):
            sim_state = env.runtime.read_sim_state()
            sim_state["scene_revision"] = self.manager.scene_revision
            sim_state["world_instance_id"] = self.manager.world_instance_id
            if self.args.pacing == "lockstep":
                sim_state["action_time"] = self.applied_action_time
                sim_state["execution_complete"] = self.control.state is SimulationState.COMPLETED
            try:
                self.observation_socket.send(
                    _wire_observation(
                        published_observation,
                        time.monotonic(),
                        env.runtime.task.robot,
                        sim_state,
                        self._state_noise_seed,
                        self._state_noise_joint_sigma_rad,
                        self._state_noise_gripper_sigma_normalized,
                    ).pack(),
                    flags=zmq.NOBLOCK,
                )
                if self.motion is not None or self.terminal_publish_pending:
                    logger.debug(
                        "observation queued frame=%d action_time=%s execution_complete=%s",
                        published_observation.frame_id, sim_state.get("action_time"),
                        sim_state.get("execution_complete"),
                    )
                self.terminal_publish_pending = False
            except zmq.Again:
                logger.warning(
                    "observation PUB would block frame=%d action_time=%s",
                    published_observation.frame_id, sim_state.get("action_time"),
                )
        if reset_applied:
            self.publish_control_status()

    def step(self) -> None:
        """Apply one command for one control interval and update episode accounting."""
        env = self.manager.env
        if self.args.pacing == "lockstep" and self.motion is None:
            return
        if self.control.physics_active:
            delayed_action = self._pending_action is not None
            intervals = 1 + (self._pending_delay_steps if delayed_action else 0)
            if self.args.max_control_steps > 0:
                intervals = min(intervals, self.args.max_control_steps - self.step_count)
            action_applied = False
            for interval in range(intervals):
                if delayed_action and interval == self._pending_delay_steps:
                    self.manager.qpos_action = self._pending_action
                    action_applied = True
                self.observation = env.runtime.step(
                    self.manager.qpos_action,
                    render_observation=False,
                    evaluate_task=self.control.task_evaluation_enabled,
                )
                self.step_count += 1
                self.control.note_physics_step()
                terminal_reason = None
                if self.control.task_evaluation_enabled:
                    terminal_reason = self.control.task_terminal_reason(
                        self.observation.success,
                        self.control.evaluation_steps,
                        self.manager.max_episode_steps,
                    )
                if terminal_reason is not None:
                    self.control.complete(terminal_reason)
                    self.terminal_publish_pending = True
                    break
            if delayed_action and action_applied and self.args.pacing == "lockstep":
                self.applied_action_time = self._pending_action_time
            self._pending_action = None
            self._pending_action_time = None
            self._pending_delay_steps = 0
            if not self.control.physics_active:
                logger.info(
                    "episode stopped task_item=%d layout=%d steps=%d reason=%s",
                    self.manager.task_item_index,
                    self.manager.layout_index,
                    self.control.evaluation_steps,
                    self.control.stop_reason,
                )

    def run(self, simulation_app) -> None:
        """Advance lockstep commands before publishing their acknowledgement."""
        self.publish_control_status()
        while simulation_app.is_running() and (
            self.args.max_control_steps <= 0 or self.step_count < self.args.max_control_steps
        ):
            started = time.perf_counter()
            routed, reset_applied = self.receive()
            if self.control.state is SimulationState.PAUSED:
                self.publish_control_status()
                time.sleep(0.01)
                continue
            if self.args.pacing == "lockstep":
                self.step()
            published_observation = self.render_observation(routed, reset_applied)
            self.publish_observation(published_observation, reset_applied, routed.render_requested)
            if self.args.pacing != "lockstep":
                self.step()
            if not self.terminal_publish_pending:
                self.publish_control_status()
            if self.args.pacing == "lockstep":
                if self.motion is None:
                    time.sleep(0.001)
            elif self.args.pacing == "realtime" or not self.control.running:
                remaining = self.manager.env.runtime.control_dt - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)

    def close(self) -> None:
        logger.info(
            "node stopped steps=%d rendered_observations=%d render_cache_hits=%d "
            "render_refreshes=%d",
            self.step_count,
            self.render_count,
            self.render_cache_hits,
            self.render_refresh_count,
        )
        self.observation_socket.close(linger=0)
        self.action_socket.close(linger=0)
        self.manager.close()
        if self.control_server is not None:
            self.control_server.close()


class WorldRequests:
    """Apply synchronous world commands on the simulator thread."""

    def __init__(self) -> None:
        self._requests: queue.SimpleQueue[tuple[str, dict[str, object], Future]] = (
            queue.SimpleQueue()
        )

    def submit(self, action: str, payload: dict[str, object]) -> dict[str, object]:
        future = Future()
        self._requests.put((action, payload, future))
        try:
            return future.result(timeout=30.0)
        except TimeoutError:
            future.cancel()
            raise

    def apply(self, handler: Callable[[str, dict[str, object]], dict[str, object]]) -> None:
        """Run queued commands in FIFO order on the simulator main thread."""
        while True:
            try:
                action, payload, future = self._requests.get_nowait()
            except queue.Empty:
                return
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = handler(action, payload)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                future.set_exception(error)
            else:
                future.set_result(result)


class ControlServer:
    """Loopback SIM control plane with main-thread request application."""

    def __init__(
        self,
        port: int,
        heartbeat_timeout_s: float = 15.0,
        world_timeout_s: float = 60.0,
    ) -> None:
        self._actions: queue.SimpleQueue[tuple[str, dict[str, object]]] = queue.SimpleQueue()
        self._status: dict[str, object] = {"ready": False, "state": "starting"}
        self._status_lock = threading.Lock()
        self._heartbeat_at = time.monotonic()
        self._phase = "starting"
        self._phase_at = self._heartbeat_at
        self._heartbeat_timeout_s = heartbeat_timeout_s
        self._world_timeout_s = world_timeout_s
        self.world_requests = WorldRequests()
        worlds = self.world_requests
        actions = self._actions
        status = self._status
        status_lock = self._status_lock
        status_snapshot = self.status_snapshot

        def response(handler: BaseHTTPRequestHandler, code: int, value: dict[str, object]) -> None:
            body = (json.dumps(value, sort_keys=True) + "\n").encode()
            handler.send_response(code)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
                if self.path == "/api/health":
                    snapshot = status_snapshot()
                    healthy = snapshot["healthy"]
                    response(self, 200 if healthy else 503, {
                        "ok": healthy,
                        "ready": bool(snapshot.get("ready")),
                        "phase": snapshot["phase"],
                        "heartbeat_age_s": snapshot["heartbeat_age_s"],
                    })
                    return
                if self.path in {"/api/status", "/api/result"}:
                    snapshot = status_snapshot()
                    if self.path == "/api/result":
                        response(self, 200, {"ok": True, "result": snapshot.get("result")})
                    else:
                        response(self, 200, {"ok": True, "data": snapshot})
                    return
                if self.path != "/api/health":
                    self.send_error(404, "unknown control endpoint")
                return

            def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
                action = {
                    "/api/start": "start",
                    "/api/prepare": "prepare",
                    "/api/pause": "pause",
                    "/api/reset": "reset",
                    "/api/next": "next",
                }.get(self.path)
                if action is None:
                    self.send_error(404, "unknown control endpoint")
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length) or b"{}")
                except (ValueError, json.JSONDecodeError) as exc:
                    response(self, 400, {"ok": False, "error": f"invalid JSON body: {exc}"})
                    return
                if not isinstance(payload, dict):
                    response(self, 400, {"ok": False, "error": "request body must be an object"})
                    return
                if action in {"prepare", "pause"}:
                    try:
                        result = worlds.submit(action, payload)
                    except TimeoutError:
                        response(
                            self, 504, {"ok": False, "error": "SIM world request timed out"}
                        )
                    except (SceneRebuildRequired, RecordingActiveError) as error:
                        response(self, 409, {
                            "ok": False,
                            "error": str(error),
                            "error_code": (
                                "scene_rebuild_required"
                                if isinstance(error, SceneRebuildRequired)
                                else "recording_active"
                            ),
                        })
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                        response(self, 409, {"ok": False, "error": str(error)})
                    else:
                        response(self, 200, {"ok": True, "data": result})
                    return
                actions.put((action, payload))
                with status_lock:
                    if action in {"reset", "next"}:
                        status["state"] = "loading"
                response(self, 202, {"ok": True, "queued": True, "command": action})

            def log_message(self, _format: str, *_args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="eva-control-api",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()
        logger.info(
            "control API ready at "
            "http://127.0.0.1:%d/api/{start,prepare,pause,reset,next,status,result}",
            self._server.server_port,
        )

    def update_status(self, snapshot: dict[str, object]) -> None:
        """Publish a JSON-safe main-thread status snapshot to control clients."""
        with self._status_lock:
            self._status.clear()
            self._status.update(snapshot)
            now = time.monotonic()
            phase = str(snapshot["state"])
            if self._phase != phase:
                self._phase_at = now
            self._phase = phase
            self._heartbeat_at = now

    def set_phase(self, phase: str) -> None:
        """Report progress from the simulator thread before a potentially blocking step."""
        with self._status_lock:
            self._phase = phase
            self._phase_at = self._heartbeat_at = time.monotonic()

    def status_snapshot(self) -> dict[str, object]:
        """Read status without advancing physics or refreshing the main-thread heartbeat."""
        with self._status_lock:
            snapshot = dict(self._status)
            phase = self._phase
            now = time.monotonic()
            age = now - self._heartbeat_at
            elapsed = now - self._phase_at
        loading = phase in {"starting", "resetting", "closing", "building", "visualizing"}
        timeout = self._world_timeout_s if loading else self._heartbeat_timeout_s
        snapshot.update(
            phase=phase,
            phase_elapsed_s=elapsed,
            heartbeat_age_s=age,
            healthy=age < timeout,
        )
        if loading:
            snapshot["state"] = "loading"
        if loading or age >= timeout:
            snapshot["ready"] = False
        return snapshot

    def apply_requests(self, manager: SceneManager) -> None:
        while True:
            try:
                action, payload = self._actions.get_nowait()
            except queue.Empty:
                return
            if action == "next":
                manager.request_next()
            elif action == "reset":
                manager.request_reset(
                    task_item_index=payload.get("task_item_index"),
                    layout_index=payload.get("layout_index"),
                )
            else:
                manager.request_start()

    def apply_world_requests(
        self, handler: Callable[[str, dict[str, object]], dict[str, object]]
    ) -> None:
        """Apply prepare and pause requests without touching PhysX off-thread."""
        self.world_requests.apply(handler)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


class SceneManager:
    """Own the gym env lifecycle and scene/layout switching.

    Compatible rigid scenes reset in place; other task/layout switches rebuild PhysX.
    An attached collection viewer only publishes requests consumed by the main loop.

    Args:
        scene_ids: Registered gym ids in task order.
        scenes: Task scene definitions in the same order.
        task_item_indices: Original catalog indices for a filtered evaluation group.
        task_item_index: Initial ordered task item index.
        layout_index: Initial layout ordinal within the prompt.
        split: Config split containing the task items.
        max_episode_steps_override: CLI step limit for all tasks, or None for YAML limits.
        termination_policy: Execution policy controlling task-based termination.
    """

    def __init__(
        self,
        scene_ids: tuple[str, ...],
        scenes: tuple[Scene, ...],
        task_item_index: int = 0,
        layout_index: int = 0,
        split: str = "collect",
        max_episode_steps_override: int | None = None,
        termination_policy: str = "task",
        task_item_indices: tuple[int, ...] | None = None,
    ) -> None:
        indices = tuple(range(len(scene_ids))) if task_item_indices is None else task_item_indices
        self.scene_ids = dict(zip(indices, scene_ids, strict=True))
        self.scenes = dict(zip(indices, scenes, strict=True))
        if task_item_index not in self.scenes:
            raise ValueError(f"start task item index {task_item_index} is outside the selected tasks")
        self._next_task = dict(zip(indices, indices[1:] + indices[:1], strict=True))
        self.split = split
        self.max_episode_steps_override = max_episode_steps_override
        self.termination_policy = termination_policy
        self.task_item_index = task_item_index
        self.layout_index = layout_index
        self.scene_revision = 0
        self.process_instance_id = uuid4().hex
        self.pending: tuple[int, int] | None = None
        self.start_requested = False
        layout_count = len(self.scenes[task_item_index].layouts)
        if not 0 <= layout_index < layout_count:
            raise ValueError(
                f"start layout index {layout_index} must fit configured count {layout_count}"
            )
        self.env: EvaSimEnv = gym.make(
            self.scene_ids[task_item_index], layout_index=layout_index
        ).unwrapped
        self.metadata = self._runtime_metadata()
        self.qpos_action = self.env.runtime.read_qpos()
        self.collection_reset_requested = False

    def _advanced(self) -> tuple[int, int]:
        """Return the task item and layout after Next.

        Cycle through the configured layout variants, then advance to the next scene.
        """
        count = len(self.scenes[self.task_item_index].layouts)
        if self.layout_index + 1 < count:
            layout_index = self.layout_index + 1
            return self.task_item_index, layout_index
        return self._next_task[self.task_item_index], 0

    def request_next(self) -> None:
        """Queue the next layout or scene on the simulator main thread."""
        self.pending = self._advanced()
        self.start_requested = False

    def request_reset(
        self,
        task_item_index: object = None,
        layout_index: object = None,
    ) -> None:
        """Queue a reset of the current or explicitly selected world."""
        selected_task_item = (
            self.task_item_index if task_item_index is None else int(task_item_index)
        )
        selected_layout = self.layout_index if layout_index is None else int(layout_index)
        if selected_task_item not in self.scene_ids:
            raise ValueError(f"task_item_index {selected_task_item} is outside the selected tasks")
        layout_count = len(self.scenes[selected_task_item].layouts)
        if not 0 <= selected_layout < layout_count:
            raise ValueError(
                f"layout_index {selected_layout} is outside [0, {layout_count}) for task item "
                f"{selected_task_item}"
            )
        self.pending = (selected_task_item, selected_layout)
        self.start_requested = False

    def request_start(self) -> None:
        """Queue an explicit transition from READY to RUNNING."""
        self.start_requested = True

    def consume_start(self) -> bool:
        """Consume one queued start request on the simulator main thread."""
        requested = self.start_requested
        self.start_requested = False
        return requested

    @property
    def max_episode_steps(self) -> int:
        """Return the current task limit after applying the CLI override."""
        if self.max_episode_steps_override is not None:
            return self.max_episode_steps_override
        return self.scenes[self.task_item_index].max_episode_steps

    @property
    def world_instance_id(self) -> str:
        """Return a process-unique identifier for the current initialized episode."""
        return f"{self.process_instance_id}:{self.scene_revision}"

    def _runtime_metadata(self) -> dict[str, object]:
        metadata = self.env.runtime.metadata(
            split=self.split,
            task_item_index=self.task_item_index,
            layout_index=self.layout_index,
        )
        metadata["evaluation"] = {
            "max_episode_steps": self.max_episode_steps,
            "termination_policy": self.termination_policy,
        }
        return metadata

    def apply_pending(
        self,
        *,
        allow_rebuild: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> bool:
        """Reset a queued scene, rebuilding only when its physical setup changes."""
        if self.pending is None:
            return False
        task_item_index, layout_index = self.pending
        self.pending = None
        started = time.perf_counter()
        if on_progress is not None:
            on_progress("resetting")
        reused = self.env.reset_scene(
            self.scenes[task_item_index], task_item_index, layout_index
        )
        if not reused:
            if not allow_rebuild:
                raise SceneRebuildRequired("scene requires a fresh simulator worker")
            if on_progress is not None:
                on_progress("closing")
            self.env.close()
            if on_progress is not None:
                on_progress("building")
            self.env = gym.make(
                self.scene_ids[task_item_index], layout_index=layout_index
            ).unwrapped
        self.task_item_index = task_item_index
        self.layout_index = layout_index
        self.metadata = self._runtime_metadata()
        self.scene_revision += 1
        self.collection_reset_requested = False
        self.qpos_action = self.env.runtime.read_qpos()
        logger.info(
            "scene ready mode=%s task_item=%s layout=%d max_episode_steps=%d seconds=%.3f",
            "reset" if reused else "rebuild",
            self.scene_ids[task_item_index],
            layout_index,
            self.max_episode_steps,
            time.perf_counter() - started,
        )
        return True

    def close(self) -> None:
        """Close the collection viewer and current simulation environment."""
        self.env.close()
