"""Run evaluation episodes inside a GPU worker process."""

import asyncio
import base64
import json
import os
import secrets
import socket
import time
import traceback
from contextlib import ExitStack, closing, redirect_stderr, redirect_stdout
from copy import copy
from dataclasses import replace
from io import BytesIO
from math import ceil

import msgpack
import newton
import numpy as np
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from bench.core.verify import GraphScore, record_score_inputs, task_graph
from sim import CommandType, Env
from sim.render.rtx import EVALUATION_RESOLUTION
from sim.utils import SETTLE_SECONDS, get
from sim.utils.tools import PLANAR_BASE_ACTION, InvalidToolCall, RobotTools, ToolCameras, failure_schema
from sim.utils.tools import obj as object_schema
from tools.agent.core.error import TrialError, error_boundary
from tools.agent.core.trajectory import tool_observation
from tools.eval.agent.solver_replay import SolverReplay
from tools.eval.record.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointError,
    find_resumable_attempt,
    load_checkpoint,
    read_agent_session_state,
    save_checkpoint,
)
from tools.eval.record.recording import EvaluationRecorder, state_layout
from tools.eval.rubrics import RubricSource, RubricStream
from tools.eval.run.error import PROVIDER_INTERRUPTS, policy_for, stop_error_type, worker_exception
from tools.eval.run.policy_protocol import packb
from tools.eval.run.runtime import (
    PLAN_ENHANCE,
    PLAN_ENHANCE_DEPTH,
    POLICY_ACTIVITY,
    POLICY_PROTOCOL,
    Attempt,
    write_json,
)
from tools.eval.run.seed import configure_simulation_seed
from tools.eval.run.task_config import EvaluationTasks

DEFAULT_RENDER_PROFILE = "isaaclab-quality-repeatable"
MINIMAL_TOOLS = ("move", "solve_ik", "forward_kinematics", "get_observation", "done")


class MinimalRobotTools(RobotTools):
    """Offer kinematics queries and execution of joint targets in an evaluation session."""

    def allowed_tools(self):
        return MINIMAL_TOOLS

    def specs(self):
        tools = {tool.name: tool for tool in super().specs() if tool.name in self.allowed_tools()}
        move = tools["move"]
        actions = dict(move.inputSchema["properties"]["actions"])
        actions["description"] = actions["description"].replace(
            " Actions returned by plan can be passed unchanged.", ""
        )
        move.inputSchema = object_schema({"actions": actions}, ("actions",))
        move.description = (
            f"Execute one or more rows of exactly {len(self.hold)} finite action values each. "
            "Use [0, 1] for any gripper columns. Return the observation. "
            "Each accepted call uses one move. Use solve_ik to obtain arm joint positions."
        )
        if self.planar:
            move.description += (
                " Base columns are " + PLANAR_BASE_ACTION + " Tracking and braking may take extra frames."
            )
        fk_positions = tools["forward_kinematics"].inputSchema["properties"]["joint_positions"]
        fk_positions["description"] = "Rows of arm joint positions in action order, as returned by solve_ik."
        return list(tools.values())

    def request(self, name, arguments):
        if name == "move" and set(arguments) != {"actions"}:
            raise InvalidToolCall("move requires actions")
        return super().request(name, arguments)


class RecordingState:
    """Native coordinates used by the Parquet recorder."""

    def __init__(self, env, has_graph, *, resumed=False):
        self.env = env
        self.has_graph = has_graph
        self.control_dt = 1 / env.task.control_hz
        self.camera_names = tuple(c.name for c in env.task.image_sensors)
        self.articulations = None
        if resumed:
            # The restored graph already holds the score and stop state for this frame.
            self.initial_stop = None
            return
        initial_term = GraphScore(env.task, env.term.scoring)
        initial_term.reset(env)
        # Sample frame zero separately to leave live check history untouched.
        initial_term.update(env)
        self.initial_result = frame_zero_result(initial_term)
        self.initial_stop = self.stop_reason(initial_term)

    @property
    def frame_id(self):
        return self.env.physics.frame

    def read_evaluation_state(self, snapshot=None):
        snapshot = snapshot or {}
        env = self.env
        physics = env.physics
        if self.articulations is None:
            model = physics.model
            kinds = model.joint_type.numpy()
            self.articulations = {
                owner: tuple(
                    (model.joint_label[joint].rsplit("/", 1)[-1], int(physics.q_start[joint]))
                    for joint in joints
                    if kinds[joint] in (newton.JointType.PRISMATIC, newton.JointType.REVOLUTE)
                )
                for owner, _, joints, _ in physics.objects
                if joints
            }
        host_state = physics.host_state
        body_q, _, joint_q, joint_qd, _ = host_state
        qpos = physics.read_qpos(host_state=host_state)
        applied = physics.applied_qpos.tolist()
        if len(physics.drive_dofs):
            wheel_targets = snapshot.get("joint_target_qd")
            if wheel_targets is None:
                wheel_targets = physics.control.joint_target_qd.numpy()
            applied.extend(wheel_targets[physics.drive_dofs].tolist())
        objects = {}
        for obj in env.task.all_objects:
            if obj.kind == "deformable":
                positions = snapshot.get("particle_q")
                if positions is None:
                    positions = physics.cloth(obj.name)[0].numpy()
                else:
                    positions = positions[get(physics.cloths, obj.name)[0]]
                centroid = positions.mean(axis=0)
                objects[obj.name] = dict(position=centroid.tolist(), position_kind="centroid")
                continue
            bodies = env.bodies(obj.name)
            pose = body_q[bodies[0]] if bodies else obj.pose
            item = dict(position=[float(x) for x in pose[:3]], quaternion_xyzw=[float(x) for x in pose[3:]])
            if obj.kind == "articulation":
                item["joint_positions"] = {
                    name: float(joint_q[index]) for name, index in self.articulations.get(obj.name, ())
                }
                item["joint_positions"].update(obj.locked_joint_positions)
            objects[obj.name] = item
        parts = {}
        offset = 0
        for part in env.task.robot.parts:
            bind = env.binding(part.name)
            count = part.action_dim
            parts[part.name] = dict(
                qpos=qpos[offset : offset + count].tolist(),
                joint_q=joint_q[list(bind.coordinates)].tolist(),
                joint_qd=joint_qd[list(bind.dofs)].tolist(),
                kind=part.kind,
            )
            offset += count
        return dict(
            frame_id=self.frame_id,
            sim_time=physics.sim_time,
            objects=objects,
            qpos=qpos.tolist(),
            robot_parts=parts,
            applied_action=applied,
            base_pose=physics.base_pose(body_q).tolist(),
            arms={
                p.name: dict(
                    eef_link=p.eef,
                    eef_pose_w=env.eef_pose(p.name).tolist(),
                    eef_linear_velocity_w=env.eef_velocity(p.name)[:3].tolist(),
                    eef_angular_velocity_w=env.eef_velocity(p.name)[3:].tolist(),
                )
                for p in env.task.robot.parts
                if p.kind == "arm"
            },
        )

    def task_result(self):
        return episode_term(self.env.term) if self.frame_id else self.initial_result

    @staticmethod
    def stop_reason(term):
        if term.goals_settled():
            return "success"
        return "failure" if term.failed else None


def worker(channel, args, policy, source):
    configure_simulation_seed(args.simulation_seed)
    with ExitStack() as resources:
        env = tasks = None

        def environment(task):
            nonlocal env
            if env is None:
                env = resources.enter_context(
                    closing(
                        Env(
                            obs_exclude=("privileged",),
                            device="cuda:0",
                            seed=args.simulation_seed,
                            render=False,
                            visuals=bool(task.robot.source and task.robot.visual_usd),
                        )
                    )
                )
            return env

        while True:
            try:
                trial = channel.recv()
            except EOFError:
                return
            try:
                with error_boundary("configuration"):
                    if tasks is None:
                        tasks = EvaluationTasks(args.task, args.split)
                        if (
                            source.tree != args.scoring_tree
                            or RubricSource.read(args.sim_root).tree != source.tree
                        ):
                            raise ValueError("Scoring source changed since planning")
                    task, delay = tasks.resolve(trial)
                    item = tasks.items[tasks.item_index(trial)]
                    record = args.task_records[trial["task_item_index"]]
                    for key in ("config_sha256", "rubrics_sha256"):
                        if item[key] != record[key]:
                            raise ValueError(f"{key} changed since planning for {task.id}")
                result = evaluate_episode(
                    environment,
                    task,
                    delay,
                    trial,
                    args,
                    policy,
                    channel.send,
                    tasks,
                    source.with_authored(
                        tasks.authored_for(trial),
                        os.path.relpath(task.scoring_path, args.sim_root) if task.scoring_path else None,
                    ),
                )
                channel.send(result)
            except Exception as exc:
                traceback.print_exc()
                failure = worker_exception(exc)
                channel.send((failure.error_type, str(failure)))
                return


def _resume_episode(environment, task, conditions, args, trial, source):
    path = checkpoint = env = obs = None
    if args.resume and args.harness != "replay":
        candidate = find_resumable_attempt(args.output, trial["episode_index"])
        if candidate is not None:
            path, _pointer = candidate
            try:
                previous = json.loads((path / "attempt.json").read_bytes())
                if not source.matches(previous.get("rubrics_version") or {}):
                    raise CheckpointError("Scoring tree or task rubric changed since checkpoint")
                checkpoint = load_checkpoint(path)
                _validate_checkpoint(checkpoint, trial, source)
            except CheckpointError as exc:
                print(
                    f"[eval] warning: invalid checkpoint for episode {trial['episode_index']} "
                    f"({path}): {exc}; falling back to frame-0 restart",
                    flush=True,
                )
                path = checkpoint = None
    if checkpoint is None:
        return path, checkpoint, env, obs
    try:
        env = environment(task)
        env.reset_scene(task, render=False, scoring=GraphScore(task, conditions))
        if checkpoint["meta"].get("state_layout") != state_layout(env.physics):
            raise CheckpointError("Checkpoint state_layout mismatch")
        env.restore_checkpoint(checkpoint["env"])
        if env.physics.frame != checkpoint["meta"]["frame"]:
            raise CheckpointError("Restored physics frame differs from checkpoint")
        obs = env.observe(render=False)
    except Exception as exc:
        print(
            f"[eval] warning: failed to restore checkpoint for episode {trial['episode_index']} "
            f"({path}): {exc}; falling back to frame-0 restart",
            flush=True,
        )
        path = checkpoint = env = obs = None
    return path, checkpoint, env, obs


def _prepare_attempt(
    checkpoint, path, args, trial, task, config_path, config_source, reference_source, graph, source, tasks
):
    with error_boundary("recording_error"):
        if checkpoint is not None:
            return Attempt.resume(
                path, args.output, trial, args, task, config_path, config_source, reference_source, checkpoint
            )
        attempt = Attempt(args.output, trial, args, task, config_path, config_source, reference_source)
        attempt.header["rubrics_version"] = graph["rubrics_version"] = source.archive(attempt)
        write_json(attempt.path / "task_graph.json", graph)
        attempt.store_task_package(tasks.capture_package(trial, args.output))
        return attempt


def evaluate_episode(environment, task, delay, trial, args, policy, heartbeat, tasks, source):
    with error_boundary("configuration"):
        reference_path = task.reference_image
        reference_source = reference_path.read_bytes() if reference_path is not None else None
        task = configured_task(task, trial, args.render_profile)
    layouts = {
        kind.value: kind.layout(task.robot)
        for kind in CommandType
        if task.robot.mobile_control or not kind.mobile
    }
    metadata = dict(
        trial=trial, command_layouts=layouts, control_hz=task.control_hz, max_sim_steps=trial["max_sim_steps"]
    )
    conditions = tasks.scoring(task)
    graph = task_graph(task, conditions)
    has_graph = bool(graph["nodes"])
    if args.overflow_indices is not None:
        start, stride = args.overflow_indices
        metadata["overflow_indices"] = (start + trial["episode_index"], stride, trial["max_sim_steps"])
    recorder = EvaluationRecorder()
    with error_boundary("recording_error"):
        config_path, config_source = tasks.configuration(trial)
    resume_attempt_path, resume_checkpoint, env, obs = _resume_episode(
        environment, task, conditions, args, trial, source
    )
    attempt = _prepare_attempt(
        resume_checkpoint,
        resume_attempt_path,
        args,
        trial,
        task,
        config_path,
        config_source,
        reference_source,
        graph,
        source,
        tasks,
    )
    scoring = RubricStream(attempt)
    log_mode = "a" if resume_checkpoint is not None else "w"
    with (
        (attempt.path / "eval.log").open(log_mode, buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        if resume_checkpoint is not None:
            print(
                f"[eval] RESUME {trial['trial_id']} {trial['task_item_id']} "
                f"frame={resume_checkpoint['meta']['frame']} worker={os.getpid()}"
            )
        else:
            print(f"[eval] {trial['trial_id']} {trial['task_item_id']} worker={os.getpid()}")
        print(f"[eval] rubrics={source.version()['id']} path={source.authored_path}")
        heartbeat(attempt.path)
        state = None
        try:
            attempt.header["evaluation"]["settle_s"] = SETTLE_SECONDS
            if resume_checkpoint is not None:
                _record_physics(attempt, env.physics)
                state = RecordingState(env, has_graph, resumed=True)
                record(
                    recorder.resume,
                    state,
                    str(args.output),
                    trial["episode_index"],
                    trial["task_index"],
                    trial["global_index_start"],
                    checkpoint=resume_checkpoint,
                    metadata=metadata,
                    typed_commands=True,
                    global_index_stride=trial.get("global_index_stride", 1),
                    attempt=attempt,
                    scoring=scoring,
                )
            else:
                env = environment(task)
                token = record_score_inputs.set(scoring)
                try:
                    obs = env.reset_scene(task, render=False, scoring=GraphScore(task, conditions))
                    _record_physics(attempt, env.physics)
                    state = RecordingState(env, has_graph)
                finally:
                    record_score_inputs.reset(token)
                record(
                    recorder.start,
                    state,
                    str(args.output),
                    trial["episode_index"],
                    trial["task_index"],
                    trial["global_index_start"],
                    metadata=metadata,
                    typed_commands=True,
                    global_index_stride=trial.get("global_index_stride", 1),
                    attempt=attempt,
                    scoring=scoring,
                )
            with closing(ToolCameras(env, args.simulation_seed)) as cameras:
                result = serve_episode(
                    policy,
                    env,
                    obs,
                    recorder,
                    state,
                    args,
                    trial,
                    heartbeat,
                    delay,
                    reference_source,
                    cameras,
                    attempt,
                    scoring,
                    resume_checkpoint=resume_checkpoint,
                )
            term = result["result"]["task_result"]
            recording = record(recorder.finish, complete=True, final_result=term)
            if has_graph and not state.frame_id:
                # Preserve the ledger result when no trajectory row was recorded.
                recording["data_path"] = None
            result["recording"] = recording
            result["rubrics_version"] = attempt.header["rubrics_version"]
            reason = result["result"]["stop_reason"]
            print(f"[eval] stop={reason} frames={state.frame_id}")
            record(
                attempt.finish,
                reason,
                term,
                state.frame_id,
                complete=True,
                error_type=result["error_type"],
                error=result["error"],
            )
            result["result"].update(attempt.metrics)
            return result
        except Exception as error:
            traceback.print_exc()
            failure = worker_exception(error)
            try:
                record(recorder.finish, complete=False)
            finally:
                record(
                    attempt.finish,
                    failure.error_type,
                    None,
                    state.frame_id if state is not None else 0,
                    complete=False,
                    error_type=failure.error_type,
                    error=str(failure),
                )
            raise


def record(operation, *args, **kwargs):
    with error_boundary("recording_error"):
        return operation(*args, **kwargs)


def _episode_transitions(episode, scoring, cameras, replaying):
    state = episode.state
    env, recorder, attempt = state.env, episode.recorder, episode.attempt

    def step(previous, command, *, settling=False, final=False, confirming=False):
        frame = state.frame_id
        started = time.perf_counter()
        token = record_score_inputs.set(scoring)
        try:
            current, _, _, truncated, info = env.step(command, render=False)
        finally:
            record_score_inputs.reset(token)
        episode.info = info
        info["first_success_step"] = env.term.first_success_step
        reason = None
        if state.has_graph and final:
            result = episode_term(env.term, final=True)
            if confirming:
                if result["success"]:
                    reason = "success"
                elif result["failed"]:
                    reason = "failure"
                elif truncated:
                    reason = "max_sim_steps"
                elif episode.tools.inference_steps_used >= episode.tools.max_inference_steps:
                    reason = "max_inference_steps"
            if not confirming or reason:
                info.update(result)
        if not settling and not replaying:
            reason = state.stop_reason(env.term)
            if reason is None and truncated:
                reason = "max_sim_steps"
        record(recorder.record_step, state, previous.qpos, frame, info, command, settling=settling)
        elapsed = time.perf_counter() - started
        scoring.step_s += elapsed
        scoring.max_step_s = max(scoring.max_step_s, elapsed)
        scored_frame = replaying and (
            any(check["step"] == state.frame_id for check in info["checks"])
            or any(norm["violated_step"] == state.frame_id for norm in info["norms"])
        )
        if recorder.video_due(state.frame_id, boundary=bool(reason) or final or scored_frame):
            record(recorder.record_images, dict(cameras.render(current).images), state.frame_id)
        episode.heartbeat(state.frame_id)
        return current, reason

    def advance(previous, command, lag):
        for i in range(lag + 1):
            applied = command if i == lag else None
            previous, reason = step(previous, applied)
            if reason:
                return previous, reason, applied is not None
        return previous, None, True

    def settle(previous, *, confirming=True):
        start_frame = state.frame_id
        before = bool(episode.info["success"])
        steps = ceil(SETTLE_SECONDS * env.task.control_hz)
        if recorder.video_due(start_frame, boundary=True):
            record(recorder.record_images, dict(cameras.render(previous).images), start_frame)
        command = episode.tools.settle_command()
        for i in range(steps):
            previous, reason = step(
                previous, command, settling=True, final=i + 1 == steps, confirming=confirming
            )
            command = None
        if confirming and reason is None:
            attempt.metrics.setdefault("settle_retry_frames", []).append(start_frame)
            print(f"[eval] settle retry frames={start_frame}-{state.frame_id}", flush=True)
        else:
            episode.settled = True
            record(recorder.start_settle, start_frame, steps)
            attempt.metrics["success_before_settle"] = before
        return previous, reason

    return advance, settle


def serve_episode(
    policy,
    env,
    obs,
    recorder,
    state,
    args,
    trial,
    heartbeat,
    delay,
    reference_image,
    cameras,
    attempt,
    scoring,
    *,
    resume_checkpoint=None,
):
    task = env.task
    replaying = args.harness == "replay"
    episode = ToolEpisode(recorder, state, attempt, heartbeat, replaying=replaying)
    advance, settle = _episode_transitions(episode, scoring, cameras, replaying)
    if replaying:
        tool_class = SolverReplay
    else:
        tool_class = MinimalRobotTools if args.robot_tools == "minimal" else RobotTools
    tools = tool_class(
        env,
        obs,
        trial["max_inference_steps"],
        advance,
        cameras=cameras,
        depth=trial["depth"] and bool(task.robot.cameras),
        delay=None if replaying else delay,
        plan_obstacles=not replaying and args.robot_tools in (PLAN_ENHANCE, PLAN_ENHANCE_DEPTH),
        on_success=None if replaying else settle,
        on_admit=episode.admit,
        on_timing=episode.timing,
    )
    episode.tools = tools
    if not replaying:
        if args.protocol != POLICY_PROTOCOL:
            tools.for_agents()
        tools.reason = state.initial_stop
    if resume_checkpoint is not None:
        _restore_tools_state(tools, episode, resume_checkpoint, attempt.path)
    record(recorder.record_delay_rng, tools.delay_rng)
    record(recorder.record_images, dict(tools.obs.images), state.frame_id)
    if not replaying and tools.reason == "success":
        if tools.warmup is not None:
            tools.warmup.result()
        current, tools.reason = settle(tools.obs)
        tools.obs = cameras.render(current)
    start = dict(
        protocol=args.protocol,
        type="start",
        trial_id=trial["trial_id"],
        task=env.task.prompt,
        robot_description=tools.card(),
        robot_tools="replay" if replaying else args.robot_tools,
        observation=tools.observation(),
        finished=bool(tools.reason),
        stop_reason=tools.reason,
    )
    if reference_image:
        start["reference_image"] = reference_image
    if args.protocol == POLICY_PROTOCOL:
        start["tools"] = [
            dict(type="function", name=tool.name, description=tool.description, parameters=tool.inputSchema)
            for tool in tools.specs()
        ]
        start["goal_failure_schema"] = failure_schema()
    record(
        attempt.event,
        dict(
            event="resume" if resume_checkpoint is not None else "start",
            frame_index=state.frame_id,
            budgets=tools.status(),
            packet=record(attempt.packet, start, state.frame_id),
        ),
    )
    failure = None
    if args.protocol == POLICY_PROTOCOL:
        run_policy(policy, episode, start, args.timeout)
    else:
        # The Agent's MCP announcement omits the observation in the recorded start packet.
        if resume_checkpoint is None:
            tools.published_frame = None
        try:
            failure = asyncio.run(
                run_mcp_episode(
                    policy,
                    episode,
                    start,
                    args.timeout,
                    args.startup_timeout,
                    mcp_host=args.mcp_host,
                    resume_checkpoint=resume_checkpoint,
                )
            )
        finally:
            # Settling steps physics; the warm-up must not overlap it.
            if not replaying:
                tools.warmup.result()
    error_type = stop_error_type(tools.reason) or (failure.error_type if failure else None)
    heartbeat(state.frame_id)
    if not episode.settled:
        settle(tools.obs, confirming=False)
    return dict(
        status="completed",
        error_type=error_type,
        error=str(failure) if failure is not None else None,
        reward_valid=policy_for(error_type).reward_valid,
        result=dict(
            task_result=episode.info,
            stop_reason=tools.reason,
            first_success_step=episode.info["first_success_step"],
            inference_steps_used=tools.inference_steps_used,
            max_inference_steps=tools.max_inference_steps,
            sim_steps_used=state.frame_id,
            max_sim_steps=trial["max_sim_steps"],
            queries_used=tools.queries_used,
        ),
        inference_metrics=dict(total_s=attempt.metrics["agent_thinking_s"]),
    )


def episode_term(term, *, final=False):
    result = term.result(final=final)
    first_success_step = term.first_success_step
    if final and result["success"] and first_success_step is None:
        first_success_step = term.step
    return dict(result, failed=term.failed, first_success_step=first_success_step)


def frame_zero_result(term):
    result = episode_term(term)
    for check in result["checks"]:
        if check["step"] is not None:
            check["step"] = 0
    if result["first_success_step"] is not None:
        result["first_success_step"] = 0
    return result


def configured_task(task, trial, render_profile):
    cameras = task.robot.cameras
    if render_profile in ("isaaclab-quality", DEFAULT_RENDER_PROFILE):
        cameras = tuple(
            replace(cam, resolution=EVALUATION_RESOLUTION, blur=0.0, noise_std=0.0) for cam in cameras
        )
    # Historical frame-based trials lack tool settings.
    if "depth" in trial:
        cameras = tuple(replace(cam, depth=trial["depth"]) for cam in cameras)
    limit = trial["max_sim_steps"] or -1
    return replace(
        task,
        max_sim_steps=limit,
        robot=task.robot.replace(cameras=cameras),
        # A replay may use a copied package outside the installed benchmark suites.
        control_hz=trial.get("control_hz", task.control_hz),
        physics_hz=trial.get("physics_hz", task.physics_hz),
    )


class ToolEpisode:
    """Evaluation recording and watchdog hooks for a serial tool session."""

    def __init__(self, recorder, state, attempt, heartbeat, *, replaying=False):
        self.recorder, self.state, self.attempt, self.heartbeat = recorder, state, attempt, heartbeat
        self.info = state.task_result()
        self.settled = False
        self.tools = None
        self.last_reply = self.activity = time.monotonic()
        self.capture = 0
        self._last_checkpoint_frame = state.frame_id
        self._checkpoint_supported = not replaying

    def admit(self, charged):
        tools = self.tools
        self.heartbeat(self.state.frame_id)
        self.attempt.current.update(
            admitted=True,
            charged=charged,
            inference_steps_used=tools.inference_steps_used,
            queries_used=tools.queries_used,
        )
        record(self.attempt.checkpoint_request)

    def timing(self, field, elapsed):
        self.attempt.current[field] += elapsed

    def call(self, raw, name, arguments, *, protocol=None, policy_message=None, rejection=None, cameras=None):
        attempt, tools, state = self.attempt, self.tools, self.state
        frame = state.frame_id
        self.heartbeat(frame)
        record(attempt.begin_request, raw, frame, tools, self.last_reply, time.monotonic())
        current = attempt.current
        current.update(
            name=name,
            tool=name if name in tools.allowed_tools() else "invalid",
            request={"name": name, "arguments": arguments} if protocol is None else policy_message,
        )
        if rejection is None:
            packet = tools.call(name, arguments)
        else:
            packet = dict(
                type="result",
                name=name,
                source_observation=tools.id,
                status=tools.status(),
                finished=bool(tools.reason),
                stop_reason=tools.reason,
                ok=False,
                error=rejection,
            )
        if protocol is not None:
            packet = dict(protocol=protocol, **packet)
        if not current["admitted"]:
            current.update(admitted=False, rejection_reason=packet["error"], rejection_code="invalid_request")
        if current["charged"]:
            record(self.recorder.record_images, dict(tools.obs.images), state.frame_id)
        observation = tool_observation(packet) or {}
        current.update(
            sim_frame_after=state.frame_id,
            result=record(attempt.packet, packet, state.frame_id),
            observation_id=observation.get("source_observation"),
        )
        if current["admitted"]:
            current.update(raw_text=None, raw_messagepack=None)
        if current["charged"] and state.frame_id > frame:
            current.update(first_control_frame=frame + 1, last_control_frame=state.frame_id)
        if cameras is not None:
            self.write_camera_files(cameras, observation)
        record(attempt.checkpoint_request)
        return packet

    def write_camera_files(self, directory, observation):
        images = observation.get("images", ())
        depths = observation.get("depth_frames", {})
        if not images and not depths:
            return
        self.capture += 1
        for image in images:
            name = f"{self.capture:03d}_{image['camera']}.jpg"
            image["path"] = self._write_camera_file(directory, name, image.pop("jpeg"))
        for camera, data in depths.items():
            name = f"{self.capture:03d}_{camera}.depth.npz"
            depths[camera] = {"path": self._write_camera_file(directory, name, data)}

    @staticmethod
    def _write_camera_file(directory, name, data):
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        return f"cameras/{name}"

    def replied(self):
        self.last_reply = time.monotonic()
        current = self.attempt.current
        admitted = bool(current["admitted"])
        current.update(reply_at_unix_s=time.time(), interrupted=False)
        if admitted:
            self.activity = self.last_reply
        record(self.attempt.finish_request)
        if admitted and not self.tools.reason and self.state.frame_id > self._last_checkpoint_frame:
            self.save_checkpoint()

    def save_checkpoint(self):
        if not self._checkpoint_supported:
            return
        tools = self.tools
        env = tools.env
        if not hasattr(env, "checkpoint"):
            self._checkpoint_supported = False
            return
        # A failed optional snapshot must not invalidate an otherwise valid evaluation.
        # Recording errors are still fatal, so flush the required streams separately.
        record(self.recorder.flush_streams)
        try:
            self._write_checkpoint(tools, env)
        except NotImplementedError as exc:
            self._checkpoint_supported = False
            print(f"[eval] checkpoint skipped (unsupported scene): {exc}", flush=True)
        except Exception as exc:
            self._checkpoint_supported = False
            print(
                f"[eval] WARNING: checkpoint failed and disabled for episode: {type(exc).__name__}: {exc}",
                flush=True,
            )

    def _write_checkpoint(self, tools, env):
        env_state = env.checkpoint()
        frame = self.state.frame_id
        version = self.attempt.header["rubrics_version"]
        payload = {
            "meta": {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "frame": frame,
                "sim_time": float(env.physics.sim_time),
                "state_layout": state_layout(env.physics),
                "trial_id": self.attempt.header["trial"]["trial_id"],
                "scoring_tree": version["tree"],
                "authored_blob": version.get("authored_blob"),
            },
            "env": env_state,
            "tools": {
                "inference_steps_used": tools.inference_steps_used,
                "queries_used": tools.queries_used,
                "epoch": tools.epoch,
                "id": tools.id,
                "published_frame": tools.published_frame,
                "motion": tools.motion,
                "hold": tools.hold.copy(),
                "delay_rng": tools.delay_rng.bit_generator.state if tools.delay_rng is not None else None,
                "reason": tools.reason,
                "capture": self.capture,
            },
            "agent": read_agent_session_state(self.attempt.path),
            "recording": {
                "frame": frame,
                "steps": self.recorder.status["length"],
                "sequence": self.attempt.sequence,
                "metrics": self.attempt.metrics,
                "wall_s": time.monotonic() - self.attempt.started,
                "rubrics_frame": frame,
                "video_frame_indices": list(self.recorder.status.get("video_frame_indices", ())),
            },
        }
        save_checkpoint(self.attempt.path, frame, payload, keep=2)
        self._last_checkpoint_frame = frame

    def remaining(self, timeout):
        return None if timeout is None else max(0, self.activity + timeout - time.monotonic())


def policy_request(raw, source, names):
    message = name = arguments = rejection = None
    try:
        try:
            message = json.loads(raw) if isinstance(raw, str) else msgpack.unpackb(raw)
        except (ValueError, TypeError, msgpack.UnpackException) as error:
            raise InvalidToolCall("expected a JSON or MessagePack tool call") from error
        name = message.get("name") if isinstance(message, dict) else None
        if not isinstance(message, dict) or message.keys() - {"name", "arguments", "source_observation"}:
            raise InvalidToolCall("expected one tool call with name, arguments and source_observation")
        if not isinstance(name, str) or name not in names:
            raise InvalidToolCall("unknown tool")
        arguments = message.get("arguments", {})
        if not isinstance(arguments, dict):
            raise InvalidToolCall("arguments must be an object")
        required = name in ("move", "plan", "solve_ik") or "pixels" in arguments
        if (required or "source_observation" in message) and message.get("source_observation") != source:
            raise InvalidToolCall("missing or stale source_observation")
    except InvalidToolCall as error:
        rejection = str(error)
    return message, name, arguments, rejection


def run_policy(policy, episode, start, timeout):
    tools = episode.tools
    names = {tool["name"] for tool in start["tools"]}
    try:
        with connect(
            policy,
            open_timeout=timeout,
            close_timeout=2,
            proxy=None,
            compression=None,
            max_size=None,
        ) as ws:
            ws.send(packb(start))
            episode.heartbeat(episode.state.frame_id)
            episode.last_reply = episode.activity = time.monotonic()
            while not tools.reason:
                if episode.remaining(timeout) == 0:
                    raise TrialError("worker_timeout", "policy response timed out")
                episode.heartbeat(None)
                try:
                    raw = ws.recv(timeout=episode.remaining(timeout))
                except TimeoutError as error:
                    raise TrialError("worker_timeout", "policy response timed out") from error
                episode.heartbeat(episode.state.frame_id)
                if raw == POLICY_ACTIVITY:
                    episode.activity = time.monotonic()
                    continue
                message, name, arguments, rejection = policy_request(raw, tools.id, names)
                packet = episode.call(
                    raw,
                    name,
                    arguments,
                    policy_message=message,
                    protocol=POLICY_PROTOCOL,
                    rejection=rejection,
                )
                ws.send(packb(packet))
                episode.replied()
    except ConnectionClosed as error:
        raise TrialError("mcp_error", str(error)) from error


async def probe_robot_mcp(url, tools, *, headers=None):
    """Check the worker's live MCP transport before inviting the agent."""
    from tools.agent.core.agent import mcp_client  # noqa: PLC0415 (b) Only MCP workers need the client.

    async with mcp_client(url, timeout=30.0, headers=headers) as client:
        specs = (await client.list_tools()).tools
        names = sorted(t.name for t in specs)
        if names != sorted(tools.allowed_tools()) or any(
            not t.description or t.inputSchema.get("type") != "object" for t in specs
        ):
            raise TrialError("mcp_error", f"Unexpected robot tool definitions: {names}")
        cameras = tools.env.task.robot.cameras
        args = {"cameras": [cameras[0].name]} if cameras else {}
        result = await client.call_tool("get_observation", args)
        packet = json.loads(result.content[0].text)
        observation = tool_observation(packet)
        if (
            result.isError
            or not packet.get("ok")
            or not observation
            or (
                observation.get("source_observation") != tools.id
                or observation.get("status") != tools.status()
                or len(observation["hold_action"]) != len(tools.hold)
                or not observation["robot_state"]
            )
        ):
            raise TrialError("mcp_error", "Invalid initial robot observation")
        report = dict(tools=names, camera=None)
        if cameras:
            (image,) = observation["images"]
            data = base64.b64decode(image["jpeg"]["data"], validate=True)
            with Image.open(BytesIO(data)) as decoded:
                decoded.load()
                if (
                    decoded.format != "JPEG"
                    or decoded.size != tuple(cameras[0].resolution)
                    or image["camera"] != cameras[0].name
                ):
                    raise TrialError("mcp_error", "Invalid initial camera image")
            report["camera"] = image["camera"]
        return report


def _mcp_callbacks(policy, episode, start, timeout, resume_checkpoint, changed, mcp_token):
    tools, attempt = episode.tools, episode.attempt

    async def activity(_request):
        episode.activity = time.monotonic()
        changed.set()
        return Response(status_code=204)

    async def announce(client, url):
        metadata = dict(
            task=start["task"],
            finished=start["finished"],
            max_inference_steps=tools.max_inference_steps,
            robot_description=start["robot_description"],
            robot_tools=start["robot_tools"],
            mcp_url=url + "/mcp",
        )
        if mcp_token:
            metadata["mcp_token"] = mcp_token
        else:
            metadata["recording"] = str(attempt.path)
        if resume_checkpoint is not None:
            metadata["resume"] = {
                "frame": episode.state.frame_id,
                "inference_steps_used": tools.inference_steps_used,
                "queries_used": tools.queries_used,
            }
            if not mcp_token:
                agent = resume_checkpoint.get("agent") or read_agent_session_state(attempt.path)
                for key in ("harness", "thread_id", "session_id", "usage"):
                    if key in agent:
                        metadata["resume"][key] = agent[key]
        with error_boundary("mcp_error"):
            async with client.post(policy, json=metadata, allow_redirects=mcp_token is None) as response:
                if mcp_token and 300 <= response.status < 400:
                    raise TrialError("mcp_error", "Set --agent-endpoint to the final episode URL")
                response.raise_for_status()
                return None if response.status == 204 else await response.json()

    async def watchdog():
        while True:
            try:
                async with asyncio.timeout(episode.remaining(timeout)):
                    await changed.wait()
            except TimeoutError:
                return
            changed.clear()

    return activity, announce, watchdog


async def run_mcp_episode(
    policy, episode, start, timeout, startup_timeout, *, mcp_host=None, resume_checkpoint=None
):
    import aiohttp  # noqa: PLC0415 (b) WebSocket policies work without the optional agent extra.

    tools = episode.tools
    attempt = episode.attempt
    host = mcp_host or "127.0.0.1"
    mcp_token = secrets.token_urlsafe(32) if mcp_host else None
    auth = f"Bearer {mcp_token}" if mcp_token else None
    changed = asyncio.Event()
    tool_failure = asyncio.get_running_loop().create_future()
    probing = not start["finished"] and start["robot_tools"] != "replay"

    def call(name, arguments):
        if probing:
            if name != "get_observation":
                raise TrialError("mcp_error", "Only observation is allowed during preflight")
            # Keep the probe's query counter and depth publication separate from the episode.
            probe = copy(tools)
            probe.on_admit = lambda charged: None
            probe.published_frame = tools.env.physics.frame
            return probe.call(name, arguments)
        try:
            raw = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
            packet = episode.call(raw, name, arguments, cameras=cameras)
            episode.replied()
            episode.heartbeat(None)
            changed.set()
            return packet
        except Exception as error:
            if not tool_failure.done():
                tool_failure.set_result(error)
            raise

    activity, announce, watchdog = _mcp_callbacks(
        policy, episode, start, timeout, resume_checkpoint, changed, mcp_token
    )
    mcp = tools.server(call)
    app = Starlette(routes=[Route("/activity", activity, methods=["POST"])])

    # The SDK handler is ASGI. Dispatch the exact endpoint without a mount redirect.
    async def route(scope, receive, send):
        if auth:
            supplied = dict(scope["headers"]).get(b"authorization", b"")
            if not secrets.compare_digest(supplied, auth.encode("ascii")):
                await Response(status_code=401)(scope, receive, send)
                return
        if scope["path"] == "/mcp":
            await mcp.handle_request(scope, receive, send)
        else:
            await app(scope, receive, send)

    server = uvicorn.Server(
        uvicorn.Config(route, lifespan="off", ws="none", log_config=None, access_log=False)
    )
    server.config.load()
    server.lifespan = server.config.lifespan_class(server.config)
    # Remote clients receive the original binary payloads via MCP's JSON encoder.
    cameras = None
    if not mcp_host:
        workspace = attempt.path / "agent/sandbox/workspace"
        workspace.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        workspace.mkdir(exist_ok=True)
        (workspace / "cameras").mkdir(exist_ok=True)
        cameras = os.open(workspace / "cameras", os.O_DIRECTORY)
    try:
        with error_boundary("mcp_error"), socket.socket() as listener:
            listener.bind((host, 0))
            url = f"http://{host}:{listener.getsockname()[1]}"
            async with (
                mcp.run(),
                aiohttp.ClientSession(
                    connector=aiohttp.TCPConnector(local_addr=(host, 0)) if mcp_host else None,
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=startup_timeout),
                ) as client,
            ):
                await server.startup(sockets=[listener])
                if probing:
                    headers = {"Authorization": auth} if auth else None
                    attempt.header["mcp_preflight"] = await probe_robot_mcp(
                        url + "/mcp", tools, headers=headers
                    )
                    probing = False
                episode.last_reply = episode.activity = time.monotonic()
                episode.heartbeat(None)
                agent = asyncio.create_task(announce(client, url))
                idle = asyncio.create_task(watchdog())
                try:
                    completed, _ = await asyncio.wait(
                        (agent, idle, tool_failure), return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    agent.cancel()
                    idle.cancel()
                    await asyncio.gather(agent, idle, return_exceptions=True)
                    await server.shutdown(sockets=[listener])
        if tool_failure in completed:
            raise tool_failure.result()
        if agent in completed:
            if outcome := agent.result():
                error_type = outcome["error_type"]
                if tools.reason and error_type in PROVIDER_INTERRUPTS:
                    # An upstream response arriving after a terminal robot action could not stop it.
                    attempt.metrics["post_terminal_provider_error"] = error_type
                    return None
                failure = TrialError(error_type, outcome["error"] or error_type)
                if not policy_for(error_type).grade:
                    raise failure
                tools.reason = tools.reason or error_type
                return failure
            tools.reason = tools.reason or "agent_ended"
        else:
            raise TrialError("worker_timeout", "MCP episode inactivity deadline expired")
    finally:
        if cameras is not None:
            os.close(cameras)


def _record_physics(attempt, physics) -> None:
    """Record the actual solver and its device after scene construction or checkpoint restore."""
    rigid = physics.rigid_solver
    solver = device = None
    if rigid is not None:
        solver = type(rigid).__name__
        device = str(rigid.model.device)
        if isinstance(rigid, newton.solvers.SolverMuJoCo):
            solver = "mujoco" if rigid.use_mujoco_cpu else "mujoco_warp"
            if rigid.use_mujoco_cpu:
                device = "cpu"
    attempt.header["evaluation"].update(
        integration_hz=1.0 / physics.physics_dt,
        physics_steps_per_control=physics.decimation,
        model_device=str(physics.model.device),
        rigid_solver=solver,
        rigid_device=device,
    )


def _validate_checkpoint(checkpoint, trial, source) -> None:
    """Reject incompatible checkpoints before modifying the existing attempt."""
    meta = checkpoint["meta"]
    if (
        meta.get("trial_id", trial["trial_id"]) != trial["trial_id"]
        or meta.get("scoring_tree", source.tree) != source.tree
        or meta.get("authored_blob", source.authored_blob) != source.authored_blob
    ):
        raise CheckpointError("The checkpoint belongs to another trial or scoring version")
    for section in ("tools", "env", "recording"):
        if not isinstance(checkpoint.get(section), dict):
            raise CheckpointError(f"Missing checkpoint section {section}")
    if checkpoint["env"].get("term") is None:
        raise CheckpointError("Missing scoring state in checkpoint")
    recording = checkpoint["recording"]
    if recording.get("frame") != meta["frame"] or recording.get("steps") != meta["frame"]:
        raise CheckpointError("Checkpoint recording frame mismatch")
    sequence = recording.get("sequence")
    steps = checkpoint["tools"].get("inference_steps_used")
    queries = checkpoint["tools"].get("queries_used")
    if any(type(value) is not int or value < 0 for value in (sequence, steps, queries)):
        raise CheckpointError("Invalid checkpoint counters")
    if steps > trial["max_inference_steps"] or steps + queries > sequence:
        raise CheckpointError("Checkpoint exceeds the trial budget or request count")


def _restore_tools_state(tools, episode, checkpoint: dict, attempt_path) -> None:
    saved = checkpoint.get("tools") or {}
    tools.inference_steps_used = int(saved.get("inference_steps_used", 0))
    tools.queries_used = int(saved.get("queries_used", 0))
    if "epoch" in saved:
        tools.epoch = saved["epoch"]
    tools.published_frame = saved.get("published_frame")
    tools.motion = saved.get("motion")
    if "hold" in saved:
        tools.hold = np.asarray(saved["hold"], dtype=float).copy()
        if tools.planar:
            tools.hold[tools.base_slice] = 0
    if tools.delay_rng is not None and saved.get("delay_rng") is not None:
        tools.delay_rng.bit_generator.state = saved["delay_rng"]
    tools.reason = saved.get("reason")
    episode.capture = max(
        int(saved.get("capture", 0)),
        _max_camera_capture(attempt_path / "agent/sandbox/workspace/cameras"),
    )
    episode._last_checkpoint_frame = episode.state.frame_id


def _max_camera_capture(cameras_dir) -> int:
    if not cameras_dir.is_dir():
        return 0
    highest = 0
    for entry in cameras_dir.iterdir():
        prefix, _, _ = entry.name.partition("_")
        if prefix.isdigit():
            highest = max(highest, int(prefix))
    return highest
