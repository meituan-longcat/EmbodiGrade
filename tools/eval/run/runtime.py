"""Evaluation bookkeeping for runs and individual attempts.

Metadata updates serialize through a cross-host atomic directory lock, while per-episode
claim locks with heartbeats allow concurrent coordinators to share one output directory.
"""

from __future__ import annotations

import base64
import fcntl
import json
import math
import os
import random
import shutil
import socket
import statistics
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import msgpack

from bench.core.paths import canonical_task_selector, official_suite_path
from tools.agent.core.error import TrialError
from tools.agent.core.trajectory import tool_observation
from tools.eval.record.recording_data import read_events, read_frames, recover_trajectory
from tools.eval.run.error import PROVIDER_INTERRUPTS, policy_for

PROGRESS_INTERVAL_S = 30.0
META_LOCK_NAME = ".meta.lock"
META_LOCK_TIMEOUT_S = 300.0
META_LOCK_STALE_S = 180.0
META_LOCK_HEARTBEAT_INTERVAL_S = 15.0
META_LOCK_PAYLOAD_BYTES = 512
CLAIM_HEARTBEAT_INTERVAL_S = 15.0
CLAIM_STALE_TIMEOUT_S = 180.0
CLAIM_PARTIAL_GRACE_S = 5.0


POLICY_PROTOCOL = "sim.tools/1"
MCP_PROTOCOL = "mcp"
DEFAULT_ROBOT_TOOLS = "standard"
PLAN_ENHANCE = "minimal+plan-enhance"
PLAN_ENHANCE_DEPTH = "minimal+plan-enhance+depth"
POLICY_ACTIVITY = f"{POLICY_PROTOCOL} activity"
REQUESTS = (
    "move",
    "plan",
    "solve_ik",
    "forward_kinematics",
    "info",
    "get_observation",
    "done",
    "invalid",
)
COUNT_FIELDS = ("received", "admitted", "rejected", "charged")
TIME_FIELDS = ("planning_s", "execution_s", "agent_thinking_s")


def json_value(value):
    """Serialize MessagePack values that have no native JSON representation."""
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, msgpack.Timestamp):
        return {"timestamp": [value.seconds, value.nanoseconds]}
    if isinstance(value, msgpack.ExtType):
        return {"extension": [value.code, json_value(value.data)]}
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            return {"map": [[json_value(k), json_value(v)] for k, v in value.items()]}
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def durable_write(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fdatasync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        with suppress(FileNotFoundError):
            temporary.unlink()
        raise
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, value):
    durable_write(path, (json.dumps(json_value(value), ensure_ascii=True, allow_nan=False) + "\n").encode())


def append_event(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(json_value(row), separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fdatasync(stream.fileno())


def empty_metrics():
    return dict(
        tool_counts={name: dict.fromkeys(COUNT_FIELDS, 0) for name in REQUESTS},
        queries_used=0,
        inference_steps_used=0,
        sim_steps_used=0,
        simulated_seconds=0.0,
        **dict.fromkeys(TIME_FIELDS, 0.0),
    )


def add_event(metrics, event):
    if event["event"] == "request":
        counts = metrics["tool_counts"].setdefault(event["tool"], dict.fromkeys(COUNT_FIELDS, 0))
        counts["received"] += 1
        counts["admitted"] += event["admitted"] is True
        counts["rejected"] += event["admitted"] is False
        counts["charged"] += event["charged"] is True
        metrics["queries_used"] = event["queries_used"]
        metrics["inference_steps_used"] = event["inference_steps_used"]
        for field in TIME_FIELDS:
            metrics[field] += event[field]
    elif event["event"] == "start":
        for field in ("max_sim_steps", "max_inference_steps"):
            metrics[field] = event["budgets"][field]
    elif event["event"] == "terminal":
        for field in ("sim_steps_used", "simulated_seconds", "stop_reason", "first_success_step"):
            metrics[field] = event[field]


class Attempt:
    def __init__(self, root, trial, args, task, config_path, config_source, reference_source):
        digest = sha256(reference_source).hexdigest() if reference_source is not None else None
        if digest != args.task_records[trial["task_item_index"]]["reference_image_sha256"]:
            raise TrialError(
                "configuration", f"reference_image changed since planning for {trial['task_item_id']}"
            )
        episode = f"episode_{trial['episode_index']:06d}"
        parent = root / "attempts" / episode
        parent.mkdir(parents=True, exist_ok=True)
        index = 0
        while True:
            self.path = parent / f"recording_{index:04d}"
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                index += 1
        self.calls = self.path / "calls.jsonl"
        self.pending = self.path / "pending_call.json"
        self.metrics = empty_metrics()
        self.metrics.update(
            max_sim_steps=trial["max_sim_steps"], max_inference_steps=trial.get("max_inference_steps")
        )
        self.images = {}
        self.sequence = 0
        self.current = None
        self.started = time.monotonic()
        self.settings = trial["recording_settings"]
        repository = args.sim_root
        self.header = dict(
            schema_version=1,
            trial=trial,
            config_path=str(config_path),
            reference_image=None,
            seed=args.simulation_seed,
            protocol=args.protocol,
            repository=dict(
                commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=repository, text=True
                ).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repository)),
            ),
            evaluation=dict(
                max_sim_steps=trial["max_sim_steps"],
                max_inference_steps=trial.get("max_inference_steps"),
                robot_tools="replay" if args.harness == "replay" else args.robot_tools,
                depth=trial.get("depth", False),
                control_hz=task.control_hz,
                physics_hz=task.physics_hz,
                mpm_hz=task.mpm_hz,
                render_profile=args.render_profile,
                renderer=os.environ.get("SIM_RENDERER", "auto"),
                **self.settings,
            ),
            started_at_unix_s=time.time(),
            ended_at_unix_s=None,
            complete=False,
            stop_reason="worker_interrupted",
            error_type=None,
            reward_valid=False,
            final_term_result=None,
            files={},
        )
        config_snapshot = "config.toml" if config_path.suffix == ".toml" else "config.yaml"
        self.header["config_snapshot"] = config_snapshot
        durable_write(self.path / config_snapshot, config_source)
        if reference_source is not None:
            path = "reference_image"
            durable_write(self.path / path, reference_source)
            self.header["reference_image"] = dict(
                path=path, sha256=digest, source_path=str(task.reference_image)
            )
        write_json(self.path / "attempt.json", self.header)

    @classmethod
    def resume(
        cls,
        attempt_path: Path,
        root: Path,
        trial: dict,
        args,
        task,
        config_path: Path,
        config_source: bytes,
        reference_source: bytes | None,
        checkpoint: dict,
    ):
        """Reopen an interrupted attempt in-place from a validated checkpoint."""
        digest = sha256(reference_source).hexdigest() if reference_source is not None else None
        if digest != args.task_records[trial["task_item_index"]]["reference_image_sha256"]:
            raise TrialError(
                "configuration", f"reference_image changed since planning for {trial['task_item_id']}"
            )
        self = cls.__new__(cls)
        self.path = attempt_path
        self.calls = self.path / "calls.jsonl"
        self.pending = self.path / "pending_call.json"
        self.settings = trial["recording_settings"]
        self.images = {}
        self.current = None
        self.started = time.monotonic()
        header_path = self.path / "attempt.json"
        self.header = json.loads(header_path.read_text(encoding="utf-8"))
        checkpoint_frame = int(checkpoint["meta"]["frame"])
        recording = checkpoint["recording"]
        saved_seq = int(recording["sequence"])
        previous = self.header["trial"]
        if any(previous.get(key) != trial.get(key) for key in TRIAL_IDENTITY_FIELDS if key != "task"):
            raise TrialError("configuration", "Checkpoint trial differs from the planned episode")
        snapshot = "config.toml" if config_path.suffix == ".toml" else "config.yaml"
        if self.header["config_snapshot"] != snapshot or (self.path / snapshot).read_bytes() != config_source:
            raise TrialError("configuration", "Checkpoint task configuration differs from the current task")

        kept_events = []
        if self.calls.is_file():
            preserve_torn_call(self.calls)
            for event in read_events(self.calls):
                kind = event.get("event")
                if kind == "terminal":
                    continue
                if kind == "request":
                    if event.get("interrupted") is True or event["sequence"] > saved_seq:
                        continue
                    if event.get("sim_frame_after", 0) > checkpoint_frame:
                        continue
                kept_events.append(event)
            encoded = "".join(
                json.dumps(json_value(row), separators=(",", ":"), allow_nan=False) + "\n"
                for row in kept_events
            ).encode("utf-8")
            durable_write(self.calls, encoded)
        self.pending.unlink(missing_ok=True)

        observations_dir = self.path / "agent" / "observations"
        if observations_dir.is_dir():
            for obs_path in observations_dir.iterdir():
                if not obs_path.is_file() or obs_path.suffix.lower() == ".image":
                    continue
                prefix, dot, _ = obs_path.name.partition(".")
                if dot and prefix.isdigit() and int(prefix) >= checkpoint_frame:
                    obs_path.unlink(missing_ok=True)

        self.metrics = empty_metrics()
        self.metrics.update(
            max_sim_steps=trial["max_sim_steps"],
            max_inference_steps=trial.get("max_inference_steps"),
        )
        for event in kept_events:
            add_event(self.metrics, event)
        # Metrics are still required when request logging is disabled.
        saved_metrics = recording.get("metrics", {})
        for key in (*TIME_FIELDS, "tool_counts", "rigid_motion"):
            if key in saved_metrics:
                self.metrics[key] = saved_metrics[key]
        for key in ("queries_used", "inference_steps_used"):
            self.metrics[key] = checkpoint["tools"][key]
        self.sequence = saved_seq
        self.started -= recording.get("wall_s", 0.0)

        self.header.update(
            trial=trial,
            ended_at_unix_s=None,
            complete=False,
            stop_reason="worker_interrupted",
            error_type=None,
            error=None,
            reward_valid=False,
            final_term_result=None,
            metrics=self.metrics,
            sim_steps_used=checkpoint_frame,
            simulated_seconds=checkpoint_frame / self.header["evaluation"]["control_hz"],
            resumed_count=int(self.header.get("resumed_count", 0)) + 1,
            resumed_from_frame=checkpoint_frame,
            resumed_at_unix_s=time.time(),
        )
        write_json(header_path, self.header)
        return self

    def store_task_package(self, config):
        if config is None:
            return
        self.header["config_package"] = os.path.relpath(config, self.path)
        from bench.core.task import TaskPackage  # noqa: PLC0415 (a) Load USD only in the worker.

        if resources := TaskPackage.read(config).resources:
            target = self.path / "resources"
            target.mkdir()
            for source in resources:
                (target / source.name).symlink_to(os.path.relpath(source, target))
        write_json(self.path / "attempt.json", self.header)

    def event(self, row):
        add_event(self.metrics, row)
        if self.settings["record_calls"]:
            append_event(self.calls, row)

    def packet(self, packet, frame):
        """Keep the wire metadata and replace image bytes with references to exact payloads."""
        result = dict(packet)
        if "reference_image" in result:
            result["reference_image"] = self.payload("reference.jpg", result["reference_image"])
        if "observation" in result:
            result["observation"] = self.observation(result["observation"], frame)
        if (observation := tool_observation(result)) is not None:
            result["result"] = dict(result["result"], observation=self.observation(observation, frame))
        return result

    def payload(self, relative, data):
        if not self.settings["record_agent_images"]:
            return None
        # Images the agent was sent sit with the rest of its log.
        path = self.path / "agent" / "observations" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        durable_write(path, data)
        return path.relative_to(self.path).as_posix()

    def observation(self, payload, frame):
        observation = dict(payload)
        refs = []
        for image in observation.pop("images", ()):
            key = frame, image["camera"]
            if key not in self.images:
                self.images[key] = dict(
                    camera=image["camera"],
                    frame_index=frame,
                    format="jpeg",
                    resolution=image["resolution"],
                    file=self.payload(f"{frame:09d}.{image['camera']}.jpg", image["jpeg"]),
                )
            refs.append(self.images[key])
        for index, (camera, data) in enumerate(observation.pop("depth_frames", {}).items()):
            refs.append(
                dict(
                    camera=camera,
                    frame_index=frame,
                    format="npz",
                    file=self.payload(f"{frame:09d}.depth-{index}.npz", data),
                )
            )
        observation["image_files"] = refs
        return observation

    def begin_request(self, raw, frame, tools, previous_send, received):
        self.sequence += 1
        self.current = dict(
            event="request",
            sequence=self.sequence,
            received_at_unix_s=time.time(),
            reply_at_unix_s=None,
            sim_frame_before=frame,
            sim_frame_after=frame,
            tool="invalid",
            name=None,
            request=None,
            raw_text=raw if isinstance(raw, str) else None,
            raw_messagepack=None if isinstance(raw, str) else raw,
            admitted=None,
            rejection_reason=None,
            rejection_code=None,
            charged=False,
            result=None,
            first_control_frame=None,
            last_control_frame=None,
            planning_s=0.0,
            execution_s=0.0,
            agent_thinking_s=received - previous_send,
            inference_steps_used=tools.inference_steps_used,
            queries_used=tools.queries_used,
            interrupted=True,
        )
        self.checkpoint_request()

    def checkpoint_request(self):
        if self.settings["record_calls"]:
            write_json(self.pending, self.current)

    def finish_request(self):
        self.event(self.current)
        self.pending.unlink(missing_ok=True)
        self.current = None

    def finish(self, reason, term, frame, *, complete, error_type, error):
        terminal = dict(
            event="terminal",
            ended_at_unix_s=time.time(),
            complete=complete,
            stop_reason=reason,
            final_term_result=term,
            first_success_step=None if term is None else term.get("first_success_step"),
            sim_steps_used=frame,
            simulated_seconds=frame / self.header["evaluation"]["control_hz"],
        )
        if self.current is not None:
            self.current["sim_frame_after"] = frame
            if frame > self.current["sim_frame_before"]:
                self.current["first_control_frame"] = self.current["sim_frame_before"] + 1
                self.current["last_control_frame"] = frame
            self.finish_request()
        self.event(terminal)
        self.header.update({key: value for key, value in terminal.items() if key != "event"})
        self.header.update(
            metrics=self.metrics,
            error=error,
            error_type=error_type,
            reward_valid=policy_for(error_type).reward_valid,
            wall_s=time.monotonic() - self.started,
            files=file_index(self.path),
        )
        write_json(self.path / "attempt.json", self.header)


def file_index(path):
    return {
        entry.relative_to(path).as_posix(): entry.stat().st_size
        for entry in sorted(path.rglob("*"))
        if entry.is_file() and not entry.name.startswith(".") and entry.name != "attempt.json"
    }


def preserve_torn_call(path):
    """Save an interrupted write separately before appending to the valid journal."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        offset = 0
        for line in stream:
            if not line.endswith(b"\n"):
                durable_write(path.with_suffix(".torn"), line)
                stream.truncate(offset)
                stream.flush()
                os.fdatasync(stream.fileno())
                break
            offset += len(line)


def recover_interrupted(path, failure, last_frame=0):
    """Finalize a dead worker's durable request and recover the persisted simulation extent."""
    header_path = path / "attempt.json"
    if not header_path.exists():
        return
    header = json.loads(header_path.read_text())
    if header["ended_at_unix_s"] is not None:
        return
    if header["evaluation"]["record_trajectory"]:
        recover_trajectory(path, header)
    calls, pending = path / "calls.jsonl", path / "pending_call.json"
    preserve_torn_call(calls)
    events = list(read_events(calls))
    frame = max(last_frame, max((event.get("sim_frame_after", 0) for event in events), default=0))
    result = None
    if header["evaluation"]["record_trajectory"]:
        import pyarrow.parquet as pq  # noqa: PLC0415 Only for recording recovery.

        for data in path.glob("data/*.parquet"):
            table = pq.read_table(data, columns=["next.source_frame_id", "next.task_result_json"])
            if table.num_rows:
                frame = max(frame, max(table["next.source_frame_id"].to_pylist()))
                result = json.loads(table["next.task_result_json"][-1].as_py())
    if result is None and (path / "data/rigid.frames").exists():
        for state_frame, state in read_frames(path / "data/rigid.frames"):
            frame = max(frame, state_frame)
            result = state["verification"]
    if pending.exists():
        current = json.loads(pending.read_text())
        if not any(event.get("sequence") == current["sequence"] for event in events):
            current["sim_frame_after"] = frame
            if frame > current["sim_frame_before"]:
                current.update(first_control_frame=current["sim_frame_before"] + 1, last_control_frame=frame)
            append_event(calls, current)
            events.append(current)
        with suppress(FileNotFoundError):
            pending.unlink()
    terminal = next((event for event in reversed(events) if event["event"] == "terminal"), None)
    if terminal is None:
        terminal = dict(
            event="terminal",
            complete=False,
            stop_reason=failure.error_type,
            ended_at_unix_s=time.time(),
            final_term_result=result,
            first_success_step=None if result is None else result.get("first_success_step"),
            sim_steps_used=frame,
            simulated_seconds=frame / header["evaluation"]["control_hz"],
        )
        if header["evaluation"]["record_calls"]:
            append_event(calls, terminal)
        events.append(terminal)
    metrics = empty_metrics()
    for field in ("max_sim_steps", "max_inference_steps"):
        metrics[field] = header["evaluation"][field]
    for event in events:
        add_event(metrics, event)
    header.update({key: value for key, value in terminal.items() if key != "event"})
    header.update(
        error_type=failure.error_type,
        error=str(failure),
        reward_valid=False,
        metrics=metrics,
        files=file_index(path),
    )
    write_json(header_path, header)


def task_metrics(task_result: dict) -> dict:
    """Calculate evaluation metrics from the verification checks."""
    checks = task_result["checks"]
    return dict(
        success=task_result["success"],
        normalized_score=task_result["score"],
        score=sum(check["credit"] * check["weight"] for check in checks),
        max_score=sum(check["weight"] for check in checks),
        subtasks_completed=sum(check["passed"] for check in checks),
        subtasks_total=len(checks),
        has_subtasks=bool(checks),
        score_source="checks",
        scored_subtasks=checks,
    )


def episode_diagnostics(rows, attempts):
    """Index independent review signals without excluding episodes from scoring."""
    groups = {
        name: []
        for name in (
            "provider_interrupted",
            "post_terminal_provider_error",
            "numerical_error",
            "settle_loss",
            "large_displacement",
            "fast_spin",
            "motion_unavailable",
        )
    }
    for row in rows:
        index = row["episode_index"]
        paths = row.get("attempt_paths")
        result = row.get("result") or (attempts.get(paths[-1], {}) if paths else {})
        if row.get("error_type") in PROVIDER_INTERRUPTS and not row["reward_valid"]:
            groups["provider_interrupted"].append(index)
        if result.get("post_terminal_provider_error"):
            groups["post_terminal_provider_error"].append(index)
        if row.get("error_type") == "numerical_error":
            groups["numerical_error"].append(index)
        if result.get("success_before_settle") and row.get("success") is False:
            groups["settle_loss"].append(index)
        if motion := result.get("rigid_motion"):
            if motion["displacement_m"]["flagged_steps"]:
                groups["large_displacement"].append(index)
            if motion["angular_speed_rad_s"]["flagged_steps"]:
                groups["fast_spin"].append(index)
        else:
            groups["motion_unavailable"].append(index)
    return {name: sorted(indices) for name, indices in groups.items()}


class EvaluationProgress:
    """Publish periodic progress.json / performance.jsonl samples for the coordinator."""

    def __init__(self, output: Path, gpu_ids: list[int], planned: int, resumed: set[int]) -> None:
        self.output = output
        self.gpu_ids = gpu_ids
        self.started_at = time.monotonic()
        self.last_progress_at = float("-inf")
        self.snapshot: dict = {}
        self.phase = "evaluating"
        self.worker_roots: list[Path] = []
        self.planned = planned
        self.resume_completed_episode_indices = resumed

    def due(self) -> bool:
        """Return whether the next periodic sample is due."""
        return time.monotonic() - self.last_progress_at >= PROGRESS_INTERVAL_S

    def measure(self, completed: list[dict], summary: dict) -> dict:
        """Measure completed-work throughput and current hardware/client telemetry."""
        elapsed = max(time.monotonic() - self.started_at, 1e-6)
        durations = [row["duration_s"] for row in completed]
        lengths = [row["recording"]["length"] for row in completed]
        session_completed = [
            row for row in completed if row["episode_index"] not in self.resume_completed_episode_indices
        ]
        session_steps = sum(row["recording"]["length"] for row in session_completed)
        session_duration = sum(row["duration_s"] for row in session_completed)
        scores = [task_metrics(row["result"]["task_result"]) for row in completed]
        subtasks_completed = sum(score["subtasks_completed"] for score in scores)
        subtasks_total = sum(score["subtasks_total"] for score in scores)
        episodes_with_subtasks = sum(score["has_subtasks"] for score in scores)
        aggregate = dict(
            completed_episodes=len(completed),
            episode_successes=summary["successes"],
            episode_success_rate=summary["successes"] / len(completed) if completed else None,
            average_task_score=statistics.mean(score["normalized_score"] for score in scores)
            if scores
            else None,
            subtasks_completed=subtasks_completed,
            subtasks_total=subtasks_total,
            subtask_completion_rate=subtasks_completed / subtasks_total if subtasks_total else None,
            episodes_with_subtasks=episodes_with_subtasks,
            episodes_without_subtasks=len(completed) - episodes_with_subtasks,
            subtask_episode_coverage=episodes_with_subtasks / len(completed) if completed else None,
        )
        rate = len(session_completed) / elapsed
        eta = (
            (summary["planned"] - summary["recorded"]) / rate
            if rate and summary["status"] == "running"
            else None
        )
        if summary["status"] in ("completed", "completed_with_errors"):
            eta = 0.0
        latency = {}
        for row in completed:
            if (metrics := row.get("inference_metrics")) and "last_ms" in metrics:
                latency[str(row["worker_index"])] = metrics["last_ms"]
        gpus = []
        gpu_error = None
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=" + ",".join(map(str, self.gpu_ids)),
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.PIPE,
                timeout=3,
            )
            for line in output.splitlines():
                index, utilization, used, total = map(int, line.split(","))
                gpus.append(
                    dict(
                        index=index,
                        utilization_percent=utilization,
                        memory_used_mib=used,
                        memory_total_mib=total,
                    )
                )
        except (
            FileNotFoundError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as error:
            gpu_error = f"{type(error).__name__}: {error}"
        return dict(
            updated_at=datetime.now().astimezone().isoformat(),
            phase=self.phase,
            aggregate=aggregate,
            finished=summary["recorded"],
            planned=summary["planned"],
            percent=100 * summary["recorded"] / summary["planned"] if summary["planned"] else 0.0,
            elapsed_s=elapsed,
            eta_s=eta,
            eta_method="session_completed_episode_rate",
            session_completed_episodes=len(session_completed),
            resume_completed_episodes=len(self.resume_completed_episode_indices),
            session_recorded_steps=session_steps,
            episodes_per_minute=rate * 60,
            episode_duration_scope="all_completed_episodes",
            episode_duration_mean_s=statistics.mean(durations) if durations else None,
            episode_duration_p50_s=statistics.median(durations) if durations else None,
            episode_duration_p95_s=sorted(durations)[math.ceil(len(durations) * 0.95) - 1]
            if durations
            else None,
            recorded_steps=sum(lengths),
            aggregate_steps_per_s=session_steps / elapsed,
            per_worker_steps_per_s=session_steps / session_duration if session_completed else None,
            worker_count=len(self.worker_roots),
            policy_last_inference_ms=latency,
            gpus=gpus,
            gpu_error=gpu_error,
        )

    def update(self, summary: dict, completed: list[dict]) -> dict:
        """Emit periodic snapshots, force terminal samples, and return the latest metrics."""
        if summary["status"] != "running":
            self.phase = summary["status"]
        if self.due() or summary["status"] != "running":
            self.snapshot = self.measure(completed, summary)
            self.last_progress_at = time.monotonic()
            progress = self.snapshot
            with metadata_lock(self.output):
                with (self.output / "performance.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(status=summary["status"], **progress)) + "\n")
                    stream.flush()
                    os.fdatasync(stream.fileno())
                _atomic_replace_json(
                    self.output / "progress.json",
                    dict(status=summary["status"], **progress),
                    indent=2,
                )
            eta = "--" if progress["eta_s"] is None else str(timedelta(seconds=round(progress["eta_s"])))
            duration = progress["episode_duration_mean_s"]
            duration_text = "--" if duration is None else f"{duration:.1f}s"
            aggregate = progress["aggregate"]
            subtask_rate = aggregate["subtask_completion_rate"]
            subtask_text = "--" if subtask_rate is None else f"{subtask_rate:.1%}"
            task_score = aggregate["average_task_score"]
            task_score_text = "--" if task_score is None else f"{task_score:.3f}"
            gpu_text = (
                ",".join(
                    f"{gpu['index']}:{gpu['utilization_percent']}%/{gpu['memory_used_mib']}MiB"
                    for gpu in progress["gpus"]
                )
                or progress["gpu_error"]
            )
            print(
                f"[progress] {progress['finished']}/{summary['planned']} "
                f"({progress['percent']:.1f}%) phase={self.phase} "
                f"success={summary['successes']} model_fail={summary['model_failed']} "
                f"infra_fail={summary['infrastructure_failed']} "
                f"task_score={task_score_text} "
                f"subtasks={aggregate['subtasks_completed']}/{aggregate['subtasks_total']} "
                f"({subtask_text}) "
                f"subtask_episodes={aggregate['episodes_with_subtasks']}/"
                f"{aggregate['completed_episodes']} "
                f"elapsed={progress['elapsed_s']:.0f}s "
                f"eta={eta} rate={progress['episodes_per_minute']:.2f}ep/min "
                f"mean_episode={duration_text} steps/s={progress['aggregate_steps_per_s']:.1f} "
                f"policy_last_infer_ms={progress['policy_last_inference_ms']} gpu={gpu_text}",
                flush=True,
            )
        return self.snapshot


TRIAL_IDENTITY_FIELDS = (
    "trial_id",
    "prompt",
    "task",
    "split",
    "task_item_id",
    "task_item_index",
    "scene_id",
    "layout_index",
    "layout_uid",
    "robot",
    "episode_index",
    "task_index",
    "global_index_start",
)


def agent_identity(manifest: dict):
    """Compare the tested configuration without binding it to unrelated repository edits."""
    agent = manifest.get("agent")
    if not isinstance(agent, dict) or "harness_commit" not in agent:
        return agent
    identity = agent.copy()
    identity.pop("harness_commit")
    identity.pop("harness_dirty", None)
    if isinstance(version := identity.get("harness_version"), str):
        identity["harness_version"] = version.partition("+")[0]
    return identity


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _is_lock_stale(payload: dict, now: float, local_host: str, stale_timeout_s: float) -> bool:
    host = payload.get("host")
    pid = payload.get("pid")
    if host == local_host and isinstance(pid, int) and not _pid_alive(pid):
        return True
    updated_at = payload.get("updated_at")
    if not isinstance(updated_at, (int, float)) or not math.isfinite(updated_at):
        return True
    return (now - float(updated_at)) > stale_timeout_s


def _read_lock_file(path: Path) -> tuple[dict | None, float]:
    mtime = path.stat().st_mtime
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return None, mtime
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, mtime
    return (parsed if isinstance(parsed, dict) else None), mtime


def _atomic_create_json(path: Path, payload: dict) -> None:
    data = (json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        with suppress(FileNotFoundError):
            path.unlink()
        raise
    os.close(fd)


def _atomic_replace_json(
    path: Path,
    payload: dict,
    *,
    indent: int | None = None,
    ensure_ascii: bool = False,
) -> None:
    text = json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fdatasync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        with suppress(FileNotFoundError):
            temporary.unlink()
        raise


def _encode_lock_payload(payload: dict, fixed_size: int | None = None) -> bytes:
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False)
    if fixed_size is None:
        return (raw + "\n").encode("utf-8")
    encoded = raw.encode("utf-8")
    if len(encoded) + 1 > fixed_size:
        raise ValueError(f"Lock payload exceeds {fixed_size} bytes: {len(encoded) + 1}")
    return encoded + b" " * (fixed_size - len(encoded) - 1) + b"\n"


def _pwrite_all(fd: int, data: bytes, offset: int = 0) -> None:
    view = memoryview(data)
    written = 0
    while written < len(data):
        written += os.pwrite(fd, view[written:], offset + written)


def _atomic_create_lock_fd(path: Path, payload: dict) -> tuple[int, int]:
    data = _encode_lock_payload(payload, fixed_size=META_LOCK_PAYLOAD_BYTES)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
    try:
        _pwrite_all(fd, data, 0)
        os.fsync(fd)
        inode = os.fstat(fd).st_ino
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        with suppress(FileNotFoundError):
            path.unlink()
        raise
    return fd, inode


@contextmanager
def metadata_lock(
    root: Path,
    timeout_s: float = META_LOCK_TIMEOUT_S,
    stale_s: float = META_LOCK_STALE_S,
    *,
    heartbeat_interval_s: float = META_LOCK_HEARTBEAT_INTERVAL_S,
):
    """Cross-host atomic directory lock with live heartbeat for metadata sections."""
    lock_path = root / META_LOCK_NAME
    owner_id = uuid4().hex
    local_host = socket.gethostname()
    deadline = time.monotonic() + timeout_s
    held_fd: int | None = None
    held_ino: int | None = None
    while True:
        now = time.time()
        payload = {
            "host": local_host,
            "pid": os.getpid(),
            "owner_id": owner_id,
            "acquired_at": now,
            "updated_at": now,
        }
        try:
            held_fd, held_ino = _atomic_create_lock_fd(lock_path, payload)
            break
        except FileExistsError:
            try:
                existing, mtime = _read_lock_file(lock_path)
            except FileNotFoundError:
                continue
            now = time.time()
            stale = (
                (now - mtime) >= CLAIM_PARTIAL_GRACE_S
                if existing is None
                else _is_lock_stale(existing, now, local_host, stale_s)
            )
            if stale:
                reclaim_tmp = root / f"{META_LOCK_NAME}.stale.{owner_id}"
                with suppress(FileNotFoundError):
                    lock_path.rename(reclaim_tmp)
                with suppress(FileNotFoundError):
                    reclaim_tmp.unlink()
                continue
            if time.monotonic() >= deadline:
                holder = f"host={existing.get('host')} pid={existing.get('pid')}" if existing else "unknown"
                raise TimeoutError(f"Timed out waiting for metadata lock {lock_path} ({holder})") from None
            time.sleep(random.uniform(0.01, 0.05))

    stop_heartbeat = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    effective_heartbeat_s = (
        min(heartbeat_interval_s, stale_s / 3.0) if heartbeat_interval_s > 0 and stale_s > 0 else 0.0
    )
    if effective_heartbeat_s > 0:

        def _refresh_loop() -> None:
            while not stop_heartbeat.wait(effective_heartbeat_s):
                try:
                    if lock_path.stat().st_ino != held_ino:
                        return
                    refreshed = dict(payload, updated_at=time.time())
                    _pwrite_all(
                        held_fd, _encode_lock_payload(refreshed, fixed_size=META_LOCK_PAYLOAD_BYTES), 0
                    )
                    os.fdatasync(held_fd)
                except OSError:
                    return

        heartbeat_thread = threading.Thread(target=_refresh_loop, name="meta-lock-heartbeat", daemon=True)
        heartbeat_thread.start()

    try:
        yield
    finally:
        stop_heartbeat.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=2.0)
        if held_fd is not None:
            with suppress(OSError):
                os.close(held_fd)
        with suppress(FileNotFoundError, OSError):
            if lock_path.stat().st_ino == held_ino:
                existing, _ = _read_lock_file(lock_path)
                if existing is not None and existing.get("owner_id") == owner_id:
                    lock_path.unlink()


@dataclass(frozen=True)
class ClaimAttempt:
    """Outcome of trying to atomically claim an episode for execution."""

    acquired: bool
    claim: dict | None = None
    reclaimed: dict | None = None


class EpisodeClaimStore:
    """Cross-host atomic per-episode claim locks with periodic heartbeat refresh."""

    def __init__(
        self,
        root: Path,
        *,
        run_instance_id: str | None = None,
        host: str | None = None,
        pid: int | None = None,
        heartbeat_interval_s: float = CLAIM_HEARTBEAT_INTERVAL_S,
        stale_timeout_s: float = CLAIM_STALE_TIMEOUT_S,
    ) -> None:
        self.root = root.resolve()
        self.claims_dir = self.root / "claims"
        self.run_instance_id = run_instance_id or uuid4().hex
        self.host = host or socket.gethostname()
        self.pid = os.getpid() if pid is None else pid
        self.heartbeat_interval_s = heartbeat_interval_s
        self.stale_timeout_s = stale_timeout_s
        self._lock = threading.Lock()
        self._held: dict[int, dict] = {}
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def claim_path(self, episode_index: int) -> Path:
        return self.claims_dir / f"episode_{episode_index:06d}.lock"

    def is_stale(self, claim: dict, now: float | None = None) -> bool:
        return _is_lock_stale(
            claim,
            time.time() if now is None else now,
            self.host,
            self.stale_timeout_s,
        )

    def read_claim(self, episode_index: int) -> dict | None:
        try:
            payload, _ = _read_lock_file(self.claim_path(episode_index))
        except FileNotFoundError:
            return None
        return payload

    def active_claims(self, *, exclude_self: bool = False) -> dict[int, dict]:
        if not self.claims_dir.is_dir():
            return {}
        now = time.time()
        active: dict[int, dict] = {}
        for lock_path in sorted(self.claims_dir.glob("episode_*.lock")):
            stem = lock_path.stem
            if not stem.startswith("episode_"):
                continue
            try:
                episode_index = int(stem.removeprefix("episode_"))
            except ValueError:
                continue
            try:
                payload, mtime = _read_lock_file(lock_path)
            except FileNotFoundError:
                continue
            if payload is None:
                if (now - mtime) < CLAIM_PARTIAL_GRACE_S:
                    active[episode_index] = {"episode_index": episode_index, "host": "unknown", "pid": None}
                continue
            if exclude_self and payload.get("run_instance_id") == self.run_instance_id:
                continue
            if not self.is_stale(payload, now):
                active[episode_index] = payload
        return active

    def try_claim(self, trial: dict) -> ClaimAttempt:
        self.claims_dir.mkdir(parents=True, exist_ok=True)
        episode_index = trial["episode_index"]
        lock_path = self.claim_path(episode_index)
        for _ in range(4):
            now = time.time()
            payload = {
                "episode_index": episode_index,
                "trial_id": trial.get("trial_id", f"trial-{episode_index:06d}"),
                "host": self.host,
                "pid": self.pid,
                "run_instance_id": self.run_instance_id,
                "claimed_at": now,
                "updated_at": now,
            }
            try:
                _atomic_create_json(lock_path, payload)
                with self._lock:
                    self._held[episode_index] = payload
                return ClaimAttempt(acquired=True, claim=payload)
            except FileExistsError:
                try:
                    existing, mtime = _read_lock_file(lock_path)
                except FileNotFoundError:
                    continue
                if existing is None:
                    time.sleep(0.05)
                    try:
                        existing, mtime = _read_lock_file(lock_path)
                    except FileNotFoundError:
                        continue
                now = time.time()
                if existing is None:
                    if (now - mtime) < CLAIM_PARTIAL_GRACE_S:
                        return ClaimAttempt(acquired=False, claim=None)
                elif not self.is_stale(existing, now):
                    return ClaimAttempt(acquired=False, claim=existing)
                # Stale claim takeover serialized through metadata_lock to prevent races.
                with metadata_lock(self.root):
                    try:
                        current, cur_mtime = _read_lock_file(lock_path)
                    except FileNotFoundError:
                        current = None
                        cur_mtime = 0.0
                    now = time.time()
                    if current is not None and not self.is_stale(current, now):
                        return ClaimAttempt(acquired=False, claim=current)
                    if current is None and lock_path.exists() and (now - cur_mtime) < CLAIM_PARTIAL_GRACE_S:
                        return ClaimAttempt(acquired=False, claim=None)
                    with suppress(FileNotFoundError):
                        lock_path.unlink()
                    payload["claimed_at"] = now
                    payload["updated_at"] = now
                    try:
                        _atomic_create_json(lock_path, payload)
                    except FileExistsError:
                        continue
                    with self._lock:
                        self._held[episode_index] = payload
                    return ClaimAttempt(acquired=True, claim=payload, reclaimed=current or existing)
        return ClaimAttempt(acquired=False, claim=self.read_claim(episode_index))

    def refresh(self, episode_index: int) -> bool:
        with self._lock:
            payload = self._held.get(episode_index)
            if payload is None:
                return False
            updated = dict(payload, updated_at=time.time())
            # Hold the local mutex through the replacement so release() cannot unlink
            # the file between the ownership check and the heartbeat write.
            lock_path = self.claim_path(episode_index)
            try:
                current, _ = _read_lock_file(lock_path)
            except FileNotFoundError:
                return False
            if current is None or current.get("run_instance_id") != self.run_instance_id:
                return False
            _atomic_replace_json(lock_path, updated, ensure_ascii=True)
            self._held[episode_index] = updated
            return True

    def release(self, episode_index: int) -> None:
        with self._lock:
            self._held.pop(episode_index, None)
        lock_path = self.claim_path(episode_index)
        with suppress(FileNotFoundError, OSError):
            current, _ = _read_lock_file(lock_path)
            if current is not None and current.get("run_instance_id") == self.run_instance_id:
                lock_path.unlink()

    def release_all(self) -> None:
        with self._lock:
            episodes = list(self._held)
        for episode_index in episodes:
            self.release(episode_index)

    def start_heartbeat(self) -> None:
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        self._stop_event.clear()

        def loop() -> None:
            while not self._stop_event.wait(self.heartbeat_interval_s):
                with self._lock:
                    episodes = list(self._held)
                for episode_index in episodes:
                    with suppress(OSError):
                        self.refresh(episode_index)

        self._heartbeat_thread = threading.Thread(target=loop, name="claim-heartbeat", daemon=True)
        self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_event.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=5.0)
            self._heartbeat_thread = None


class EvaluationState:
    """Coordinate shared run metadata and per-episode claims across concurrent runners."""

    def __init__(
        self,
        root: Path,
        resume: bool,
        filter_error_types=(),
        *,
        claim_stale_timeout_s: float = CLAIM_STALE_TIMEOUT_S,
        claim_heartbeat_interval_s: float = CLAIM_HEARTBEAT_INTERVAL_S,
    ) -> None:
        self.root = root.resolve()
        self.resume = resume
        self.filter_error_types = frozenset(filter_error_types)
        self.attempt_root = self.root
        self.claims = EpisodeClaimStore(
            self.root,
            stale_timeout_s=claim_stale_timeout_s,
            heartbeat_interval_s=claim_heartbeat_interval_s,
        )
        self._prepared = False

    def _check_legacy_lock(self) -> None:
        lock_file = self.root / ".evaluation.lock"
        if not lock_file.exists():
            return
        with lock_file.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f"Legacy non-parallel evaluation run is already active: {self.root}"
                ) from error
            fcntl.flock(stream, fcntl.LOCK_UN)

    def prepare(self, manifest: dict) -> dict[int, dict]:
        """Validate run identity and return the latest intact completed episodes."""
        if self._prepared:
            raise RuntimeError("EvaluationState.prepare was already called")
        if not self.resume:
            self.root.mkdir(parents=True)
        self._check_legacy_lock()

        trials = {trial["episode_index"]: trial for trial in manifest["trials"]}
        if len(trials) != len(manifest["trials"]):
            raise ValueError("Manifest contains duplicate episode_index values")
        completed: dict[int, dict] = {}
        host_ips = subprocess.check_output(["hostname", "-I"], text=True).split()
        with metadata_lock(self.root):
            if self.resume:
                previous = json.loads((self.root / "run.json").read_text())
                if not previous.get("scoring_tree") or not previous.get("tasks"):
                    raise ValueError("Previous run lacks scoring identity. Use a new --output directory.")
                if "run_id" in previous:
                    manifest["run_id"] = previous["run_id"]
                if previous.get("model"):
                    if manifest.get("model") not in (None, previous["model"]):
                        raise ValueError("Resume manifest differs in model")
                    manifest["model"] = previous["model"]
                previous_task = canonical_task_selector(previous.get("task", ""))
                current_task = manifest["task"]
                if previous_task != current_task:
                    previous_path = official_suite_path(previous_task, previous.get("sim_root"))
                    if previous_path is None or previous_path != official_suite_path(
                        current_task, manifest.get("sim_root")
                    ):
                        raise ValueError("Resume manifest differs in task")

                def resume_selector(selector: str) -> str:
                    selector = canonical_task_selector(selector)
                    return current_task if selector == previous_task else selector

                for key in (
                    "split",
                    "simulation_seed",
                    "protocol",
                    "robot_tools",
                    "scoring_tree",
                    "max_sim_steps",
                    "policy_id",
                    "render_profile",
                ):
                    if previous.get(key) != manifest.get(key):
                        raise ValueError(f"Resume manifest differs in {key}")
                if (
                    not manifest.get("policy_id")
                    and previous["policy_endpoints"] != manifest["policy_endpoints"]
                ):
                    raise ValueError("Resume manifest differs in policy_endpoints")
                if agent_identity(previous) != agent_identity(manifest):
                    raise ValueError("Resume manifest differs in agent identity, effort or settings")
                if previous["tasks"] != manifest["tasks"]:
                    raise ValueError("Resume manifest differs in task configuration, rubric, prompt or image")
                previous_trials = {
                    trial["episode_index"]: dict(trial, task=resume_selector(trial["task"]))
                    for trial in previous["trials"]
                }
                if len(previous_trials) != len(previous["trials"]) or previous_trials != trials:
                    raise ValueError("Resume manifest differs in trial identities or indices")
                active_episodes = set(self.claims.active_claims(exclude_self=True))
                for path in self.root.glob("attempts/episode_*/recording_*/attempt.json"):
                    episode_dir = path.parents[1].name
                    try:
                        episode_index = int(episode_dir.removeprefix("episode_"))
                    except ValueError:
                        episode_index = None
                    if episode_index is not None and episode_index in active_episodes:
                        continue
                    recover_interrupted(
                        path.parent, TrialError("interrupted", "run resumed after interruption")
                    )
                completed, replaced = self._completed(
                    trials, resume_selector, active_episodes=active_episodes
                )
                attempts_dir = self.root / "attempts"
                number = 1
                if attempts_dir.is_dir():
                    for entry in attempts_dir.iterdir():
                        if entry.name.startswith("resume_"):
                            with suppress(ValueError):
                                number = max(number, int(entry.name.removeprefix("resume_")) + 1)
                while (attempts_dir / f"resume_{number:04d}").exists():
                    number += 1
                self.attempt_root = attempts_dir / f"resume_{number:04d}"
                self.attempt_root.mkdir(parents=True)
            else:
                manifest["run_id"] = uuid4().hex
            manifest["host_ips"] = host_ips
            manifest["resume_completed_episode_indices"] = sorted(completed)
            with (self.attempt_root / "run.json").open("x") as stream:
                json.dump(manifest, stream, indent=2)
                stream.write("\n")
            if self.resume:
                metadata = {
                    "resumed_at": datetime.now(UTC).isoformat(),
                    "attempt_root": self.attempt_root.relative_to(self.root).as_posix(),
                    "previous_manifest": previous,
                    "completed_episode_indices": sorted(completed),
                    "filter_error_types": sorted(self.filter_error_types),
                    "replaced_episode_indices": sorted(replaced),
                }
                with (self.root / "resume_history.jsonl").open("a") as stream:
                    stream.write(json.dumps(metadata) + "\n")
                    stream.flush()
                    os.fdatasync(stream.fileno())
                _atomic_replace_json(self.root / "run.json", manifest, indent=2)
                self._publish_completed(completed)
                if replaced:
                    from tools.eval.record.checkpoint import (  # noqa: PLC0415 Avoid circular import.
                        find_resumable_attempt,
                    )

                    to_archive = [
                        episode
                        for episode in sorted(replaced)
                        if find_resumable_attempt(self.root, episode) is None
                    ]
                    if to_archive:
                        archive = self.root / "attempts" / f"invalid_{self.attempt_root.name}"
                        archive.mkdir()
                        for episode in to_archive:
                            path = self.root / "attempts" / f"episode_{episode:06d}"
                            if path.exists():
                                path.rename(archive / path.name)
        self._prepared = True
        return completed

    def _completed(
        self,
        trials: dict[int, dict],
        resume_selector: Callable[[str], str],
        *,
        active_episodes: set[int] = frozenset(),
    ) -> tuple[dict[int, dict], set[int]]:
        """Replay the episode ledger, with the last record winning."""
        journal = self.root / "meta/episode.jsonl"
        latest = {}
        if journal.is_file():
            with journal.open() as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        if not line.endswith("\n"):
                            break
                        raise
                    episode = row["episode_index"]
                    row["task"] = resume_selector(row["task"])
                    if episode not in trials or any(
                        row[key] != trials[episode][key] for key in TRIAL_IDENTITY_FIELDS
                    ):
                        raise ValueError(f"Trial identity mismatch in {journal}: episode {episode}")
                    latest[episode] = row
        completed = {}
        replaced = set()
        for episode, row in latest.items():
            if row.get("error_type") in self.filter_error_types:
                if episode not in active_episodes:
                    replaced.add(episode)
                continue
            if row.get("reward_valid") is False:
                completed[episode] = row
                continue
            recording = row.get("recording") or {}
            if row["status"] != "completed" or recording.get("status") != "saved":
                continue
            data_path = recording.get("data_path")
            videos = recording.get("video_paths")
            if (
                isinstance(videos, dict)
                and all((self.root / path).is_file() for path in (data_path, *videos.values()) if path)
                and (
                    data_path
                    or any(
                        (self.root / path / "attempt.json").is_file() for path in row.get("attempt_paths", ())
                    )
                )
            ):
                completed[episode] = {
                    **row,
                    **task_metrics(row["result"]["task_result"]),
                    "reward_valid": True,
                }
        return completed, replaced

    def _publish_completed(self, completed: dict[int, dict]) -> None:
        """Preserve the old journal and publish only verified rows for this attempt."""
        ledger = self.root / "meta/episode.jsonl"
        if ledger.exists():
            shutil.copyfile(ledger, self.attempt_root / "episode.before_resume.jsonl")
        ledger.parent.mkdir(exist_ok=True)
        pending = self.attempt_root / "episode.next.jsonl"
        with pending.open("x") as stream:
            for episode in sorted(completed):
                stream.write(json.dumps(completed[episode], sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(ledger)

    def close(self) -> None:
        """Stop claim heartbeats and release any claims held by this coordinator."""
        self.claims.stop_heartbeat()
        self.claims.release_all()


def append_trial(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class EvaluationLedger:
    """Concurrent-safe writer and reader of meta/episode.jsonl and summary.json."""

    def __init__(self, root: Path, planned: int, rows: dict[int, dict]) -> None:
        self.root = root
        self.planned = planned
        self.rows = dict(rows)
        self.attempts: dict[str, dict] = {}
        self.path = root / "meta/episode.jsonl"
        self.path.parent.mkdir(exist_ok=True)
        self.path.touch()
        self._journal_inode: int | None = None
        self._journal_offset: int = 0
        self.sync()

    def _sync_locked(self) -> None:
        """Merge any records written to meta/episode.jsonl by concurrent runners."""
        if not self.path.is_file():
            return
        stat = self.path.stat()
        reloaded = stat.st_ino != self._journal_inode or stat.st_size < self._journal_offset
        if reloaded:
            merged: dict[int, dict] = {}
            offset = 0
        else:
            if stat.st_size == self._journal_offset:
                return
            merged = self.rows
            offset = self._journal_offset
        with self.path.open("r", encoding="utf-8") as stream:
            stream.seek(offset)
            while True:
                pos = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    stream.seek(pos)
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    stream.seek(pos)
                    break
                merged[row["episode_index"]] = row
            self._journal_offset = stream.tell()
        self._journal_inode = stat.st_ino
        if reloaded:
            self.rows = merged

    def sync(self) -> dict[int, dict]:
        """Synchronize in-memory episode rows with meta/episode.jsonl under lock."""
        with metadata_lock(self.root):
            self._sync_locked()
        return self.rows

    def is_recorded_and_kept(
        self,
        episode_index: int,
        filter_error_types: frozenset[str] = frozenset(),
    ) -> bool:
        """Return whether episode_index is already recorded on disk and should not be re-run."""
        self.sync()
        row = self.rows.get(episode_index)
        if row is None:
            return False
        return row.get("error_type") not in filter_error_types

    def publish(self, row: dict) -> dict:
        """Score one worker result, flatten its recording fields and append it durably."""
        result = row["result"]
        if row["reward_valid"]:
            row.update(task_metrics(result["task_result"]))
        episode = {
            **(row["recording"] or {}),
            **row,
            "stop_reason": None if result is None else result["stop_reason"],
            "checks": [] if result is None else result["task_result"]["checks"],
        }
        with metadata_lock(self.root):
            append_trial(self.path, episode)
            self._sync_locked()
            self.rows[episode["episode_index"]] = episode
        return episode

    def _refresh_attempts(self) -> None:
        """Scan finalized attempt headers outside metadata_lock."""
        present_attempts: set[str] = set()
        for header_path in self.root.glob("attempts/episode_*/recording_*/attempt.json"):
            path = header_path.parent.relative_to(self.root).as_posix()
            present_attempts.add(path)
            if path not in self.attempts:
                with suppress(FileNotFoundError, json.JSONDecodeError):
                    header = json.loads(header_path.read_text())
                    if header["ended_at_unix_s"] is not None:
                        self.attempts[path] = dict(
                            complete=header["complete"],
                            error_type=header.get("error_type"),
                            reward_valid=header.get("reward_valid", header["complete"]),
                            **header["metrics"],
                        )
        for stale_path in list(self.attempts):
            if stale_path not in present_attempts:
                del self.attempts[stale_path]

    def summary(self, status: str, error: str | None = None) -> dict:
        """Write and return the merged aggregate over every recorded episode."""
        self._refresh_attempts()
        with metadata_lock(self.root):
            self._sync_locked()
            rows = list(self.rows.values())
            completed = [row for row in rows if row["reward_valid"]]
            invalid = [row for row in rows if not row["reward_valid"]]
            successes = sum(row["success"] is True for row in completed)
            scores = [row["normalized_score"] for row in completed]
            summary = dict(
                status=status,
                planned=self.planned,
                recorded=len(rows),
                completed=len(completed),
                valid_episodes=len(completed),
                invalid_episodes=len(invalid),
                stop_counts=dict(
                    sorted(Counter(row.get("stop_reason") or "unknown" for row in completed).items())
                ),
                error_counts=dict(
                    sorted(Counter(row["error_type"] for row in rows if row.get("error_type")).items())
                ),
                unknown_errors=[
                    {key: row[key] for key in ("episode_index", "trial_id", "error", "attempt_paths")}
                    for row in invalid
                    if row["error_type"] == "unknown"
                ],
                successes=successes,
                model_failed=len(completed) - successes,
                infrastructure_failed=sum(row["status"] == "infrastructure_failed" for row in rows),
                success_rate=successes / len(completed) if completed else None,
                average_normalized_score=sum(scores) / len(scores) if scores else None,
                scored=len(scores),
            )
            if error is not None:
                summary["error"] = error
            attempts = empty_metrics()
            for row in self.attempts.values():
                if not row["reward_valid"]:
                    continue
                for field in (
                    "sim_steps_used",
                    "inference_steps_used",
                    "simulated_seconds",
                    "queries_used",
                    *TIME_FIELDS,
                ):
                    attempts[field] += row[field]
                for tool, counts in row["tool_counts"].items():
                    total = attempts["tool_counts"].setdefault(tool, dict.fromkeys(COUNT_FIELDS, 0))
                    for field in COUNT_FIELDS:
                        total[field] += counts[field]
            summary["attempt_metrics"] = attempts
            summary["diagnostics"] = episode_diagnostics(rows, self.attempts)
            summary["attempt_error_counts"] = dict(
                sorted(
                    Counter(a["error_type"] for a in self.attempts.values() if a.get("error_type")).items()
                )
            )
            summary["attempts"] = self.attempts
            _atomic_replace_json(self.root / "summary.json", summary, indent=2)
            return summary
