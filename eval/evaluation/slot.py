"""Execute one evaluation slot per GPU in lockstep with the policy service."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import zmq

from eva_sim import SIM_METADATA_SCHEMA_VERSION
from eval.evaluation.bridge import PolicyBridge
from eval.evaluation.runtime import ProcessDiagnostics, append_trial

CONTROL_REQUEST_TIMEOUT_S = 30.0
POLL_INTERVAL_S = 0.1
MAX_TRIAL_ATTEMPTS = 2
STOP_GRACE_S = 10.0
INFERENCE_METRICS_NOTE = (
    "Only client policy.infer calls with status=returned count toward these metrics. "
    "RPC times include network and serialization overhead and exclude simulation, "
    "resets, and recording. Failed calls have no timing record and do not count as "
    "zero-duration calls. These times cannot isolate server-side inference latency."
)
PROXY_VARIABLES = (
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"
)
TRIAL_ERRORS = (RuntimeError, TimeoutError, zmq.ZMQError)


class ServiceStopped(Exception):
    """The coordinator stopped this slot while a trial was in flight."""


class SimControl:
    """HTTP control-plane client for the simulator-owning process."""

    def __init__(self, port: int) -> None:
        self._base_url = f"http://127.0.0.1:{port}"

    def request(self, method: str, path: str, payload: dict | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            f"{self._base_url}{path}", data=body, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=CONTROL_REQUEST_TIMEOUT_S) as response:
                reply = json.loads(response.read().decode())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise RuntimeError(f"SIM control request {method} {path} failed: {error}") from error
        if reply.get("ok") is False:
            raise RuntimeError(f"SIM control request {method} {path} failed: {reply}")
        return reply

    def status(self) -> dict[str, Any]:
        return self.request("GET", "/api/status").get("data", {})


def wait_for(predicate, description: str, timeout_s: float, read) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    latest: dict[str, Any] = {}
    while time.monotonic() < deadline:
        latest = read()
        if predicate(latest):
            return latest
        time.sleep(POLL_INTERVAL_S)
    raise TimeoutError(f"Timed out waiting for {description}: {latest}")


class InferenceWindow:
    """Summarize the Client's inference-timing log over one trial attempt."""

    def __init__(self, root: Path, trial: dict) -> None:
        self.path = root / "logs/inference.jsonl"
        self.window_path = root / "logs/inference_windows.jsonl"
        self.trial = trial
        self.start = self.offset()
        self.started_at = time.time()

    def offset(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def durations(self, start: int, end: int) -> list[float]:
        if end <= start:
            return []
        with self.path.open("rb") as stream:
            stream.seek(start)
            lines = stream.read(end - start).splitlines(keepends=True)
        return [float(json.loads(line)["duration_s"]) for line in lines if line.endswith(b"\n")]

    def finish(self, status: str) -> dict[str, Any] | None:
        """Persist this attempt's byte window and return the timing summary."""
        end = self.offset()
        window = dict(
            trial_id=self.trial["trial_id"], episode_index=self.trial["episode_index"],
            layout_uid=self.trial["layout_uid"], attempt_id=uuid.uuid4().hex,
            log_path=str(self.path), start_offset=self.start, warmup_offset=self.start,
            end_offset=end, started_at=self.started_at, ended_at=time.time(), status=status,
            basis="client_policy_infer_rpc", note=INFERENCE_METRICS_NOTE,
            window_path=str(self.window_path),
        )
        append_trial(self.window_path, window)
        if not self.path.is_file():
            return None
        values = self.durations(self.start, end)
        return dict(
            calls=len(values),
            total_s=round(sum(values), 6),
            mean_ms=round(sum(values) * 1000 / len(values), 3) if values else None,
            warmup_calls=0,
            warmup_total_s=0.0,
            execution_calls=len(values),
            execution_total_s=round(sum(values), 6),
            basis="client_rpc_log",
            note=INFERENCE_METRICS_NOTE,
            window=window,
        )


class Slot:
    """Run trials on one GPU using a simulator and its in-process policy bridge."""

    def __init__(self, index: int, gpu: int, gpu_uuid: str, cpus: list[int] | None,
                 policy: tuple[str, int] | None, settings) -> None:
        self.index = index
        self.gpu = gpu
        self.gpu_uuid = gpu_uuid
        self.cpus = cpus
        self.policy = policy
        self.settings = settings
        base = settings.base_port + index * 10
        self.ports = dict(obs=base + 1, action=base + 2, sim=base + 4)
        self.sim = SimControl(self.ports["sim"])
        self.client: PolicyBridge | None = None
        self.processes: list[subprocess.Popen] = []
        self.details: dict[int, dict] = {}
        self.stopping = False
        self.group: dict | None = None
        self.root: Path | None = None
        self.diagnostics: ProcessDiagnostics | None = None

    def log(self, message: str) -> None:
        print(f"[slot {self.index} gpu {self.gpu}] {message}", flush=True)

    def commands(self) -> list[tuple[str, list[str], Path, dict[str, str]]]:
        """Build the simulator command and environment for this group."""
        settings, group, ports = self.settings, self.group, self.ports
        first = group["trials"][0]
        threads = len(self.cpus) * 2 // 3 if self.cpus else 4
        sim = [
            sys.executable, "-m", "eval.evaluation.run",
            "--task", settings.task, "--split", settings.split,
            "--robot", group["robot"]["arm"],
            "--start-task-item-index", str(first["task_item_index"]),
            "--start-layout-index", str(first["layout_index"]),
            "--termination-policy", "task", "--no-auto-start", "--pacing", "lockstep",
            "--action-timeout", "30", "--image-mode", "on-demand",
            "--render-profile", settings.render_profile,
            "--control-port", str(ports["sim"]),
            "--obs-endpoint", f"tcp://127.0.0.1:{ports['obs']}",
            "--action-endpoint", f"tcp://127.0.0.1:{ports['action']}",
            "--simulation-seed", str(settings.simulation_seed),
            f"--kit_args=--/renderer/activeGpu={self.gpu} "
            f"--/plugins/carb.tasking.plugin/threadCount={threads}",
            "--device", group["physics_device"],
            "--eval-manifest", str(group["manifest"]), "--eval-worker-rank", str(self.index),
        ]
        environment = {
            key: value for key, value in os.environ.items() if key not in PROXY_VARIABLES
        }
        environment.update(
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1",
        )
        sim_environment = dict(
            environment, PYTHONPATH=str(settings.sim_root), PXR_WORK_THREAD_LIMIT=str(threads),
            CUDA_VISIBLE_DEVICES=self.gpu_uuid, HEADLESS="1",
            ACCEPT_EULA="Y",
            EVA_EVAL_DIAGNOSTICS_FILE=str(self.root / "logs/sim.diagnostics.pid"),
        )
        return [("sim", sim, settings.sim_root, sim_environment)]

    def start(self, group: dict) -> None:
        """Launch the pair for one robot/physics group and wait until both are ready."""
        self.group = group
        self.root = group["root"] / "workers" / f"worker_{self.index:03d}"
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        self.diagnostics = ProcessDiagnostics(self.root)
        self.launch()

    def launch(self) -> None:
        for role, command, cwd, environment in self.commands():
            if self.cpus:
                cpus = self.cpus
                command = ["taskset", "--cpu-list", ",".join(map(str, cpus)), *command]
            log = self.root / "logs" / f"{role}.log"
            with log.open("ab") as stream:
                process = subprocess.Popen(
                    command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT,
                )
            self.processes.append(process)
            self.details[process.pid] = dict(
                role=role, pid=process.pid, slot=self.index, gpu=self.gpu, log=str(log),
                diagnostics_file=environment.get("EVA_EVAL_DIAGNOSTICS_FILE"),
            )
            self.log(f"{role} started pid={process.pid} log={log}")
        deadline = time.monotonic() + self.settings.startup_timeout
        while time.monotonic() < deadline:
            self.check_alive()
            try:
                if self.sim.status().get("ready"):
                    break
            except RuntimeError:
                pass
            time.sleep(1.)
        else:
            raise TimeoutError(f"SIM startup timed out, see {self.root}/logs")
        self.client = PolicyBridge(self.ports, self.policy, self.settings.policy_type, self.settings.action_space,
                                   self.group["robot"]["arm"], self.settings.timeout,
                                   self.settings.horizon, self.check_alive)
        status = self.sim.status()
        if (status.get("pacing"), status.get("termination_policy"), status.get("auto_start")) != (
            "lockstep", "task", False
        ):
            raise RuntimeError(f"SIM is not in lockstep/task/no-auto-start mode: {status}")
        self.log("services ready")

    def check_alive(self) -> None:
        if self.stopping:
            raise ServiceStopped
        for process in self.processes:
            if process.poll() is not None:
                detail = self.details[process.pid]
                raise RuntimeError(
                    f"{detail['role']} pid={process.pid} exited {process.returncode}; "
                    f"see {detail['log']}"
                )

    def stop(self) -> None:
        """Terminate the owned pair; the external policy service is never touched."""
        if self.client is not None:
            self.client.close()
            self.client = None
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + STOP_GRACE_S
        for process in reversed(self.processes):
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.processes.clear()
        self.details.clear()

    def restart(self, reason: str) -> None:
        evidence = self.diagnostics.capture(self.processes[0], self.processes, self.details, reason)
        self.log(f"restarting after failure: {reason}; evidence={evidence}")
        self.stop()
        self.launch()

    def execute(self, trial: dict) -> dict[str, Any]:
        """Run one trial, restarting the pair and retrying once on infrastructure failure."""
        for attempt in range(1, MAX_TRIAL_ATTEMPTS + 1):
            try:
                return dict(self.run_trial(trial), attempt_count=attempt)
            except TRIAL_ERRORS as error:
                if self.stopping:
                    raise ServiceStopped from error
                reason = f"{type(error).__name__}: {error}"
                append_trial(self.root / "attempts.jsonl", dict(
                    trial_id=trial["trial_id"], episode_index=trial["episode_index"],
                    attempt=attempt, error=reason,
                ))
                self.restart(f"trial={trial['trial_id']}: {reason}")
        return dict(trial, status="infrastructure_failed", error=reason, result=None,
                    recording=None, attempt_count=MAX_TRIAL_ATTEMPTS)

    def run_trial(self, trial: dict) -> dict[str, Any]:
        """Drive one trial through reset, closed-loop execution and recording."""
        timeout = self.settings.timeout
        window = InferenceWindow(self.root, trial)
        try:
            previous_revision = int(self.sim.status().get("scene_revision", -1))
            self.sim.request("POST", "/api/reset", dict(
                task_item_index=trial["task_item_index"], layout_index=trial["layout_index"],
            ))
            status = wait_for(
                lambda value: value.get("state") == "ready"
                and int(value.get("scene_revision", -1)) > previous_revision,
                f"SIM reset for {trial['trial_id']}", timeout, self.sim.status,
            )
            self.validate_metadata(trial, status["metadata"])
            world = status["world_instance_id"]
            self.client.reset(world)
            self.sim.request("POST", "/api/start", {})
            wait_for(
                lambda value: value.get("state") in {"running", "completed"}
                and value.get("world_instance_id") == status.get("world_instance_id"),
                f"SIM start for {trial['trial_id']}", timeout, self.sim.status,
            )
            self.client.execute(world, trial["prompt"], window.path)
            completed = self.wait_completed()
            result = completed.get("result") or self.sim.request("GET", "/api/result").get("result") or {}
            if result.get("task_result") is None:
                raise RuntimeError(f"SIM stopped before scoring: {result.get('stop_reason')}")
            recording = self.wait_recording(trial["episode_index"])
        except BaseException:
            window.finish("failed")
            raise
        return dict(
            trial, status="completed", result=result,
            recording=recording, inference_metrics=window.finish("completed"),
        )

    def validate_metadata(self, trial: dict, metadata: dict) -> None:
        """Reject a reset that landed on a different case than the one requested."""
        if metadata.get("schema_version") != SIM_METADATA_SCHEMA_VERSION:
            raise RuntimeError(f"SIM returned invalid metadata for {trial['trial_id']}: {metadata}")
        robot = metadata["robot"]
        expected = (
            trial["task"], trial["split"], trial["task_item_id"], trial["task_item_index"],
            trial["scene_id"], trial["layout_index"], trial["layout_uid"], trial["robot"],
            self.settings.simulation_seed,
        )
        actual = (
            metadata["config_name"], metadata["split"], metadata["task_item"]["task_item_id"],
            metadata["task_item"]["task_item_index"], metadata["scene"]["scene_id"],
            metadata["layout"]["layout_index"], metadata["layout"]["uid"],
            {"arm": robot["id"], "base": robot.get("components", {}).get("base")},
            metadata["simulation"]["seed"],
        )
        if expected != actual:
            raise RuntimeError(
                f"SIM metadata does not match {trial['trial_id']}: "
                f"expected={expected} actual={actual}"
            )

    def wait_completed(self) -> dict[str, Any]:
        """Wait for the SIM terminal state, timing out only when steps stop advancing."""
        deadline = time.monotonic() + self.settings.timeout
        previous_steps = -1
        while time.monotonic() < deadline:
            self.check_alive()
            latest = self.sim.status()
            if latest.get("state") == "completed":
                return latest
            if "evaluation_steps" not in latest:
                raise RuntimeError(f"SIM lost episode state mid-trial: {latest}")
            if latest["evaluation_steps"] > previous_steps:
                previous_steps = latest["evaluation_steps"]
                deadline = time.monotonic() + self.settings.timeout
            time.sleep(POLL_INTERVAL_S)
        raise TimeoutError(f"SIM made no evaluation progress for {self.settings.timeout}s")

    def wait_recording(self, episode_index: int) -> dict[str, Any]:
        """Wait for the SIM private ledger row that proves this episode is on disk."""
        path = self.root / "recordings.jsonl"
        deadline = time.monotonic() + self.settings.timeout
        while time.monotonic() < deadline:
            if path.exists():
                text = path.read_text()
                for line in reversed(text[: text.rfind("\n") + 1].splitlines()):
                    row = json.loads(line)
                    if row["episode_index"] == episode_index:
                        if row["recording"]["status"] != "saved":
                            raise RuntimeError(f"SIM recording did not complete: {row}")
                        return row["recording"]
            time.sleep(POLL_INTERVAL_S)
        raise TimeoutError(f"Timed out waiting for SIM recording episode_index={episode_index}")

    def run(self, trials: queue.Queue, publish) -> None:
        """Pull trials from the shared group queue until it is empty or the slot stops."""
        while not self.stopping:
            try:
                trial = trials.get_nowait()
            except queue.Empty:
                return
            started = time.perf_counter()
            self.log(f"trial={trial['trial_id']} item={trial['task_item_id']} start")
            row = self.execute(trial)
            row["duration_s"] = round(time.perf_counter() - started, 3)
            publish(row)
