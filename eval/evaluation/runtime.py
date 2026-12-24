"""Evaluation bookkeeping: task scores, progress telemetry, resumable state and diagnostics."""
from __future__ import annotations

import fcntl
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from eval import canonical_task

PROGRESS_INTERVAL_S = 30.0
POLICY_IDENTITY_FIELDS = ("model", "checkpoint_id", "normalization_id")


def add_policy_arguments(parser):
    group = parser.add_argument_group(
        "policy identity", "Declare all three values for the policy served by every endpoint. "
        "They are recorded in run.json and required for closed-loop resume."
    )
    group.add_argument("--model", type=str.strip, help="served model name")
    group.add_argument("--checkpoint-id", type=str.strip, help="immutable ID of the serving checkpoint")
    group.add_argument("--normalization-id", type=str.strip,
                       help="immutable ID or digest of the normalization data, or 'none' if unused")


def policy_identity(parser, args):
    identity = {key: getattr(args, key) for key in POLICY_IDENTITY_FIELDS}
    if getattr(args, "resume", False) or any(value is not None for value in identity.values()):
        if not all(identity.values()):
            parser.error("supply --model, --checkpoint-id and --normalization-id together")
    return identity


def task_metrics(task_result: dict) -> dict:
    """Score historical milestones plus the distinct final success condition equally."""
    success = task_result["success"] is True
    milestones = task_result.get("milestones", [])
    milestones_completed = sum(milestone["success"] is True for milestone in milestones)
    # Historical closed/place milestones do not prove the current stable final condition.
    scored_subtasks = [dict(milestone) for milestone in milestones]
    scored_subtasks.append(dict(name="final_success", success=success))
    score = milestones_completed + int(success)
    max_score = len(scored_subtasks)
    return dict(
        success=success,
        normalized_score=score / max_score,
        score=score,
        max_score=max_score,
        subtasks_completed=score,
        subtasks_total=max_score,
        milestones_completed=milestones_completed,
        milestones_total=len(milestones),
        has_subtasks=bool(milestones),
        score_source="milestones_with_final_success" if milestones else "episode_success",
        scored_subtasks=scored_subtasks,
    )


class EvaluationProgress:
    """Publish periodic progress.json / performance.jsonl samples for the coordinator."""

    def __init__(
        self, output: Path, gpu_ids: list[int], planned: int, resumed: set[int]
    ) -> None:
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
            row
            for row in completed
            if row["episode_index"] not in self.resume_completed_episode_indices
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
            reported_milestones_completed=sum(score["milestones_completed"] for score in scores),
            reported_milestones_total=sum(score["milestones_total"] for score in scores),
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
        for root in self.worker_roots:
            log = root / "logs/inference.jsonl"
            if not log.exists():
                continue
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 2048))
                samples = stream.read().splitlines(keepends=True)
            for line in reversed(samples):
                if line.startswith(b"{") and line.endswith(b"\n"):
                    latency[root.name] = 1000 * json.loads(line)["duration_s"]
                    break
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
            with (self.output / "performance.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(status=summary["status"], **progress)) + "\n")
            temporary = self.output / "progress.json.tmp"
            temporary.write_text(
                json.dumps(dict(status=summary["status"], **progress), indent=2) + "\n"
            )
            temporary.replace(self.output / "progress.json")
            eta = (
                "--"
                if progress["eta_s"] is None
                else str(timedelta(seconds=round(progress["eta_s"])))
            )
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


class EvaluationState:
    """Hold the run lock until close; keep new worker logs in attempt_root."""

    def __init__(self, root: Path, resume: bool) -> None:
        self.root = root.resolve()
        self.resume = resume
        self.attempt_root = self.root
        self._lock = None

    def prepare(self, manifest: dict) -> dict[int, dict]:
        """Validate run identity and return the latest intact completed episodes."""
        if self._lock is not None:
            raise RuntimeError("EvaluationState.prepare was already called")
        if not self.resume:
            self.root.mkdir(parents=True)
        self._lock = (self.root / ".evaluation.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.close()
            raise RuntimeError(f"Evaluation run is already locked: {self.root}") from error

        try:
            return self._prepare_locked(manifest)
        except BaseException:
            self.close()
            raise

    def _prepare_locked(self, manifest: dict) -> dict[int, dict]:
        trials = {trial["episode_index"]: trial for trial in manifest["trials"]}
        if len(trials) != len(manifest["trials"]):
            raise ValueError("Manifest contains duplicate episode_index values")
        completed = {}
        if self.resume:
            previous = json.loads((self.root / "run.json").read_text())
            for key in POLICY_IDENTITY_FIELDS:
                value = manifest.get(key)
                if not isinstance(value, str) or not value.strip() or previous.get(key) != value:
                    raise ValueError(f"Resume requires the same recorded {key}. Use a fresh --output.")
            if canonical_task(previous.get("task", "")) != manifest["task"]:
                raise ValueError("Resume manifest differs in task")
            for key in ("split", "simulation_seed", "action_space", "policy_type", "extra_state",
                        "warmup_calls", "horizon", "render_profile", "config_sha256"):
                if key not in previous or previous[key] != manifest[key]:
                    raise ValueError(f"Resume manifest differs in {key}")
            previous_trials = {
                trial["episode_index"]: {**trial, "task": canonical_task(trial["task"])}
                for trial in previous["trials"]
            }
            if len(previous_trials) != len(previous["trials"]) or previous_trials != trials:
                raise ValueError("Resume manifest differs in trial identities or indices")
            completed = self._completed(trials)
            number = 1
            while (self.root / "attempts" / f"resume_{number:04d}").exists():
                number += 1
            self.attempt_root = self.root / "attempts" / f"resume_{number:04d}"
            self.attempt_root.mkdir(parents=True)
        manifest["host_ips"] = subprocess.check_output(["hostname", "-I"], text=True).split()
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
            }
            with (self.root / "resume_history.jsonl").open("a") as stream:
                stream.write(json.dumps(metadata) + "\n")
            pending_manifest = self.attempt_root / "run.next.json"
            with pending_manifest.open("x") as stream:
                json.dump(manifest, stream, indent=2)
                stream.write("\n")
            pending_manifest.replace(self.root / "run.json")
            self._publish_completed(completed)
        return completed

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

    def _completed(self, trials: dict[int, dict]) -> dict[int, dict]:
        """Replay the single-writer episode ledger, with the last record winning."""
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
                    row["task"] = canonical_task(row["task"])
                    episode = row["episode_index"]
                    if episode not in trials or any(
                        row[key] != trials[episode][key] for key in TRIAL_IDENTITY_FIELDS
                    ):
                        raise ValueError(f"Trial identity mismatch in {journal}: episode {episode}")
                    latest[episode] = row
        completed = {}
        for episode, row in latest.items():
            recording = row.get("recording") or {}
            if row["status"] != "completed" or recording.get("status") != "saved":
                continue
            data_path = recording.get("data_path")
            videos = recording.get("video_paths")
            if (
                data_path
                and videos
                and all((self.root / path).is_file() for path in (data_path, *videos.values()))
            ):
                completed[episode] = {**row, **task_metrics(row["result"]["task_result"])}
        return completed

    def close(self) -> None:
        """Release this coordinator's lock without deleting any run artifacts."""
        if self._lock is not None:
            self._lock.close()
            self._lock = None


def append_trial(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class ProcessDiagnostics:
    """Retain one immutable evidence file for each observed child failure."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.failure_index = 0

    def capture(
        self,
        failed: subprocess.Popen,
        processes: list[subprocess.Popen],
        details: dict,
        reason: str,
    ) -> Path:
        """Request stacks only from live SIM children with matching registration."""
        records = []
        for process in processes:
            detail = details[process.pid]
            record = dict(detail, returncode=process.poll(), proc={})
            for name in ("wchan", "status", "stack"):
                try:
                    with Path(f"/proc/{process.pid}/{name}").open() as stream:
                        record["proc"][name] = stream.read(4096)
                except OSError as error:
                    record["proc"][name] = {"error": str(error)}
            if detail["role"] == "sim" and record["returncode"] is None:
                try:
                    with Path(detail["diagnostics_file"]).open() as stream:
                        registered_pid = int(stream.read(64))
                    if registered_pid != process.pid:
                        record["stack_dump"] = "skipped: registration PID mismatch"
                    elif process.poll() is None:
                        process.send_signal(signal.SIGUSR1)
                        record["stack_dump"] = "SIGUSR1 requested; see SIM log"
                    else:
                        record["stack_dump"] = "skipped: SIM exited before signal"
                except (OSError, ValueError) as error:
                    record["stack_dump"] = f"failed: {error}"
            records.append(record)
        time.sleep(0.2)
        failure = dict(
            observed_at=datetime.now(UTC).isoformat(),
            failed_pid=failed.pid,
            failed_role=details[failed.pid]["role"],
            returncode=failed.returncode,
            reason=reason,
            processes=records,
        )
        path = self.output / f"failure_{self.failure_index:04d}.json"
        self.failure_index += 1
        with path.open("x", encoding="utf-8") as stream:
            json.dump(failure, stream, indent=2)
            stream.write("\n")
        return path


class EvaluationLedger:
    """Single writer of meta/episode.jsonl and the atomically replaced summary.json."""

    def __init__(self, root: Path, planned: int, rows: dict[int, dict]) -> None:
        self.root = root
        self.planned = planned
        self.rows = dict(rows)
        self.path = root / "meta/episode.jsonl"
        self.path.parent.mkdir(exist_ok=True)
        self.path.touch()

    def publish(self, row: dict) -> dict:
        """Score one worker result, flatten its recording fields and append it durably."""
        result = row["result"]
        if row["status"] == "completed":
            row.update(task_metrics(result["task_result"]))
        episode = {
            **(row["recording"] or {}),
            **row,
            "stop_reason": None if result is None else result["stop_reason"],
            "milestones": [] if result is None else result["task_result"].get("milestones", []),
        }
        append_trial(self.path, episode)
        self.rows[episode["episode_index"]] = episode
        return episode

    def summary(self, status: str, error: str | None = None) -> dict:
        """Write and return the aggregate over every recorded episode."""
        rows = list(self.rows.values())
        completed = [row for row in rows if row["status"] == "completed"]
        successes = sum(row["success"] is True for row in completed)
        scores = [row["normalized_score"] for row in completed]
        summary = dict(
            status=status,
            planned=self.planned,
            recorded=len(rows),
            completed=len(completed),
            successes=successes,
            model_failed=len(completed) - successes,
            infrastructure_failed=sum(row["status"] == "infrastructure_failed" for row in rows),
            success_rate=successes / len(completed) if completed else None,
            average_normalized_score=sum(scores) / len(scores) if scores else None,
            scored=len(scores),
        )
        if error is not None:
            summary["error"] = error
        temporary = self.root / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(self.root / "summary.json")
        return summary
