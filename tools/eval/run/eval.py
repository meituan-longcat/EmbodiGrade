"""Plan evaluation trials and run them in isolated Newton workers."""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime
from hashlib import sha256
from multiprocessing.connection import Connection
from pathlib import Path
from urllib.parse import urlsplit

from bench.core.paths import SUITES, canonical_task_selector, config_file
from tools.agent.core.error import RETRYABLE_PROVIDER_ERRORS, TrialError
from tools.eval.rubrics import RubricSource
from tools.eval.run.error import policy_for
from tools.eval.run.runtime import (
    CLAIM_STALE_TIMEOUT_S,
    DEFAULT_ROBOT_TOOLS,
    PLAN_ENHANCE_DEPTH,
    EvaluationLedger,
    EvaluationProgress,
    EvaluationState,
    recover_interrupted,
)
from tools.eval.run.seed import CUBLAS_WORKSPACE_CONFIG

SIM_ROOT = Path(__file__).resolve().parents[3]
EVAL_ROOT = SIM_ROOT / "logs/eval"
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
UNSAFE_SUBJECT = re.compile(r"[^A-Za-z0-9._-]+")
EVAL_MAX_ATTEMPTS = 2
EVAL_PROVIDER_MAX_ATTEMPTS = 5


class ServiceStopped(Exception):
    """Coordinator interrupted a worker."""


class Slot:
    def __init__(self, index, gpu, gpu_uuid, cpus, policy, settings):
        self.index, self.gpu, self.gpu_uuid = index, gpu, gpu_uuid
        self.cpus, self.policy, self.settings = cpus, policy, settings
        self.process = self.channel = None
        self.stopping = False
        self.lifecycle = threading.Lock()

    def start(self, group):
        self.root = group["root"] / "workers" / f"worker_{self.index:03d}"
        self.root.mkdir(parents=True)

    def launch(self):
        args = self.settings
        environment = dict(
            os.environ,
            PYTHONPATH=str(args.sim_root),
            CUDA_VISIBLE_DEVICES=self.gpu_uuid,
            PYTHONHASHSEED=str(args.simulation_seed),
            CUBLAS_WORKSPACE_CONFIG=CUBLAS_WORKSPACE_CONFIG,
        )
        parent, child = socket.socketpair()
        with parent, child, (self.root / "worker.log").open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--worker-fd", str(child.fileno())],
                pass_fds=(child.fileno(),),
                start_new_session=True,
                cwd=args.sim_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            self.channel = Connection(parent.detach())
        self.channel.send((args, self.cpus, self.policy))

    def run(self, pending, publish, stop_requested, claim_trial=None, release_claim=None):
        while not self.stopping and not stop_requested.is_set():
            try:
                trial = pending.get_nowait()
            except queue.Empty:
                break
            episode = trial["episode_index"]
            if claim_trial is not None and not claim_trial(trial):
                continue
            published = False
            try:
                started = time.monotonic()
                row = self.execute(trial)
                fatal = policy_for(row["error_type"]).stop_run
                if fatal:
                    stop_requested.set()
                publish(dict(row, worker_index=self.index, duration_s=time.monotonic() - started))
                published = True
                if fatal:
                    return
            finally:
                if not published and release_claim is not None:
                    release_claim(episode)

    def execute(self, trial):
        attempt_paths = []
        attempt = 0
        while True:
            attempt += 1
            path = None
            last_frame = 0
            try:
                with self.lifecycle:
                    if self.stopping:
                        raise ServiceStopped
                    if self.process is None:
                        self.launch()
                self.channel.send(trial)
                timeout = self.settings.startup_timeout
                while self.channel.poll(timeout):
                    message = self.channel.recv()
                    if isinstance(message, Path):
                        path = message
                        attempt_paths.append(str(path.relative_to(self.settings.output)))
                    elif isinstance(message, int):  # activity with the latest recorded control frame
                        last_frame = message
                        timeout = self.settings.timeout
                    elif message is None:  # The worker owns the policy receive deadline.
                        timeout = None
                    elif isinstance(message, tuple):
                        raise TrialError(*message)
                    else:
                        return dict(trial, **message, attempt_count=attempt, attempt_paths=attempt_paths)
                raise TrialError("worker_timeout", f"no worker progress for {timeout}s")
            except (OSError, EOFError, TrialError) as exc:
                fatal = isinstance(exc, TrialError) and policy_for(exc.error_type).stop_run
                returncode = None if fatal else self.stop()
                if self.stopping or returncode in (-signal.SIGTERM, -signal.SIGINT):
                    failure = TrialError("interrupted", "evaluation interrupted")
                elif isinstance(exc, TrialError):
                    failure = exc
                else:
                    message = f"{type(exc).__name__}: {exc}"
                    if returncode is not None and returncode < 0:
                        message += f" (worker signal {signal.Signals(-returncode).name})"
                    failure = TrialError("worker_crash", message)
                print(
                    f"[slot {self.index}] {trial['trial_id']} attempt {attempt} "
                    f"{failure.error_type}: {failure}",
                    flush=True,
                )
                if path is not None:
                    recover_interrupted(path, failure, last_frame)
                if not policy_for(failure.error_type).retry:
                    break
                max_attempts = (
                    EVAL_PROVIDER_MAX_ATTEMPTS
                    if failure.error_type in RETRYABLE_PROVIDER_ERRORS
                    else EVAL_MAX_ATTEMPTS
                )
                if attempt >= max_attempts:
                    break
        return dict(
            trial,
            status="infrastructure_failed" if policy_for(failure.error_type).retry else "invalid",
            error_type=failure.error_type,
            error=str(failure),
            reward_valid=False,
            result=None,
            recording=None,
            attempt_count=attempt,
            attempt_paths=attempt_paths,
        )

    def interrupt(self):
        self.stopping = True
        with self.lifecycle:
            if self.process is not None:
                self.process.terminate()

    def stop(self):
        with self.lifecycle:
            return self._stop()

    def _stop(self):
        returncode = None
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            returncode = self.process.returncode
            self.process = None
        return returncode


def evaluation_config_file(task: str, split: str) -> Path:
    """Resolve a task package or a benchmark suite name."""
    return config_file(SUITES, task, split=split).resolve()


def evaluation_config_path(path: Path) -> str:
    """Use the authored task ID or suite name as the evaluation identity."""
    return tomllib.loads(path.read_text())["task"]["id"] if path.suffix == ".toml" else path.stem


def evaluation_run_directory(
    config: str,
    *,
    harness: str | None = None,
    model: str | None = None,
    name: str | None = None,
    endpoint: str | None = None,
    root: Path = EVAL_ROOT,
) -> Path:
    """Allocate the name of a new run under the given archive root."""
    if harness:
        subject = f"{harness}_{model}"
    else:
        if not name:
            url = urlsplit(endpoint or "")
            if not url.hostname:
                raise ValueError("An unnamed policy needs an endpoint with a host")
            port = url.port if url.port is not None else (443 if url.scheme in {"wss", "https"} else 80)
            name = f"{url.hostname}_{port}"
        subject = f"policy_{name}"
    return root / config / UNSAFE_SUBJECT.sub("_", subject) / datetime.now().strftime(RUN_TIMESTAMP_FORMAT)


def evaluation_run_subject(directory: Path, task: str | None, split: str, harness: str) -> str | None:
    """Read the subject from a run directory that uses the standard archive layout."""
    subject = directory.parent.name
    if (
        task
        and subject.startswith(("policy_", f"{harness}_"))
        and UNSAFE_SUBJECT.search(subject) is None
        and re.fullmatch(r"[0-9]{8}_[0-9]{6}", directory.name)
    ):
        try:
            config = Path(evaluation_config_path(evaluation_config_file(task, split)))
        except FileNotFoundError:
            return None
        archive_config = Path(*directory.parent.parent.parts[-len(config.parts) :])
        if canonical_task_selector(archive_config.as_posix()) == config.as_posix():
            return subject
    return None


def plan_trials(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    """Expand the SIM-authored catalog into trials with reserved episode and frame indices."""
    # Keep task package expansion and USD validation out of the coordinator process.
    catalog = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "tools.eval.run.task_config",
                "--task",
                args.task,
                "--split",
                args.split,
            ],
            cwd=SIM_ROOT,
            env=dict(os.environ, PYTHONPATH=str(SIM_ROOT)),
            text=True,
        )
    )
    items = catalog["items"]
    if args.task_items is not None:
        for selection in args.task_items:
            if selection.stop > len(items):
                raise SystemExit(
                    f"--task-items index {selection.stop - 1} out of range (valid 0-{len(items) - 1})"
                )
        requested = {index for selection in args.task_items for index in selection}
        items = [item for item in items if item["task_item_index"] in requested]
    robots = None if args.robots is None else set(args.robots.split(","))
    catalog["skipped"] = []

    def skip(item, reason):
        index, name = item["task_item_index"], item["task_item_id"]
        catalog["skipped"].append(dict(task_item_index=index, task_item_id=name, reason=reason))
        print(f"[eval] skipped item {index} ({name}) {reason}", file=sys.stderr, flush=True)

    trials, prompts, spans = [], {}, []
    for item in items:
        if blockers := item.get("evaluation_blockers"):
            skip(item, f"blocked by {blockers}")
            continue
        if robots is not None and item["robot"]["preset"] not in robots:
            skip(item, f"robot {item['robot']['preset']} excluded by --robots")
            continue
        if args.max_trials is not None and len(trials) >= args.max_trials:
            skip(item, "excluded by --max-trials")
            continue
        depth = (
            item["depth"]
            if args.robot_tools == DEFAULT_ROBOT_TOOLS
            else args.robot_tools == PLAN_ENHANCE_DEPTH
        )
        for layout in range(item["layout_count"]):
            episode = len(trials)
            limit = item["max_sim_steps"]
            steps = args.max_sim_steps or (limit if limit is not None and limit > 0 else None)
            trials.append(
                dict(
                    trial_id=f"trial-{episode:06d}",
                    task=catalog["config_name"],
                    split=catalog["split"],
                    task_item_id=item["task_item_id"],
                    task_item_index=item["task_item_index"],
                    scene_id=item["scene_id"],
                    prompt=item["prompt"],
                    robot=item["robot"],
                    layout_index=layout,
                    layout_uid=item["layout_uids"][layout],
                    episode_index=episode,
                    task_index=prompts.setdefault(item["prompt"], len(prompts)),
                    global_index_start=0,
                    max_sim_steps=steps,
                    recording_settings=item["recording_settings"],
                    max_inference_steps=args.max_inference_steps or item["max_inference_steps"],
                    depth=depth,
                    physics_device="cuda:0",
                    control_hz=item["control_hz"],
                    physics_hz=item["physics_hz"],
                )
            )
            spans.append(steps)
    trials = trials[: args.max_trials]
    spans = spans[: len(trials)]
    if not trials:
        raise SystemExit("no trials selected")
    if None in spans:
        # Each unbounded run interleaves episode frames in disjoint global index sequences.
        for episode, trial in enumerate(trials):
            trial.update(global_index_start=episode, global_index_stride=len(trials))
    else:
        start = 0
        for trial, span in zip(trials, spans, strict=True):
            trial["global_index_start"] = start
            start += span
    catalog["max_sim_steps"] = None if None in spans else max(spans)
    return catalog, trials


def task_records(items: list[dict], trials: list[dict]) -> dict[int, dict]:
    """Record prompts and hashes for the selected tasks' configuration, scoring and reference images."""
    records = {}
    hashes = {}
    for index in dict.fromkeys(trial["task_item_index"] for trial in trials):
        item = items[index]
        path = item["reference_image"]
        if path is not None and path not in hashes:
            hashes[path] = sha256(Path(path).read_bytes()).hexdigest()
        records[index] = dict(
            task_item_index=index,
            task_item_id=item["task_item_id"],
            prompt=item["prompt"],
            config_sha256=item["config_sha256"],
            rubrics_sha256=item["rubrics_sha256"],
            reference_image_sha256=hashes.get(path),
        )
    return records


def gpu_uuids(gpus: list[int]) -> dict[int, str]:
    """Resolve physical indices to UUIDs before CUDA applies its own device ordering."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=15
    )
    inventory = {
        int(index): uuid.strip() for index, uuid in (line.split(",", 1) for line in output.splitlines())
    }
    if unknown := set(gpus) - inventory.keys():
        raise SystemExit(f"unknown GPU indices: {sorted(unknown)}")
    return inventory


def build_slots(args: argparse.Namespace) -> list[Slot]:
    uuids = gpu_uuids(args.gpus)
    shares = [None] * args.parallel
    if args.cpu_affinity:
        cpus = sorted(os.sched_getaffinity(0))
        size = len(cpus) // args.parallel
        shares = [cpus[index * size : (index + 1) * size] for index in range(args.parallel)]
    return [
        Slot(index, gpu, uuids[gpu], shares[index], args.policies[index % len(args.policies)], args)
        for index, gpu in enumerate(args.gpus[index % len(args.gpus)] for index in range(args.parallel))
    ]


def git_commit(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


class Evaluation:
    """Schedule trial groups onto slots and own every published result."""

    def __init__(
        self,
        args: argparse.Namespace,
        slots: list[Slot],
        catalog: dict,
        state: EvaluationState,
        ledger: EvaluationLedger,
        progress: EvaluationProgress,
    ) -> None:
        self.args = args
        self.slots = slots
        self.catalog = catalog
        self.state = state
        self.ledger = ledger
        self.progress = progress
        self.results: queue.SimpleQueue = queue.SimpleQueue()
        self.interrupted = False

    def interrupt(self, _signum: int, _frame: object) -> None:
        self.interrupted = True
        self.results.put(None)

    def claim_trial(self, trial: dict) -> bool:
        """Atomically claim one episode, skipping if already running elsewhere or completed."""
        attempt = self.state.claims.try_claim(trial)
        if not attempt.acquired:
            holder = attempt.claim or {}
            print(
                f"[eval] {trial['trial_id']} {trial['task_item_id']} "
                f"skipped (running on {holder.get('host', 'unknown')} pid={holder.get('pid', '?')})",
                flush=True,
            )
            return False
        if attempt.reclaimed is not None:
            print(
                f"[eval] {trial['trial_id']} {trial['task_item_id']} "
                f"reclaimed stale claim (was host={attempt.reclaimed.get('host', 'unknown')} "
                f"pid={attempt.reclaimed.get('pid', '?')})",
                flush=True,
            )
        if self.ledger.is_recorded_and_kept(trial["episode_index"], self.state.filter_error_types):
            self.state.claims.release(trial["episode_index"])
            print(
                f"[eval] {trial['trial_id']} {trial['task_item_id']} skipped (already completed)",
                flush=True,
            )
            return False
        return True

    def run(self, remaining: list[dict]) -> None:
        if not remaining:
            return
        self.state.claims.start_heartbeat()
        try:
            groups: dict[tuple, list[dict]] = {}
            for trial in remaining:
                key = (trial["robot"]["preset"], trial["physics_device"])
                groups.setdefault(key, []).append(trial)
            for index, trials in enumerate(groups.values()):
                if self.interrupted:
                    break
                self.run_group(index, trials)
        finally:
            self.state.claims.stop_heartbeat()
            self.state.claims.release_all()

    def run_group(self, index: int, trials: list[dict]) -> None:
        """Run one robot/physics group on as many slots as it can use."""
        root = self.state.attempt_root / "groups" / f"group_{index:04d}"
        root.mkdir(parents=True)
        manifest = root / "task_manifest.json"
        manifest.write_text(
            json.dumps(
                dict(
                    version=1,
                    task=self.args.task,
                    split=self.args.split,
                    max_sim_steps=self.catalog["max_sim_steps"],
                    recording_output_dir=str(self.args.output),
                    trials=trials,
                ),
                indent=1,
            )
            + "\n"
        )
        group = dict(
            root=root,
            manifest=manifest,
            robot=trials[0]["robot"],
            physics_device=trials[0]["physics_device"],
            trials=trials,
        )
        pending: queue.Queue = queue.Queue()
        for trial in trials:
            pending.put(trial)
        active = self.slots[: len(trials)]
        self.progress.worker_roots = [root / "workers" / f"worker_{s.index:03d}" for s in active]
        print(
            f"[eval] group {index}: robot={group['robot']['preset']} "
            f"physics={group['physics_device']} trials={len(trials)} slots={len(active)}",
            flush=True,
        )
        errors: list[BaseException] = []
        stop_requested = threading.Event()

        def work(slot: Slot) -> None:
            try:
                slot.start(group)
                slot.run(
                    pending,
                    self.results.put,
                    stop_requested,
                    claim_trial=self.claim_trial,
                    release_claim=self.state.claims.release,
                )
            except ServiceStopped:
                pass
            except BaseException as error:  # noqa: BLE001 - re-raised by the coordinator
                errors.append(error)

        threads = [threading.Thread(target=work, args=(slot,), daemon=True) for slot in active]
        for thread in threads:
            thread.start()
        try:
            while not self.interrupted and (
                any(thread.is_alive() for thread in threads) or not self.results.empty()
            ):
                try:
                    row = self.results.get(timeout=1.0)
                    if row is None:
                        break
                    self.publish(row)
                    if policy_for(row["error_type"]).stop_run:
                        raise TrialError(row["error_type"], f"{row['error_type']}: {row['error']}")
                    self.report("running")
                except queue.Empty:
                    if self.progress.due():
                        self.report("running")
                if errors:
                    raise errors[0]
        finally:
            for slot, thread in zip(active, threads, strict=True):
                if thread.is_alive():
                    slot.interrupt()
            for thread in threads:
                thread.join()
            while not self.results.empty():
                if (row := self.results.get()) is not None:
                    self.publish(row)
            self.state.claims.release_all()
            for slot in active:
                slot.stop()
                slot.stopping = False
        if errors:
            raise errors[0]

    def publish(self, row: dict) -> None:
        try:
            episode = self.ledger.publish(row)
        finally:
            self.state.claims.release(row["episode_index"])
        outcome = (
            row["status"] if not row["reward_valid"] else "success" if episode["success"] else "model_fail"
        )
        print(
            f"[eval] {episode['trial_id']} {episode['task_item_id']} {outcome} "
            f"stop={episode['stop_reason']} error_type={episode.get('error_type')} "
            f"score={episode.get('score')}/{episode.get('max_score')} duration={episode['duration_s']:.1f}s",
            flush=True,
        )

    def report(self, status: str, error: str | None = None) -> dict:
        summary = self.ledger.summary(status, error)
        completed = [row for row in self.ledger.rows.values() if row["reward_valid"]]
        self.progress.update(summary, completed)
        return summary


def evaluate(args: argparse.Namespace) -> int:
    catalog, trials = plan_trials(args)
    args.overflow_indices = (
        (sum(trial["max_sim_steps"] for trial in trials), len(trials))
        if catalog["max_sim_steps"] is not None
        else None
    )
    args.task_records = task_records(catalog["items"], trials)
    args.scoring_tree = RubricSource.read(SIM_ROOT).tree
    slots = build_slots(args)
    state = EvaluationState(
        args.output,
        args.resume,
        args.filter_error_type,
        claim_stale_timeout_s=getattr(args, "claim_stale_timeout", CLAIM_STALE_TIMEOUT_S),
    )
    completed = state.prepare(
        dict(
            name=args.name,
            attempt_id=getattr(args, "attempt_id", None),
            task=args.task,
            model=args.model,
            split=args.split,
            planned=len(trials),
            tasks=list(args.task_records.values()),
            skipped=catalog["skipped"],
            scoring_tree=args.scoring_tree,
            trials=trials,
            sim_gpus=args.gpus,
            simulation_seed=args.simulation_seed,
            protocol=args.protocol,
            robot_tools=args.robot_tools,
            max_inference_steps=args.max_inference_steps,
            max_sim_steps=args.max_sim_steps,
            policy_endpoints=args.policies,
            policy_id=args.policy_id,
            render_profile=args.render_profile,
            sim_root=str(SIM_ROOT),
            sim_commit=git_commit(SIM_ROOT),
            started_at=datetime.now().astimezone().isoformat(),
            **({"agent": args.agent_metadata} if args.agent_metadata is not None else {}),
        )
    )
    ledger = EvaluationLedger(args.output, len(trials), completed)
    progress = EvaluationProgress(args.output, args.gpus, len(trials), set(completed))
    evaluation = Evaluation(args, slots, catalog, state, ledger, progress)
    signal.signal(signal.SIGTERM, evaluation.interrupt)
    signal.signal(signal.SIGINT, evaluation.interrupt)
    active_claims = state.claims.active_claims(exclude_self=True)
    print(
        f"[eval] output={args.output} planned={len(trials)} resumed={len(completed)} "
        f"active={len(active_claims)} slots={len(slots)}",
        flush=True,
    )
    status, error = "failed", None
    try:
        evaluation.run([trial for trial in trials if trial["episode_index"] not in completed])
        ledger.sync()
        other_active = state.claims.active_claims(exclude_self=True)
        if evaluation.interrupted:
            status = "running" if other_active else "interrupted"
            raise SystemExit(128 + signal.SIGINT)
        if len(ledger.rows) != len(trials):
            if other_active:
                status = "running"
                print(
                    f"[eval] no more unclaimed trials; "
                    f"{len(other_active)} trial(s) still running in other runner(s)",
                    flush=True,
                )
            else:
                raise RuntimeError("evaluation stopped before all planned trials were recorded")
        else:
            failed = any(not row["reward_valid"] for row in ledger.rows.values())
            status = "completed_with_errors" if failed else "completed"
    except Exception as caught:
        error = f"{type(caught).__name__}: {caught}"
        raise
    finally:
        for slot in slots:
            slot.stop()
        summary = evaluation.report(status, error)
        state.close()
        rate = summary["success_rate"]
        print(
            f"[eval] {status}: {summary['successes']}/{summary['completed']} succeeded "
            f"(rate={'--' if rate is None else f'{rate:.3f}'}), "
            f"infrastructure_failed={summary['infrastructure_failed']}, "
            f"output={args.output}",
            flush=True,
        )

    return int(status == "completed_with_errors")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-fd":
        with Connection(int(sys.argv[2])) as connection:
            args, cpus, policy = connection.recv()
            if cpus:
                os.sched_setaffinity(0, cpus)
            source = RubricSource.read(args.sim_root)
            from tools.eval.run.worker import worker  # noqa: PLC0415 (a) Load Newton only in the worker.

            worker(connection, args, policy, source)
    elif len(sys.argv) == 3 and sys.argv[1] == "--engine-fd":
        with Connection(int(sys.argv[2])) as connection:
            options = connection.recv()
        try:
            result = evaluate(options)
        except (OSError, RuntimeError, ValueError, SystemExit) as error:
            if isinstance(error, SystemExit) and error.code == 128 + signal.SIGINT:
                raise
            print(f"[eval] {error}", file=sys.stderr)
            raise SystemExit(2) from error
        raise SystemExit(result)
