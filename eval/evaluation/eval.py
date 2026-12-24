"""Evaluate a policy on the simulation benchmark."""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from eval import SIM_TASK, canonical_task  # noqa: E402
from eval.evaluation.runtime import (  # noqa: E402
    EvaluationLedger,
    EvaluationProgress,
    EvaluationState,
    add_policy_arguments,
    policy_identity,
)
from eval.evaluation.slot import ServiceStopped, Slot  # noqa: E402

EPHEMERAL_PORT_START = 32768


def index_set(value: str, count: int) -> set[int]:
    """Check endpoints before expanding inclusive task ranges such as 0-99,120."""
    indices = set()
    for item in value.split(","):
        first, sep, last = item.strip().partition("-")
        if not first.isdecimal() or (sep and not last.isdecimal()):
            raise SystemExit(f"invalid --task-items entry: {item!r}")
        start, end = int(first), int(last or first)
        if start > end or end >= count:
            raise SystemExit(f"invalid --task-items entry {item!r}: expected ascending indices in 0-{count - 1}")
        indices.update(range(start, end + 1))
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", type=canonical_task, choices=(SIM_TASK,), default=SIM_TASK)
    parser.set_defaults(split="eval")
    parser.add_argument("--action-space", choices=["joint", "ee"], default="joint")
    parser.add_argument("--policy-type", choices=("openpi", "xpolicylab"), default="openpi")
    parser.add_argument("--horizon", type=int, help="maximum actions to execute per RPC (default: whole chunk)")
    parser.add_argument("--policy", default="127.0.0.1:19000", help="host:port, or one comma-separated host:port per GPU")
    add_policy_arguments(parser)
    parser.add_argument("--gpus", default="0", help="comma-separated physical GPU indices")
    parser.add_argument("--name", help="label for this evaluation run (default: task)")
    parser.add_argument("--output", type=Path, help="run directory (default: work_dirs/eval/...)")
    parser.add_argument("--resume", action="store_true", help="continue an existing --output")
    parser.add_argument("--task-items", help="task-item indices, e.g. 0-99,120")
    parser.add_argument("--robots", help="comma-separated SIM robot ids to keep")
    parser.add_argument("--max-trials", type=int, help="keep only the first N trials")
    parser.add_argument("--simulation-seed", type=int, default=0)
    parser.add_argument("--base-port", type=int, default=20000, help="slot k uses base+10k+1..4")
    parser.add_argument("--cpu-affinity", action="store_true", help="pin each slot to a CPU share")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-phase stall timeout (s)")
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--render-profile", default="isaaclab-quality-repeatable")
    args = parser.parse_args()

    args.identity = policy_identity(parser, args)
    args.sim_root = SIM_ROOT
    if args.max_trials is not None and args.max_trials <= 0:
        parser.error("--max-trials must be positive")
    if args.horizon is not None and args.horizon <= 0:
        parser.error("--horizon must be positive")
    if not all(gpu.strip().isdecimal() for gpu in args.gpus.split(",")):
        parser.error("--gpus expects comma-separated nonnegative indices")
    args.gpus = [int(gpu) for gpu in args.gpus.split(",")]
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus must not repeat a GPU")
    args.name = args.name or args.task
    args.policies = None
    if args.policy:
        endpoints = [endpoint.rpartition(":") for endpoint in args.policy.split(",")]
        args.policies = [(host, int(port)) for host, _, port in endpoints]
        if len(args.policies) not in (1, len(args.gpus)):
            parser.error("--policy takes one address or one address per GPU")
    if args.base_port + 10 * len(args.gpus) >= EPHEMERAL_PORT_START:
        parser.error(f"slot ports must stay below the ephemeral range {EPHEMERAL_PORT_START}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output = (args.output or SIM_ROOT / "work_dirs/eval" / args.task / stamp).resolve()
    if args.resume != args.output.exists():
        parser.error("--resume needs an existing --output; a new run needs a fresh one")
    if not args.model:
        print("[eval] No policy identity supplied. This run cannot be resumed.", file=sys.stderr)
    return args


def plan_trials(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    """Expand the SIM-authored catalog into trials with reserved episode and frame indices."""
    from eval.evaluation.task_config import task_catalog

    catalog = task_catalog()
    items = catalog["items"]
    requested = None if args.task_items is None else index_set(args.task_items, len(items))
    robots = None if args.robots is None else {robot.strip() for robot in args.robots.split(",")}
    if robots and (unknown := robots - {item["robot"]["arm"] for item in items}):
        raise SystemExit(f"unknown --robots entries: {sorted(unknown)}")
    skipped = []
    trials, prompts, frame_index = [], {}, 0
    for item in items:
        index = item["task_item_index"]
        if requested is not None and index not in requested:
            continue
        reason = item.get("evaluation_blockers")
        if not reason and robots is not None and item["robot"]["arm"] not in robots:
            reason = "--robots"
        if reason:
            skipped.append(dict(task_item_index=index, task_item_id=item["task_item_id"], reason=reason))
            print(f"[eval] skipping {index} {item['task_item_id']}: {reason}", file=sys.stderr)
            continue
        for layout in range(item["layout_count"]):
            episode = len(trials)
            trials.append(dict(
                trial_id=f"trial-{episode:06d}", task=catalog["config_name"],
                split=catalog["split"], task_item_id=item["task_item_id"],
                task_item_index=item["task_item_index"], scene_id=item["scene_id"],
                prompt=item["prompt"], robot=item["robot"], layout_index=layout,
                layout_uid=item["layout_uids"][layout], episode_index=episode,
                task_index=prompts.setdefault(item["prompt"], len(prompts)),
                global_index_start=frame_index,
                physics_device="cuda:0" if item["requires_gpu_physics"] else "cpu",
            ))
            frame_index += item["max_episode_steps"]
    if args.max_trials is not None and len(trials) > args.max_trials:
        omitted = trials[args.max_trials:]
        print(f"[eval] --max-trials omits {len(omitted)} trials starting at task item "
              f"{omitted[0]['task_item_index']} layout {omitted[0]['layout_index']}", file=sys.stderr)
        trials = trials[:args.max_trials]
    catalog["skipped_items"] = skipped
    if not trials:
        raise SystemExit("no trials selected")
    return catalog, trials


def gpu_uuids(gpus: list[int]) -> dict[int, str]:
    """Resolve physical indices to UUIDs before CUDA applies its own device ordering."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=15
    )
    inventory = {int(index): uuid.strip() for index, uuid in (
        line.split(",", 1) for line in output.splitlines()
    )}
    if unknown := set(gpus) - inventory.keys():
        raise SystemExit(f"unknown GPU indices: {sorted(unknown)}")
    return inventory


def check_ports(slots: list[Slot]) -> None:
    for slot in slots:
        for port in slot.ports.values():
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    sock.bind(("127.0.0.1", port))
                except OSError as error:
                    raise SystemExit(f"slot {slot.index} port {port} is busy: {error}") from error


def build_slots(args: argparse.Namespace) -> list[Slot]:
    uuids = gpu_uuids(args.gpus)
    shares = [None] * len(args.gpus)
    if args.cpu_affinity:
        cpus = sorted(os.sched_getaffinity(0))
        size = len(cpus) // len(args.gpus)
        shares = [cpus[index * size:(index + 1) * size] for index in range(len(args.gpus))]
    policies = args.policies or [None]
    return [
        Slot(index, gpu, uuids[gpu], shares[index], policies[index % len(policies)], args)
        for index, gpu in enumerate(args.gpus)
    ]


class Evaluation:
    """Schedule trial groups onto slots and own every published result."""

    def __init__(self, args: argparse.Namespace, slots: list[Slot], catalog: dict,
                 state: EvaluationState, ledger: EvaluationLedger,
                 progress: EvaluationProgress) -> None:
        self.args = args
        self.slots = slots
        self.catalog = catalog
        self.state = state
        self.ledger = ledger
        self.progress = progress
        self.results: queue.Queue = queue.Queue()

    def publish(self, row: dict) -> None:
        episode = self.ledger.publish(row)
        outcome = (
            "infrastructure_failed" if row["status"] != "completed"
            else "success" if episode["success"] else "model_fail"
        )
        print(
            f"[eval] {episode['trial_id']} {episode['task_item_id']} {outcome} "
            f"stop={episode['stop_reason']} score={episode.get('score')}/"
            f"{episode.get('max_score')} duration={episode['duration_s']:.1f}s",
            flush=True,
        )

    def report(self, status: str, error: str | None = None) -> dict:
        summary = self.ledger.summary(status, error)
        completed = [row for row in self.ledger.rows.values() if row["status"] == "completed"]
        self.progress.update(summary, completed)
        return summary

    def run_group(self, index: int, trials: list[dict]) -> None:
        """Run one robot/physics group on as many slots as it can use."""
        root = self.state.attempt_root / "groups" / f"group_{index:04d}"
        root.mkdir(parents=True)
        manifest = root / "task_manifest.json"
        manifest.write_text(json.dumps(dict(
            version=1, task=self.args.task, split=self.args.split,
            max_episode_steps=self.catalog["max_episode_steps"],
            recording_output_dir=str(self.args.output), trials=trials,
        ), indent=1) + "\n")
        group = dict(root=root, manifest=manifest, robot=trials[0]["robot"],
                     physics_device=trials[0]["physics_device"], trials=trials)
        pending: queue.Queue = queue.Queue()
        for trial in trials:
            pending.put(trial)
        active = self.slots[: len(trials)]
        self.progress.worker_roots = [root / "workers" / f"worker_{s.index:03d}" for s in active]
        print(f"[eval] group {index}: robot={group['robot']['arm']} "
              f"physics={group['physics_device']} trials={len(trials)} slots={len(active)}",
              flush=True)
        errors: list[BaseException] = []

        def work(slot: Slot) -> None:
            try:
                slot.start(group)
                slot.run(pending, self.results.put)
            except ServiceStopped:
                pass
            except BaseException as error:  # noqa: BLE001 - re-raised by the coordinator
                errors.append(error)

        threads = [threading.Thread(target=work, args=(slot,), daemon=True) for slot in active]
        for thread in threads:
            thread.start()
        try:
            while any(thread.is_alive() for thread in threads) or not self.results.empty():
                try:
                    self.publish(self.results.get(timeout=1.0))
                    self.report("running")
                except queue.Empty:
                    if self.progress.due():
                        self.report("running")
                if errors:
                    raise errors[0]
        finally:
            for slot in active:
                slot.stopping = True
                for process in slot.processes:
                    process.terminate()
            for thread in threads:
                thread.join()
            while not self.results.empty():
                self.publish(self.results.get())
            for slot in active:
                slot.stop()
                slot.stopping = False

    def run(self, remaining: list[dict]) -> None:
        groups: dict[tuple, list[dict]] = {}
        for trial in remaining:
            key = (trial["robot"]["arm"], trial["robot"]["base"], trial["physics_device"])
            groups.setdefault(key, []).append(trial)
        for index, trials in enumerate(groups.values()):
            self.run_group(index, trials)


def interrupt(signum: int, _frame: object) -> None:
    raise KeyboardInterrupt(f"received signal {signum}")


def main() -> None:
    args = parse_args()
    from eval.evaluation.task_config import validate_assets

    catalog, trials = plan_trials(args)
    validate_assets(catalog, trials)
    slots = build_slots(args)
    check_ports(slots)
    state = EvaluationState(args.output, args.resume)
    completed = state.prepare(dict(
        **args.identity, skipped_items=catalog["skipped_items"],
        name=args.name, task=args.task, split=args.split, planned=len(trials), trials=trials,
        sim_gpus=args.gpus, simulation_seed=args.simulation_seed,
        action_space=args.action_space, policy_type=args.policy_type, warmup_calls=0,
        extra_state=os.environ.get("EVA_CLIENT_EXTRA_STATE", ""), horizon=args.horizon,
        policy_endpoints=None if args.policies is None else [f"{h}:{p}" for h, p in args.policies],
        render_profile=args.render_profile, sim_root=str(SIM_ROOT),
        config_sha256=catalog["config_sha256"],
        started_at=datetime.now().astimezone().isoformat(),
    ))
    ledger = EvaluationLedger(args.output, len(trials), completed)
    progress = EvaluationProgress(args.output, args.gpus, len(trials), set(completed))
    evaluation = Evaluation(args, slots, catalog, state, ledger, progress)
    signal.signal(signal.SIGTERM, interrupt)
    print(f"[eval] output={args.output} planned={len(trials)} resumed={len(completed)} "
          f"slots={len(slots)}", flush=True)
    status, error = "failed", None
    try:
        evaluation.run([trial for trial in trials if trial["episode_index"] not in completed])
        failed = any(row["status"] != "completed" for row in ledger.rows.values())
        status = "completed_with_errors" if failed else "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
        raise
    finally:
        for slot in slots:
            slot.stop()
        summary = evaluation.report(status, error)
        state.close()
        rate = summary["success_rate"]
        print(f"[eval] {status}: {summary['successes']}/{summary['completed']} succeeded "
              f"(rate={'--' if rate is None else f'{rate:.3f}'}), "
              f"infrastructure_failed={summary['infrastructure_failed']}, "
              f"output={args.output}", flush=True)


if __name__ == "__main__":
    main()
