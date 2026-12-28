"""Evaluate a WebSocket policy, external MCP agent or sandboxed SDK agent on EmbodiGrade tasks."""

import argparse
import asyncio
import json
import os
import re
import sys
from ipaddress import IPv4Address
from pathlib import Path

from bench.core.paths import canonical_task_selector
from tools.agent.core.sandbox import RUNTIMES
from tools.agent.core.transcript import restore_transcript
from tools.agent.harness.replay import TRAJECTORY_FILE
from tools.eval.run.error import ERROR_POLICIES
from tools.eval.run.eval import (
    EVAL_ROOT,
    SIM_ROOT,
    evaluate,
    evaluation_config_file,
    evaluation_config_path,
    evaluation_run_directory,
)
from tools.eval.run.runtime import (
    CLAIM_STALE_TIMEOUT_S,
    DEFAULT_ROBOT_TOOLS,
    MCP_PROTOCOL,
    PLAN_ENHANCE,
    PLAN_ENHANCE_DEPTH,
    POLICY_PROTOCOL,
)


def main() -> int:
    if sys.argv[1:2] == ["restore-transcript"]:
        parser = argparse.ArgumentParser(description=restore_transcript.__doc__)
        parser.add_argument("transcript", type=Path)
        parser.add_argument("--fragments", action="store_true")
        options = parser.parse_args(sys.argv[2:])
        for row in restore_transcript(options.transcript, options.fragments):
            print(json.dumps(row, ensure_ascii=False))
        return 0

    options = parse_args()
    if options.harness:
        from tools.eval.agent.agent import run_agent  # noqa: PLC0415 (b) SDK agents only.

        return asyncio.run(run_agent(options))
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(key, None)
    return evaluate(options)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policy", help="ws(s):// URL, shared or comma-separated per GPU")
    mode.add_argument("--harness", choices=RUNTIMES, help="SDK agent CLI")
    mode.add_argument("--agent-endpoint", help="HTTP listener for an externally managed agent")
    parser.add_argument(
        "--mcp-host",
        type=IPv4Address,
        help="bind and advertise this evaluator IPv4 address for remote agent callbacks and inline images",
    )
    parser.add_argument("--task", "--config", help="benchmark suite name or task package")
    parser.add_argument("--split", default="eval")
    parser.add_argument("--model", type=str.strip, help="agent model ID or policy label")
    parser.add_argument(
        "--task-items", "--episodes", type=index_ranges, help="zero-based task indices, e.g. 0-4,12"
    )
    parser.add_argument("--gpus", help="comma-separated physical GPU indices (required for evaluation)")
    parser.add_argument("--parallel", type=int, help="worker count, distributed across the listed GPUs")
    parser.add_argument(
        "--output",
        "--out",
        type=Path,
        help=f"exact run directory (default under {EVAL_ROOT.relative_to(SIM_ROOT)}/)",
    )
    parser.add_argument("--resume", action="store_true", help="continue or join an existing run in parallel")
    parser.add_argument(
        "--filter-error-type",
        action="append",
        default=[],
        choices=sorted(ERROR_POLICIES.keys() - {None}),
        help="on resume, replace episodes with this error type (repeatable)",
    )
    parser.add_argument("--max-trials", type=int, help="keep only the first N trials")
    parser.add_argument("--max-inference-steps", type=int, help="override the task inference budget")
    parser.add_argument("--max-sim-steps", type=int, help="cap each episode at this many control frames")
    parser.add_argument(
        "--robot-tools",
        choices=("minimal", DEFAULT_ROBOT_TOOLS, "minimal+plan-self", PLAN_ENHANCE, PLAN_ENHANCE_DEPTH),
        help="robot tool configuration (default: standard, or the recorded setting on resume)",
    )
    parser.add_argument("--timeout", type=float, default=600.0, help="worker inactivity timeout (s)")
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument(
        "--claim-stale-timeout",
        type=float,
        default=CLAIM_STALE_TIMEOUT_S,
        help="seconds without heartbeat before a remote episode claim is considered stale",
    )
    parser.add_argument("--render-profile", default="isaaclab-quality-repeatable")
    parser.add_argument(
        "--simulation-seed", type=int, help="physics seed, defaulting to the reference seed or 0"
    )
    parser.add_argument("--name", help="run label (default: task)")
    parser.add_argument("--policy-id", help="stable policy identity for resuming with a new local URL")
    parser.add_argument("--agent-metadata", type=json.loads, help="external agent metadata as JSON")
    parser.add_argument("--robots", help="comma-separated SIM robot ids to keep")
    parser.add_argument("--cpu-affinity", action="store_true", help="pin each slot to a CPU share")
    agent = parser.add_argument_group("SDK agent options")
    agent.add_argument("--provider", help="model family file name, inferred from --model by default")
    agent.add_argument("--effort", help="reasoning effort, defaulting to the model's configured effort")
    agent.add_argument("--max-cost", type=float, help="stop admitting new agents at this known cost")
    agent.add_argument(
        "--max-episode-cost", type=float, default=200.0, help="end an episode whose known cost reaches this"
    )
    agent.add_argument(
        "--auto-agent-review",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="send valid episodes to a separate reviewer after SDK evaluation (off by default)",
    )
    agent.add_argument("--review-provider", type=str.strip, help="reviewer provider file stem")
    agent.add_argument("--review-model", type=str.strip, help="multimodal reviewer model with a chat route")
    agent.add_argument("--check-provider", action="store_true", help="one model turn without the simulator")
    agent.add_argument(
        "--probe-tool-images", action="store_true", help="replace task text with a tool vision check"
    )
    agent.add_argument(
        "--replay-commands", type=Path, help="recorded commands (defaults to the task's reference)"
    )
    return parser


def parse_args() -> argparse.Namespace:
    parser = _parser()
    args = parser.parse_args()
    if args.mcp_host is not None:
        if not args.agent_endpoint:
            parser.error("--mcp-host requires --agent-endpoint")
        if args.mcp_host.is_unspecified or args.mcp_host.is_multicast or args.mcp_host.is_reserved:
            parser.error("--mcp-host must be a specific local unicast IPv4 address")
        args.mcp_host = str(args.mcp_host)
    if args.robot_tools == "minimal+plan-self":
        args.robot_tools = DEFAULT_ROBOT_TOOLS
    if args.auto_agent_review:
        if not args.harness or args.harness == "replay" or args.check_provider:
            parser.error("--auto-agent-review requires an SDK model evaluation")
        if not args.review_provider or not args.review_model:
            parser.error("--auto-agent-review requires --review-provider and --review-model")
    elif args.review_provider is not None or args.review_model is not None:
        parser.error("--review-provider and --review-model require --auto-agent-review")
    if args.check_provider and not args.harness:
        parser.error("--check-provider requires an SDK model harness")
    if args.harness == "replay":
        if args.check_provider or args.probe_tool_images or args.provider or args.effort:
            parser.error("provider options apply to model harnesses")
        args.model = args.model or "replay"
    elif args.replay_commands is not None:
        parser.error("--replay-commands requires --harness replay")
    if args.model == "":
        parser.error("--model must be nonempty")

    if args.gpus is None:
        if not args.check_provider:
            parser.error("--gpus is required for an evaluation")
        args.gpus = []
    else:
        if not re.fullmatch(r"\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*", args.gpus):
            parser.error("--gpus must list physical GPU indices")
        args.gpus = [int(gpu) for gpu in args.gpus.split(",")]
        if len(set(args.gpus)) != len(args.gpus):
            parser.error("--gpus must list distinct physical GPU indices")
    if args.parallel is None:
        args.parallel = len(args.gpus) or 1
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    for flag in ("max_trials", "max_inference_steps", "max_sim_steps"):
        if (value := getattr(args, flag)) is not None and value < 1:
            parser.error(f"--{flag.replace('_', '-')} must be positive")
    if args.simulation_seed is not None and not 0 <= args.simulation_seed < 2**32:
        parser.error("--simulation-seed must be an unsigned 32-bit integer")
    if args.timeout < 0 or args.startup_timeout < 0 or (args.harness and args.timeout == 0):
        parser.error("timeouts cannot be negative and an agent needs a positive --timeout")
    if not 0 < args.claim_stale_timeout < float("inf"):
        parser.error("--claim-stale-timeout must be finite and positive")
    args.timeout = args.timeout or None
    args.startup_timeout = args.startup_timeout or None
    args.sim_root = SIM_ROOT

    if args.harness:
        if not args.model:
            parser.error("--harness requires --model")
        for flag in ("max_cost", "max_episode_cost"):
            if (value := getattr(args, flag)) is not None and not 0 < value < float("inf"):
                parser.error(f"--{flag.replace('_', '-')} must be finite and positive")
        if args.probe_tool_images and (args.check_provider or not args.task_items):
            parser.error("--probe-tool-images requires --task-items and a live evaluation")
        if args.check_provider:
            if args.filter_error_type:
                parser.error("--filter-error-type requires an existing evaluation run")
            args.output = (args.output or EVAL_ROOT).resolve()
            args.simulation_seed = args.simulation_seed or 0
            return args

    if not args.task:
        parser.error("--task is required for an evaluation")
    configure_run(args, parser)
    if args.simulation_seed is None:
        args.simulation_seed = 0
    if type(args.simulation_seed) is not int or not 0 <= args.simulation_seed < 2**32:
        parser.error("The replay seed must be an unsigned 32-bit integer")
    return args


def configure_run(args, parser):
    args.task = canonical_task_selector(args.task)
    path = evaluation_config_file(args.task, args.split)
    task_name = evaluation_config_path(path)
    if args.resume and args.output is None:
        parser.error("--resume requires --output")
    if args.harness:
        if not (path.is_file() or path.is_dir()):
            parser.error("--task must point to a task config or package suite when running an agent")
        args.task = str(path)
        if args.harness == "replay":
            if path.is_dir():
                parser.error(
                    "Replay requires one --task path/to/task.toml and matching --replay-commands FILE"
                )
            reference = (
                path.parent / "solution" / "trajectory.json"
                if path.suffix == ".toml"
                else path.with_name(TRAJECTORY_FILE)
            )
            args.replay_commands = (args.replay_commands or reference).resolve()
            if not args.replay_commands.is_file():
                parser.error(f"Replay command timeline does not exist: {args.replay_commands}")
            if args.simulation_seed is None and args.replay_commands.suffix == ".json":
                try:
                    args.simulation_seed = json.loads(args.replay_commands.read_bytes())["binding"]["seed"]
                except (KeyError, TypeError, ValueError):
                    parser.error("Replay JSON must include binding.seed or specify --simulation-seed")
    else:
        if args.agent_endpoint:
            args.protocol = MCP_PROTOCOL
            args.policies = [args.agent_endpoint]
        else:
            args.protocol = POLICY_PROTOCOL
            args.policies = [url if "://" in url else "ws://" + url for url in args.policy.split(",")]
            if len(args.policies) not in (1, len(args.gpus)) or any(
                not url.startswith(("ws://", "wss://")) for url in args.policies
            ):
                parser.error("--policy takes one WebSocket URL or one per GPU")
    args.output = (
        args.output
        or evaluation_run_directory(
            task_name,
            harness=args.harness,
            model=args.model,
            name=args.name,
            endpoint=None if args.harness else args.policies[0],
        )
    ).resolve()
    args.name = args.name or task_name
    if args.filter_error_type and not args.resume:
        parser.error("--filter-error-type requires an existing evaluation run")
    if (args.resume and not args.output.is_dir()) or (not args.resume and args.output.exists()):
        parser.error("--resume needs an existing --output; a new run needs a fresh one")
    if args.robot_tools is None:
        args.robot_tools = DEFAULT_ROBOT_TOOLS
        if args.resume:
            manifest = json.loads((args.output / "run.json").read_text())
            args.robot_tools = manifest.get("robot_tools", DEFAULT_ROBOT_TOOLS)
    if args.harness == "replay" and args.robot_tools != DEFAULT_ROBOT_TOOLS:
        parser.error("--harness replay uses its own tool set")


def index_ranges(value: str) -> list[range]:
    """Keep ranges lazy until we can check their endpoints against the task catalog."""
    ranges = []
    for item in value.split(","):
        match = re.fullmatch(r"\s*([0-9]+)(?:\s*-\s*([0-9]+))?\s*", item)
        if not match:
            raise argparse.ArgumentTypeError(f"invalid task index or range {item!r}")
        first = int(match[1])
        last = int(match[2] or match[1])
        if first > last:
            raise argparse.ArgumentTypeError(f"descending task range {item!r}")
        ranges.append(range(first, last + 1))
    return ranges


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (asyncio.CancelledError, KeyboardInterrupt):
        raise SystemExit(130) from None
    except (OSError, RuntimeError, ValueError, TimeoutError) as error:
        raise SystemExit(str(error)) from None
