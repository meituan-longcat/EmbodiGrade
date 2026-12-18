"""Run one isolated SDK agent per evaluation episode."""

import asyncio
import importlib
import json
import os
import shutil
import signal
import socket
import sys
import tempfile
from argparse import Namespace
from contextlib import suppress
from dataclasses import asdict, replace
from hashlib import sha256
from multiprocessing.connection import Connection
from pathlib import Path
from uuid import uuid4

from tools.agent.core.agent import (
    TOKEN_FIELDS,
    Provider,
    RunMetadata,
    start_transcript,
)
from tools.agent.core.error import (
    error_boundary,
    sdk_exception,
)
from tools.agent.core.sandbox import (
    Runtime,
    cached_runtime,
)
from tools.agent.core.settings import (
    MODEL_REQUEST_RETRIES,
    MODEL_REQUEST_TIMEOUT_S,
    MODEL_RETRY_DELAY_S,
    MODEL_STREAM_IDLE_S,
    RESPONSES_IMAGE_LIMIT,
    ROOT,
)
from tools.agent.core.trajectory import FILENAME
from tools.eval.agent.agent_session import agent_turn
from tools.eval.run.runtime import MCP_PROTOCOL, durable_write, file_index, metadata_lock, write_json


def recorded_usage(root, *, include_live=False):
    attempts = root / "attempts"
    pattern = "episode_*/recording_*/agent/usage.json"
    paths = [*attempts.glob(pattern), *attempts.glob(f"invalid_*/{pattern}")]
    records = {path: json.loads(path.read_text()) for path in sorted(paths)}
    if include_live:
        # A killed worker might have billed requests since its last final receipt.
        for live in attempts.glob("episode_*/recording_*/agent/usage_live.json"):
            path = live.with_name("usage.json")
            with suppress(OSError, ValueError):
                row = json.loads(live.read_text())
                if (
                    isinstance(row, dict)
                    and "cost" in row
                    and isinstance(row.get("requests"), int)
                    and row["requests"] > records.get(path, {}).get("requests", 0)
                ):
                    records[path] = row
    return records


async def evaluate(options, provider, template, binary, run):
    from aiohttp import web  # noqa: PLC0415 (b) Only agent HTTP needs the optional aiohttp extra.

    options.attempt_id = uuid4().hex
    usage = recorded_usage(options.output, include_live=options.max_cost is not None)
    handlers = set()
    touched_attempts: set[Path] = set()

    async def handler(request):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            episode = await request.json()
            attempt = Path(episode["recording"])
            touched_attempts.add(attempt)
            folder = attempt / "agent"
            with error_boundary("recording_error"):
                # Transcript construction publishes a new trajectory immediately.
                if episode.get("resume") and (folder / FILENAME).is_file():
                    shutil.copy2(folder / FILENAME, folder / f"trajectory.before_resume_{uuid4().hex}.json")
                write_log = start_transcript(folder, provider, run)
            if episode["finished"]:
                write_log({"event": "episode_finished_at_reset"})
                write_log.flush()
            else:
                total = sum(row["cost"] or 0 for row in usage.values())
                if options.max_cost is not None and total >= options.max_cost:
                    write_log({"event": "cost_exhausted"})
                    write_log.flush()
                    return web.json_response({"error_type": "cost_exhausted", "error": None})
                else:
                    try:
                        mode = "tool-images" if options.probe_tool_images else "episode"
                        summary = await agent_turn(
                            options, provider, template, binary, folder, write_log, run, mode, episode
                        )
                    finally:
                        if (path := folder / "usage.json").is_file():
                            # A resumed attempt already includes costs from earlier segments.
                            usage[path] = json.loads(path.read_text())
                            totals = run_totals(list(usage.values()))
                            print(f"[agent] {provider.name} usage totals: {totals}", flush=True)
                    if summary["cost_exhausted"]:
                        return web.json_response({"error_type": "cost_exhausted", "error": None})
        except Exception as caught:
            failure = sdk_exception(caught)
            error = provider.redact(str(failure))
            print(f"[agent] {failure.error_type}: {error}", flush=True)
            return web.json_response({"error_type": failure.error_type, "error": error})
        finally:
            handlers.discard(task)
        return web.Response(status=204)

    app = web.Application()
    app.router.add_post("/episode", handler)
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        returncode = await run_evaluator(options, run, port, handlers)
    finally:
        await runner.cleanup()
        data = None
        if options.output.is_dir():
            refresh_attempt_files(touched_attempts)
            with metadata_lock(options.output):
                data = current_manifest(options)
                if data is not None:
                    records = recorded_usage(options.output)
                    data["agent_usage"] = {run.provider: {run.model: run_totals(list(records.values()))}}
                    write_json(options.output / "run.json", data)
                    add_episode_usage(options.output, records, update_attempt_files=False)
    if (
        data is not None
        and data.get("attempt_id") == options.attempt_id
        and options.auto_agent_review
        and returncode in (0, 1)
    ):
        await asyncio.to_thread(auto_review, options)
    return returncode


def current_manifest(options):
    # A rejected resume must never rewrite the existing run or submit its episodes for review.
    path = options.output / "run.json"
    if path.is_file():
        data = json.loads(path.read_text())
        if data.get("attempt_id") == options.attempt_id:
            return data
        # A later coordinator can join while this agent is still running. Only accepted
        # attempts from the same run may update usage. Review belongs to the latest attempt.
        history = options.output / "resume_history.jsonl"
        if history.is_file():
            with history.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    previous = json.loads(line)["previous_manifest"]
                    if previous.get("attempt_id") == options.attempt_id and previous.get(
                        "run_id"
                    ) == data.get("run_id"):
                        return data
    return None


def auto_review(options):
    status = dict(
        attempt_id=options.attempt_id,
        provider=options.review_provider,
        model=options.review_model,
        status="running",
        cost_usd=None,
    )
    path = options.output / "review_status.json"
    try:
        summary = json.loads((options.output / "summary.json").read_text())
        if summary["status"] not in ("completed", "completed_with_errors"):
            return
        write_json(path, status)
        from tools.eval.analyze.trajectory import review  # noqa: PLC0415 (b) Optional post-evaluation step.

        review.review_runs(
            [options.output],
            review.WORKERS,
            review.INPUT_TOKENS,
            provider_name=options.review_provider,
            model=options.review_model,
            status=status,
        )
        status["status"] = "completed"
    except Exception as error:
        # HTTP and config errors can contain credentials. Persist only the exception type.
        status.update(status="failed", error_type=type(error).__name__)
    print(f"[review] {json.dumps(status)}", file=sys.stderr, flush=True)
    try:
        write_json(path, status)
    except (OSError, TypeError, ValueError) as error:
        print(f"[review] could not write {path}: {type(error).__name__}", file=sys.stderr, flush=True)


async def run_evaluator(options, run, port, handlers):
    engine_args = Namespace(
        **(
            vars(options)
            | {
                "protocol": MCP_PROTOCOL,
                "policies": [f"http://127.0.0.1:{port}/episode"],
                "policy_id": f"agent:{options.harness}:{run.provider}:{run.model}",
                "model": f"{options.model} [agent:{run.provider}]",
                "agent_metadata": asdict(run),
            }
        )
    )
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as log:
        log.write(run.log_line().encode())
        evaluator = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tools.eval.run.eval",
            "--engine-fd",
            str(child.fileno()),
            pass_fds=(child.fileno(),),
            cwd=ROOT,
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={
                **{key: value for key, value in os.environ.items() if not key.upper().endswith("API_KEY")},
                "PYTHONPATH": str(ROOT),
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, options.gpus)),
            },
        )
        child.close()

        async def tee():
            async for line in evaluator.stdout:
                log.write(line)
                print(line.decode(errors="replace"), end="", flush=True)

        reader = asyncio.create_task(tee())
        try:
            with Connection(parent.detach()) as channel:
                channel.send(engine_args)
            return await evaluator.wait()
        finally:
            if evaluator.returncode is None:
                with suppress(ProcessLookupError):
                    evaluator.terminate()
            if evaluator.returncode is None or evaluator.returncode == 128 + signal.SIGINT:
                pending = tuple(handlers)
                for handler in pending:
                    handler.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            # The evaluator owns worker shutdown and finalizes recordings before exiting.
            await evaluator.wait()
            await reader
            if options.output.is_dir():
                with metadata_lock(options.output):
                    if current_manifest(options) is not None:
                        log.seek(0)
                        with (options.output / "eval.log").open("ab") as output:
                            shutil.copyfileobj(log, output)


def refresh_attempt_files(attempts):
    """Refresh attempt.json file indices outside metadata_lock for touched attempts."""
    # The worker can finish recording before the SDK emits its last messages and usage.
    for attempt in sorted(set(attempts)):
        header_path = attempt / "attempt.json"
        if not header_path.is_file():
            continue
        try:
            header = json.loads(header_path.read_text())
        except FileNotFoundError:
            continue
        if header.get("ended_at_unix_s") is None:
            continue
        files = file_index(attempt)
        if files != header["files"]:
            header["files"] = files
            write_json(header_path, header)


def add_episode_usage(root, records, *, update_attempt_files: bool = True):
    if update_attempt_files:
        refresh_attempt_files(usage.parents[1] for usage in records)

    ledger = root / "meta" / "episode.jsonl"
    if not ledger.is_file():
        return
    attempts_root = root / "attempts"
    latest_by_episode: dict[Path, Path] = {}
    for usage in records:
        attempt = usage.parents[1]
        parent = attempt.parent
        if parent.parent == attempts_root:
            prev = latest_by_episode.get(parent)
            if prev is None or attempt.name > prev.name:
                latest_by_episode[parent] = attempt
    rows = []
    for line in ledger.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        parent = attempts_root / f"episode_{row['episode_index']:06d}"
        recording = row.get("data_path")
        path = root / recording if recording else None
        attempt = next((entry for entry in path.parents if entry.parent == parent), None) if path else None
        if attempt is None:
            attempt = latest_by_episode.get(parent)
        if attempt is not None and (usage := attempt / "agent" / "usage.json") in records:
            row["agent_usage"] = records[usage]
            row["agent_log"] = (attempt / "agent" / FILENAME).relative_to(root).as_posix()
        rows.append(json.dumps(row, ensure_ascii=False))
    durable_write(ledger, "".join(f"{row}\n" for row in rows).encode())


def run_totals(rows):
    estimates = [row.get("sdk_estimated_cost_usd") for row in rows if row["requests"]]
    costs = [row["cost"] for row in rows if row["cost"] is not None]
    coverage = {
        key: sum(row[key] for row in rows) if all(key in row for row in rows) else None
        for key in ("incomplete_usage_requests", "unpriced_requests", "http_429_responses")
    }
    return {
        "episodes": len(rows),
        "requests": sum(row["requests"] for row in rows),
        "image_context": {
            key: sum(row["image_context"][key] for row in rows)
            for key in ("compacted_requests", "omitted_image_occurrences")
        }
        if all("image_context" in row for row in rows)
        else None,
        "tokens": {
            key: sum(row["tokens"].get(key, 0) for row in rows)
            for key in TOKEN_FIELDS
            if any(key in row["tokens"] for row in rows)
        },
        "wall_s": round(sum(seconds or 0 for row in rows for seconds in row["request_wall_s"]), 6),
        "cost": sum(costs) if costs else None,
        **coverage,
        "sdk_estimated_cost_usd": sum(estimates)
        if estimates and all(estimate is not None for estimate in estimates)
        else None,
    }


async def run_agent(options):
    runtime = Runtime.load(options.harness)
    if options.harness == "replay":
        provider = Provider(
            options.model, "replay", runtime.protocol, "", "", "", dict.fromkeys(TOKEN_FIELDS, 0.0)
        )
    else:
        provider = Provider.load(options.provider, options.harness, options.model)
    if options.effort:
        provider = replace(provider, effort=options.effort)
    if options.max_cost is not None and not provider.prices:
        raise ValueError("--max-cost requires prices for the selected model")
    harness = importlib.import_module(f"tools.agent.harness.{options.harness}")
    proxy = {
        "image_limit": RESPONSES_IMAGE_LIMIT,
        "request_timeout_s": MODEL_REQUEST_TIMEOUT_S,
        "stream_idle_timeout_s": MODEL_STREAM_IDLE_S,
        "retries": MODEL_REQUEST_RETRIES,
        "retry_delay_s": MODEL_RETRY_DELAY_S,
    }
    settings = {
        "harness": harness.settings_for(options.model)
        if options.harness == "claudecode"
        else harness.SETTINGS,
    }
    if options.harness == "replay":
        settings["replay"] = {
            "sha256": sha256(options.replay_commands.read_bytes()).hexdigest(),
        }
    else:
        if options.harness == "antigravity" and provider.effort:
            if provider.protocol == "chat":
                provider = replace(
                    provider, defaults=provider.defaults | {"reasoning_effort": provider.effort}
                )
            elif provider.effort not in harness.THINKING_LEVELS:
                raise ValueError(f"Unsupported Gemini reasoning effort: {provider.effort}")
        # Price changes can alter where an episode hits its cost limit.
        route = json.dumps(
            [
                provider.endpoint,
                provider.defaults,
                provider.prices,
                provider.upstream_model,
                provider.overrides,
                provider.strip_billing_header,
                provider.bridge,
                provider.omit_context_management,
                provider.model_version_contains,
            ],
            sort_keys=True,
        )
        settings.update(
            proxy=proxy,
            protocol=provider.protocol,
            route_sha256=sha256(route.encode()).hexdigest(),
            max_episode_cost=options.max_episode_cost,
            probe_tool_images=options.probe_tool_images,
        )
    run = RunMetadata.capture(runtime, provider, settings)
    print(run.log_line(), end="", flush=True)
    template, binary = await asyncio.to_thread(cached_runtime, runtime)
    if options.check_provider:
        folder = options.output / f"agent_{provider.name}" / "provider_probe" / uuid4().hex
        write_log = start_transcript(folder, provider, run)
        (folder / "run.json").write_text(json.dumps({"agent": asdict(run)}, indent=2) + "\n")
        (folder / "eval.log").write_text(run.log_line())
        usage = await agent_turn(options, provider, template, binary, folder, write_log, run, "connect")
        print(f"[agent] {provider.name} passed the model image probe. Usage: {usage}")
        return 0
    options.output.parent.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    try:
        return await evaluate(options, provider, template, binary, run)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
