"""Run a sandboxed harness session against an evaluation episode."""

import asyncio
import importlib
import json
import re
import socket
import traceback
from contextlib import AsyncExitStack, suppress
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw
from starlette.applications import Starlette
from starlette.routing import Route

from tools.agent.core.agent import LOCAL_TOKEN, ROUTES, ModelProxy, Turn, mcp_client, mcp_route
from tools.agent.core.error import TrialError, error_boundary, sdk_error_event, sdk_exception
from tools.agent.core.sandbox import Runtime, Sandbox
from tools.agent.core.template import robot
from tools.agent.core.trajectory import FILENAME
from tools.eval.agent import prompt as prompts
from tools.eval.agent.boundary import BOUNDARY_FILE, boundary_command
from tools.eval.run.runtime import write_json


class EpisodeConversation:
    """Persist an evaluation episode's harness session or thread ID for mid-episode resume."""

    def __init__(self, path: Path, harness: str, initial_id: str | None = None) -> None:
        self.path = path
        self.harness = harness
        self.id = initial_id

    def check_persistence(self, module, workspace, journal):
        """Fall back to a full task brief when the saved SDK session has been lost."""
        checker = getattr(module, "has_persisted_session", None)
        if self.id and checker is not None and not checker(workspace, self.id):
            journal({"event": "resume_session_missing", "harness": self.harness, "session_id": self.id})
            self.id = None
            self.path.unlink(missing_ok=True)

    def bind(self, identity: str | None) -> None:
        if not identity:
            return
        self.id = identity
        payload = {"harness": self.harness, "session_id": identity}
        if self.harness == "codex":
            payload["thread_id"] = identity
        write_json(self.path, payload)


async def agent_turn(options, provider, template, binary, folder, write_log, run, mode, episode=None):
    transcript = folder / FILENAME
    replaying = options.harness == "replay"
    resume_info = (
        episode.get("resume")
        if mode == "episode"
        and not replaying
        and isinstance(episode, dict)
        and isinstance(episode.get("resume"), dict)
        else None
    )
    prior_usage = _load_prior_usage(folder, resume_info)
    cost_limit = episode and options.max_episode_cost
    if cost_limit is not None and prior_usage is not None and prior_usage.get("cost") is not None:
        cost_limit = max(0.0, cost_limit - prior_usage["cost"])
    proxy = ModelProxy(
        provider,
        options.model,
        write_log,
        episode,
        cost_limit,
        sse_keepalive=True,
    )
    result = failure = None
    terminal = asyncio.get_running_loop().create_future()

    def usage_summary():
        usage = _merge_usage(prior_usage, proxy.summary())
        if episode is not None:
            usage["episode_cost_limit"] = options.max_episode_cost
        return usage

    def write_live_usage():
        if mode == "episode" and not replaying:
            with suppress(OSError):
                write_json(folder / "usage_live.json", usage_summary())

    def journal(row):
        nonlocal result, failure
        with error_boundary("recording_error"):
            write_log(row)
        if row["event"] == "assistant":
            result = row["text"]
        elif row["event"] == "tool_result" and mode == "episode" and not replaying and not terminal.done():
            write_live_usage()
            payload = row.get("result")
            if isinstance(payload, dict) and payload.get("finished") is True:
                # The worker has accepted a terminal action. A CLI may otherwise request
                # another completion, including after success, before returning control.
                proxy.draining = True
                terminal.set_result(payload.get("stop_reason"))
        elif row["event"] == "sdk_usage":
            proxy.sdk_usage.append(row["usage"])
            proxy.sdk_cost_usd = row.get("estimated_cost_usd")
            write_live_usage()
        elif row["event"] == "sdk" and (error := sdk_error_event(row)) is not None:
            failure = error

    if resume_info and cost_limit == 0:
        proxy.exhausted.set()
        usage = usage_summary()
        journal({"event": "cost_exhausted", "cost": usage["cost"], "limit": options.max_episode_cost})
        write_log.flush(empty_cost=usage["cost"])
        write_json(folder / "usage.json", {"agent": asdict(run), **usage})
        return usage

    module = importlib.import_module(f"tools.agent.harness.{options.harness}")
    with socket.socket() as host:
        with error_boundary("sandbox_build"):
            existing_workspace = folder / "sandbox/workspace"
            if resume_info and existing_workspace.is_dir():
                sandbox = Sandbox(
                    folder / f"sandbox_resume_{uuid4().hex[:8]}",
                    template,
                    binary,
                    episode=True,
                    workspace=existing_workspace,
                )
            else:
                sandbox = Sandbox(folder / "sandbox", template, binary, episode=episode is not None)
        conversation = None
        if mode == "episode" and not replaying:
            resume_session_id = _resolve_resume_session_id(folder, options.harness, resume_info)
            conversation = EpisodeConversation(
                folder / "session.json", options.harness, initial_id=resume_session_id
            )
            sandbox.conversation = conversation
        work = sandbox.workspace
        host.bind(("127.0.0.1", 0))
        host.listen()
        try:
            app = Starlette(
                routes=[]
                if replaying
                else [
                    Route("/v1/{endpoint:path}", proxy, methods=["POST"]),
                    Route("/v1beta/{endpoint:path}", proxy, methods=["POST"]),
                ]
            )
            tool_names = ()
            if episode is not None:
                app.routes.append(mcp_route(episode["mcp_url"], journal, proxy.fail))
                if not replaying:
                    with error_boundary("mcp_error"):
                        async with mcp_client(episode["mcp_url"]) as client:
                            specs = (await client.list_tools()).tools
                            tool_names = tuple(tool.name for tool in specs)
            command = boundary_command(sandbox, host.getsockname()[1], provider)
            local_boundary = options.harness in {"dsh", "antigravity"}
            if local_boundary:
                app.add_route(
                    f"{module.BOUNDARY_PREFIX}{ROUTES['chat']}",
                    module.boundary_response(command),
                    methods=["POST"],
                )
            with error_boundary("sandbox_build"):
                sandbox.configure(module.environment(sandbox, options.model, LOCAL_TOKEN))
            prefix = Runtime.load(options.harness).tool_prefix
            prompt, reference = prepare_brief(mode, work, folder, episode, prefix)
            if replaying:
                data = options.replay_commands.read_bytes()
                if sha256(data).hexdigest() != run.settings["replay"]["sha256"]:
                    raise ValueError("Command timeline changed after the evaluation started")
                if options.replay_commands.suffix == ".json":
                    commands = json.loads(data)["commands"]
                    data = "".join(
                        json.dumps(
                            {"step": step, "command.type": row["type"], "command.values": row["values"]}
                        )
                        + "\n"
                        for step, row in enumerate(commands, 1)
                    ).encode()
                (work / module.TRAJECTORY_FILE).write_bytes(data)

            async with AsyncExitStack() as resources:
                with error_boundary("sandbox_build"):
                    await resources.enter_async_context(sandbox.listen(app))
                resources.push_async_callback(proxy.drain)
                with error_boundary("boundary_probe"):
                    await module.probe(sandbox, command, work / BOUNDARY_FILE, journal)
                    if local_boundary:
                        app.routes.pop()
                    evidence = work / BOUNDARY_FILE
                    journal({"event": "boundary", **json.loads(evidence.read_text())})
                    evidence.unlink()
                if conversation is not None:
                    conversation.check_persistence(module, work, journal)
                prompt, reference = _apply_resume_prompt(
                    prompt,
                    reference,
                    episode,
                    resume_info,
                    prefix,
                    has_session=conversation is not None and conversation.id is not None,
                )
                if episode is not None and not replaying:
                    proxy.inspect_request = check_tool_visibility(specs, prefix, prompt, journal)
                journal(
                    {
                        "event": "user",
                        "text": prompt,
                        "reference_image": reference is not None,
                        "image_path": f"sandbox/workspace/{reference}" if reference else None,
                    }
                )
                is_done = (
                    (lambda: terminal.done() or proxy.exhausted.is_set())
                    if mode == "episode" and episode is not None
                    else None
                )
                turn = Turn(mode, options.model, provider.effort, provider.protocol, is_done=is_done)
                async with asyncio.timeout(options.timeout if mode == "connect" else None):
                    session = asyncio.create_task(
                        module.run(turn, sandbox, tool_names, prompt, reference, journal)
                    )
                    limit = asyncio.create_task(proxy.exhausted.wait())
                    try:
                        await asyncio.wait(
                            (session, limit, terminal, proxy.failure), return_when=asyncio.FIRST_COMPLETED
                        )
                        if proxy.failure.done():
                            raise proxy.failure.result()
                        if terminal.done():
                            journal({"event": "episode_finished", "stop_reason": terminal.result()})
                        elif limit.done():
                            journal(
                                {
                                    "event": "cost_exhausted",
                                    "cost": usage_summary()["cost"],
                                    "limit": options.max_episode_cost,
                                }
                            )
                        elif failure is not None:
                            raise failure
                        else:
                            session.result()
                    finally:
                        session.cancel()
                        limit.cancel()
                        await asyncio.gather(session, limit, return_exceptions=True)
        except Exception as error:
            classified = sdk_exception(error)
            journal(
                {
                    "event": "agent_error",
                    "error_type": classified.error_type,
                    "error": str(classified),
                    "traceback": "".join(traceback.format_exception(error)),
                }
            )
            if classified is error:
                raise
            raise classified from error
        finally:
            with error_boundary("recording_error"):
                usage = {"agent": asdict(run), **usage_summary()}
                write_log.flush(empty_cost=usage["cost"])
                write_json(folder / "usage.json", usage)

    if not replaying and not proxy.accepted:
        raise TrialError("unknown", f"no model request succeeded, see {transcript}")
    if mode == "connect" and not re.search(r"purple.*circle", result or "", re.IGNORECASE | re.DOTALL):
        raise RuntimeError(f"model did not identify connectivity probe image, see {transcript}")
    return usage_summary()


def check_tool_visibility(specs, prefix, prompt, journal):
    """Validate the first task request after the native CLI has translated the MCP tools."""
    checked = False

    def inspect(payload):
        nonlocal checked
        if checked:
            return
        visible = {}
        for entry in payload.get("tools") or ():
            namespace = entry.get("type") == "namespace" and entry.get("name") == prefix.rstrip("_")
            if namespace:
                functions = entry["tools"]
            else:
                functions = entry.get("functionDeclarations") or [entry.get("function", entry)]
            for fn in functions:
                name = fn.get("name", "")
                if namespace or name.startswith(prefix):
                    visible[name.removeprefix(prefix)] = fn

        # Auxiliary requests such as title generation need no robot permissions.
        if not visible and not any(
            json.dumps(prompt, ensure_ascii=False)[1:-1] in json.dumps(payload.get(key), ensure_ascii=False)
            for key in ("input", "messages", "contents")
        ):
            return
        problems = []
        for spec in specs:
            fn = visible.get(spec.name, {})
            schema = fn.get("parameters") or fn.get("input_schema") or fn.get("parametersJsonSchema") or {}
            if not set(spec.inputSchema["properties"]).issubset(schema.get("properties", {})) or (
                " ".join(spec.description.split()) not in " ".join(fn.get("description", "").split())
            ):
                problems.append(spec.name)
        journal(dict(event="tool_visibility", visible=sorted(visible), mismatches=problems))
        if problems:
            raise TrialError("mcp_error", f"Missing or incomplete robot definitions: {problems}")
        checked = True

    return inspect


def prepare_brief(mode, work, folder, episode, prefix):
    reference = None
    if mode == "connect":
        picture = Image.new("RGB", (180, 90), "white")
        draw = ImageDraw.Draw(picture)
        draw.rectangle((15, 22, 67, 74), fill="purple")
        draw.ellipse((110, 22, 162, 74), fill="orange")
        reference, prompt = "probe.jpg", prompts.CONNECT_PROMPT
        picture.save(work / reference, quality=70)
    else:
        brief = work / "brief"
        brief.mkdir(exist_ok=True)
        if (resources := folder.parent / "resources").is_dir():
            target = work / "resources"
            target.mkdir(exist_ok=True)
            for source in sorted(resources.iterdir()):
                if source.is_file():
                    (target / source.name).write_bytes(source.read_bytes())
        if (source := folder.parent / "reference_image").is_file():
            reference = "brief/reference.jpg"
            (work / reference).write_bytes(source.read_bytes())
        prompt = prompts.task(episode, prefix, reference)
        (brief / "task.md").write_text(prompt, encoding="utf-8")
        (brief / "robot.md").write_text(robot(episode["robot_description"]), encoding="utf-8")
        if mode == "tool-images":
            picture = Image.new("RGB", (240, 120), "white")
            draw = ImageDraw.Draw(picture)
            draw.polygon(((25, 88), (63, 24), (101, 88)), fill="red")
            draw.ellipse((141, 29, 205, 93), fill="blue")
            picture.save(work / "vision-probe.jpg", quality=70)
            prompt = prompts.TOOL_IMAGE_PROMPT
    return prompt, reference


def resume_prompt(episode, resume_info, prefix):
    """Build a concise continuation prompt when resuming an interrupted agent session."""
    used = resume_info.get("inference_steps_used", 0)
    budget = episode["max_inference_steps"]
    remaining = max(0, budget - used)
    frame = resume_info.get("frame", 0)
    return (
        f"Your previous session was interrupted and has been restored at simulation frame {frame} "
        f"({used}/{budget} moves used, {remaining} moves remaining). "
        f"Call `{prefix}get_observation` to inspect the current scene state and continue completing the task."
    )


def _apply_resume_prompt(prompt, reference, episode, resume_info, prefix, *, has_session: bool):
    if not resume_info:
        return prompt, reference
    continuation = resume_prompt(episode, resume_info, prefix)
    if has_session:
        return continuation, None
    return f"{prompt}\n\n{continuation}", reference


def _resolve_resume_session_id(folder: Path, harness: str, resume_info: dict | None) -> str | None:
    if isinstance(resume_info, dict) and resume_info.get("harness") in (None, harness):
        session_id = resume_info.get("session_id") or resume_info.get("thread_id")
        if isinstance(session_id, str) and session_id:
            return session_id
    if resume_info and (session_path := folder / "session.json").is_file():
        with suppress(OSError, ValueError):
            saved = json.loads(session_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("harness") in (None, harness):
                session_id = saved.get("session_id") or saved.get("thread_id")
                if isinstance(session_id, str) and session_id:
                    return session_id
    return None


def _load_prior_usage(folder: Path, resume_info: dict | None) -> dict | None:
    if not resume_info:
        return None
    # A checkpoint is captured before the last tool reply reaches the agent.
    # Prefer the final receipt on ties and a newer live receipt after a second interruption.
    receipts = []
    for name in ("usage.json", "usage_live.json"):
        path = folder / name
        if path.is_file():
            with suppress(OSError, ValueError):
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    receipts.append(data)
    if isinstance(resume_info.get("usage"), dict):
        receipts.append(resume_info["usage"])
    return max(receipts, key=lambda item: item.get("requests") or 0, default=None)


def _merge_billing(prior: dict | None, current: dict) -> dict:
    if not prior:
        return current
    merged = dict(current)
    merged["requests"] = (prior.get("requests") or 0) + (current.get("requests") or 0)
    prior_tokens = prior.get("tokens") or {}
    current_tokens = current.get("tokens") or {}
    merged["tokens"] = {
        key: (prior_tokens.get(key) or 0) + (current_tokens.get(key) or 0)
        for key in set(prior_tokens) | set(current_tokens)
    }
    prior_cost = prior.get("cost")
    current_cost = current.get("cost")
    if prior_cost is not None or current_cost is not None:
        merged["cost"] = (prior_cost or 0.0) + (current_cost or 0.0)
    for key in ("incomplete_usage_requests", "unpriced_requests", "http_429_responses"):
        if key in prior or key in current:
            merged[key] = (prior.get(key) or 0) + (current.get(key) or 0)
    return merged


def _merge_usage(prior: dict | None, current: dict) -> dict:
    if not prior:
        return current
    merged = _merge_billing(prior, current)
    before = prior.get("usage_by_model") or {}
    after = current.get("usage_by_model") or {}
    merged["usage_by_model"] = {
        name: _merge_billing(before.get(name), after[name]) if name in after else before[name]
        for name in before.keys() | after.keys()
    }
    prior_est = prior.get("sdk_estimated_cost_usd")
    current_est = current.get("sdk_estimated_cost_usd")
    if prior_est is not None or current_est is not None:
        merged["sdk_estimated_cost_usd"] = (prior_est or 0.0) + (current_est or 0.0)
    merged["request_wall_s"] = [*(prior.get("request_wall_s") or ()), *(current.get("request_wall_s") or ())]
    merged["sdk_usage"] = [*(prior.get("sdk_usage") or ()), *(current.get("sdk_usage") or ())]
    prior_img = prior.get("image_context") or {}
    current_img = current.get("image_context") or {}
    if prior_img or current_img:
        merged["image_context"] = {
            key: (prior_img.get(key) or 0) + (current_img.get(key) or 0)
            for key in ("compacted_requests", "omitted_image_occurrences")
        }
    return merged
