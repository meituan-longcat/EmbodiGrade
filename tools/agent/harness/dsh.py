"""DeepSeek Harness SDK harness."""

import asyncio
import base64
import json
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path

from deepseek_harness import DeepSeekHarness
from starlette.responses import Response

from tools.agent.core.agent import LOCAL_TOKEN
from tools.agent.core.error import sdk_error_event
from tools.agent.core.settings import (
    CLI_REQUEST_TIMEOUT_S,
    CONTEXT_WINDOW_TOKENS,
    DSH_MAX_OUTPUT_TOKENS,
)

SETTINGS = {
    "context_window_tokens": CONTEXT_WINDOW_TOKENS,
    "max_output_tokens": DSH_MAX_OUTPUT_TOKENS,
    "auto_compact_tokens": None,  # The runtime compacts against the declared window.
    "request_timeout_s": CLI_REQUEST_TIMEOUT_S,
    "stream_idle_timeout_s": CLI_REQUEST_TIMEOUT_S,
    "cli_retries": 0,
}
PROFILE = "sdk-minimal"
HOME = ".home/dsh"
BOUNDARY_PREFIX = "/boundary"
MAX_STOP_CONTINUATIONS = 8
STOP_CONTINUE_REASON = (
    "You ended your turn without calling mcp__robot__done while move budget remains. "
    "Do not stop with an empty reply or status summary—execute the next robot tool call now, "
    "or call mcp__robot__done only if the task is complete or truly impossible."
)


def environment(sandbox, _model, token):
    return {"DSH_HOME": f"{sandbox.cwd}/{HOME}", "DEEPSEEK_API_KEY": token}


def boundary_response(command):
    """Drive the native tool through a local Chat response before the model session."""

    async def respond(request):
        body = await request.json()
        used_shell = any(message["role"] == "tool" for message in body["messages"])
        if used_shell:
            delta, reason = {"content": "Boundary probe complete."}, "stop"
        else:
            arguments = json.dumps({"description": "Check the episode sandbox boundary", "command": command})
            delta, reason = (
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "boundary",
                            "type": "function",
                            "function": {"name": "bash", "arguments": arguments},
                        }
                    ]
                },
                "tool_calls",
            )
        chunks = [
            {"delta": {"role": "assistant", **delta}, "finish_reason": None, "index": 0},
            {"delta": {}, "finish_reason": reason, "index": 0},
        ]
        metadata = {"id": "boundary", "object": "chat.completion.chunk", "model": body["model"]}
        stream = "".join(f"data: {json.dumps({**metadata, 'choices': [chunk]})}\n\n" for chunk in chunks)
        return Response(stream + "data: [DONE]\n\n", media_type="text/event-stream")

    return respond


async def run_session(
    sandbox, model, effort, model_url, content, journal, *, boundary=False, is_done=None, home_path=HOME
):
    conversation = None if boundary else getattr(sandbox, "conversation", None)
    home = sandbox.workspace / home_path
    home.mkdir(exist_ok=True)
    harness = _create_harness(sandbox, model, effort, model_url, home_path)
    return await _run_harness(harness, conversation, content, journal, is_done)


def _create_harness(sandbox, model, effort, model_url, home_path):
    patch = [
        {"id": "persistent-bash", "disabled": True},
        {"id": "terminal-bash", "disabled": True},
        {
            "insert": [
                {"name": "@deepseek-ai/dsh-bash-local"},
                {"name": "@deepseek-ai/dsh-shell-env"},
                {"name": "@deepseek-ai/dsh-tool-bash"},
                {
                    "name": "@deepseek-ai/dsh-llm-pi-ai",
                    "config": {
                        "providers": {
                            "evaluation": {
                                "api": "openai-completions",
                                "apiKeyEnv": "DEEPSEEK_API_KEY",
                                "baseURL": f"{model_url}/v1",
                                "compat": {"thinkingFormat": "deepseek"},
                                "models": [
                                    {
                                        "id": model,
                                        "input": ["text", "image"],
                                        "contextWindow": CONTEXT_WINDOW_TOKENS,
                                        "maxTokens": DSH_MAX_OUTPUT_TOKENS,
                                        "reasoningEfforts": {"low": "low", "high": "high", "max": "max"},
                                    }
                                ],
                                "streamIdleTimeoutMs": CLI_REQUEST_TIMEOUT_S * 1000,
                                "timeoutMs": CLI_REQUEST_TIMEOUT_S * 1000,
                                "retryPolicy": {"mode": "normal", "maxRetries": 0},
                            }
                        }
                    },
                },
            ]
        },
    ]
    if sandbox.mcp_url and model_url == sandbox.model_url:
        patch[-1]["insert"].append(
            {
                "name": "@deepseek-ai/dsh-mcp-client",
                "config": {
                    "serverName": "robot",
                    "transport": "streamable-http",
                    "url": sandbox.mcp_url,
                    "failOnStartupError": True,
                },
            }
        )
    patch_name = "evaluation.patch.yml"
    (sandbox.workspace / home_path / patch_name).write_text(json.dumps(patch))
    return DeepSeekHarness(
        profile=PROFILE,
        cwd=sandbox.cwd,
        runtime_cwd=str(sandbox.workspace),
        dsh_home=f"{sandbox.cwd}/{home_path}",
        dsh_bin=str(sandbox.cli_path),
        patches=(f"{sandbox.cwd}/{home_path}/{patch_name}",),
        provider="evaluation",
        model=model,
        reasoning_effort=effort,
        max_tokens=DSH_MAX_OUTPUT_TOKENS,
    )


async def _run_harness(harness, conversation, content, journal, is_done):
    lifecycle_lock = threading.Lock()
    workers_idle = threading.Condition(lifecycle_lock)
    closed = False
    active_workers = 0
    terminal_error = False

    def enter_worker():
        nonlocal active_workers
        with lifecycle_lock:
            if closed:
                raise RuntimeError("dsh harness closed")
            active_workers += 1

    def leave_worker():
        nonlocal active_workers
        with lifecycle_lock:
            active_workers -= 1
            if active_workers == 0:
                workers_idle.notify_all()

    def notify(session_id, event):
        nonlocal terminal_error
        with lifecycle_lock:
            if closed:
                return
            row = {"event": "sdk", "data": asdict(event)}
            journal(row)
            terminal_error |= sdk_error_event(row) is not None
            if event.method == "session.event":
                if (
                    conversation is not None
                    and conversation.id is None
                    and event.payload.get("sessionId") == session_id
                ):
                    conversation.bind(session_id)
                session_event = event.payload["event"]
                if session_event["type"] == "assistant/message":
                    journal({"event": "sdk_usage", "usage": session_event["data"]["usage"]})

    def open_session():
        enter_worker()
        try:
            return (
                harness.resume_session(conversation.id)
                if conversation is not None and conversation.id
                else harness.start_session()
            )
        finally:
            leave_worker()

    def run_turn(session, prompt_input):
        enter_worker()
        try:
            return session.run(prompt_input, on_notification=lambda event: notify(session.id, event))
        finally:
            leave_worker()

    def close_and_join():
        nonlocal closed
        with lifecycle_lock:
            closed = True
        try:
            harness.close()
        finally:
            with lifecycle_lock:
                while active_workers > 0:
                    workers_idle.wait()

    try:
        session = await asyncio.to_thread(open_session)
        prompt_input = content
        for continuation in range(MAX_STOP_CONTINUATIONS + 1):
            result = await asyncio.to_thread(run_turn, session, prompt_input)
            if conversation is not None and result.finish_reason == "completed":
                conversation.bind(result.session_id)
            with lifecycle_lock:
                has_terminal_error = terminal_error
            if (
                result.finish_reason != "completed"
                or has_terminal_error
                or is_done is None
                or is_done()
                or continuation >= MAX_STOP_CONTINUATIONS
            ):
                break
            journal(
                {
                    "event": "stop_hook_continue",
                    "continuation_count": continuation,
                    "response_text": result.final_response,
                }
            )
            prompt_input = [{"type": "text", "text": STOP_CONTINUE_REASON}]
    finally:
        cleanup = asyncio.create_task(asyncio.to_thread(close_and_join))
        cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError
    if result.finish_reason != "completed":
        raise RuntimeError(f"dsh SDK ended with {result.finish_reason}")
    return result.final_response


async def probe(sandbox, _command, _evidence, journal):
    env = environment(sandbox, None, LOCAL_TOKEN)
    with tempfile.TemporaryDirectory(prefix="dsh-probe-", dir=sandbox.workspace / ".home") as tmp:
        probe_home = str(Path(tmp).relative_to(sandbox.workspace))
        try:
            sandbox.configure({**env, "DSH_HOME": f"{sandbox.cwd}/{probe_home}"})
            async with asyncio.timeout(45):
                await run_session(
                    sandbox,
                    "boundary-probe",
                    None,
                    sandbox.model_url + BOUNDARY_PREFIX,
                    "Run the sandbox boundary probe.",
                    lambda row: journal({**row, "event": f"boundary_{row['event']}"}),
                    boundary=True,
                    home_path=probe_home,
                )
        finally:
            sandbox.configure(env)


async def run(turn, sandbox, _tool_names, prompt, reference, journal):
    content = [{"type": "text", "text": prompt}]
    if turn.mode == "connect":
        content.append(
            {
                "type": "image",
                "data": base64.b64encode((sandbox.workspace / reference).read_bytes()).decode(),
                "mimeType": "image/jpeg",
            }
        )
    result = await run_session(
        sandbox,
        turn.model,
        turn.effort,
        sandbox.model_url,
        content,
        journal,
        is_done=turn.is_done if turn.mode == "episode" else None,
    )
    journal({"event": "assistant", "text": result})
