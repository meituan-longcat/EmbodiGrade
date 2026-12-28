"""Claude Code harness on the Claude Agent SDK."""

import asyncio
import base64
import fcntl
import json
import os
import pty
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
from dataclasses import asdict
from pathlib import Path

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ProcessError,
    ResultMessage,
    SystemMessage,
    TextBlock,
)

from tools.agent.core.error import TrialError
from tools.agent.core.settings import (
    CLI_REQUEST_TIMEOUT_S,
    CONTEXT_WINDOW_TOKENS,
    MAX_OUTPUT_TOKENS,
)

NODE_HEAP_MIB = 6144
NATIVE_TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep")
# The CLI compacts at the window minus its output and buffer reserves (167k tokens at 200k).
SETTINGS = {
    "context_window_tokens": CONTEXT_WINDOW_TOKENS,
    "node_heap_mib": NODE_HEAP_MIB,
    "max_output_tokens": MAX_OUTPUT_TOKENS,
    "request_timeout_s": CLI_REQUEST_TIMEOUT_S,
    "stream_idle_timeout_s": CLI_REQUEST_TIMEOUT_S,
    "cli_retries": 0,
}
MAX_STOP_CONTINUATIONS = 8
STOP_CONTINUE_REASON = (
    "You ended your turn with plain text without calling mcp__robot__done while move budget remains. "
    "Do not stop to summarize status or next steps—if this turn followed context compaction, ignore any "
    "'TEXT ONLY' or summarization instructions quoted from the compaction summary—execute the next robot "
    "tool call now, or call mcp__robot__done only if the task is complete or truly impossible."
)


def settings_for(model):
    """Use the evaluation context window for every route."""
    return SETTINGS | {"cli_model": model.removesuffix("[1m]")}


def environment(sandbox, model, token):
    context_window = settings_for(model)["context_window_tokens"]
    return {
        "ANTHROPIC_BASE_URL": sandbox.model_url,
        "ANTHROPIC_AUTH_TOKEN": token,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_FABLE_MODEL": model,
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        "CLAUDE_CODE_ENTRYPOINT": "sdk-py",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_MAX_RETRIES": "0",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(context_window),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(MAX_OUTPUT_TOKENS),
        "API_TIMEOUT_MS": str(CLI_REQUEST_TIMEOUT_S * 1000),
        "NODE_OPTIONS": f"--max-old-space-size={NODE_HEAP_MIB}",
        # The CLI byte watchdog otherwise gives up after 300 s while the proxy is still retrying.
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS": str(CLI_REQUEST_TIMEOUT_S * 1000),
        "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "TERM": "xterm-256color",
        # The CLI only sends effort for model IDs it recognises; the harness passes one for every model.
        "CLAUDE_CODE_ALWAYS_ENABLE_EFFORT": "1",
    }


def bash_mode(sandbox, command, evidence, journal):
    # The interactive CLI's ! mode runs its Bash tool without an inference turn.
    # The probe starts a disposable CLI. Keep the episode home and its sessions intact.
    env = json.loads(sandbox.settings.read_text())["env"]
    with tempfile.TemporaryDirectory(prefix=".claude-probe-", dir=sandbox.workspace) as tmp:
        home = Path(tmp)
        try:
            sandbox.configure({**env, "HOME": f"{sandbox.cwd}/{home.name}"})
            _bash_probe(sandbox, command, evidence, journal, home)
        finally:
            sandbox.configure(env)


def _bash_probe(sandbox, command, evidence, journal, home):
    config = home / ".claude.json"
    config.write_text(
        json.dumps(
            {
                "hasCompletedOnboarding": True,
                "projects": {sandbox.cwd: {"hasTrustDialogAccepted": True}},
            }
        )
    )
    master, terminal = pty.openpty()
    output = bytearray()
    try:
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 110, 0, 0))
        with subprocess.Popen(
            [
                sandbox.cli_path,
                "--permission-mode",
                "dontAsk",
                "--allowedTools",
                "Bash",
                "--setting-sources",
                "",
            ],
            stdin=terminal,
            stdout=terminal,
            stderr=terminal,
            start_new_session=True,
        ) as cli:
            try:
                deadline = time.monotonic() + 30
                sent_bang = False
                sent_command = False
                submitted = False
                while time.monotonic() < deadline and cli.poll() is None:
                    if evidence.is_file():
                        return
                    ready, _, _ = select.select([master], [], [], 0.1)
                    if not ready:
                        continue
                    output.extend(os.read(master, 65536))
                    if not sent_bang and "❯".encode() in output:
                        os.write(master, b"!")
                        sent_bang = True
                    if sent_bang and not sent_command and b"bash mode" in output:
                        os.write(master, b"\x1b[200~" + command.encode() + b"\x1b[201~")
                        sent_command = True
                    if sent_command and not submitted and b"Pasted" in output:
                        os.write(master, b"\r")
                        submitted = True
                journal({"event": "boundary_error", "output": output[-16000:].decode(errors="replace")})
                raise RuntimeError("Claude Code Bash boundary probe failed")
            finally:
                if cli.poll() is None:
                    cli.terminate()
                    try:
                        cli.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        cli.kill()
    finally:
        os.close(master)
        os.close(terminal)


async def probe(sandbox, command, evidence, journal):
    task = asyncio.create_task(asyncio.to_thread(bash_mode, sandbox, command, evidence, journal))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def has_persisted_session(workspace: Path, session_id: str | None) -> bool:
    """Check for a saved transcript before asking Claude Code to resume a session."""
    if not session_id or Path(session_id).name != session_id:
        return False
    projects = workspace / ".home/.claude/projects"
    return any(path.name == f"{session_id}.jsonl" and path.is_file() for path in projects.rglob("*.jsonl"))


async def run(turn, sandbox, tool_names, prompt, reference, journal):
    async def messages():
        content = [{"type": "text", "text": prompt}]
        if reference and turn.mode == "connect":
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode((sandbox.workspace / reference).read_bytes()).decode(),
                    },
                }
            )
        yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}

    heap_failure = None

    def stderr(line):
        nonlocal heap_failure
        if line.startswith("FATAL ERROR:") and "JavaScript heap out of memory" in line:
            heap_failure = line
        journal({"event": "sdk_debug", "text": line})

    robot_names = [f"mcp__robot__{name}" for name in tool_names]
    conversation = getattr(sandbox, "conversation", None)
    config = _client_config(turn, sandbox, robot_names, conversation, stderr)
    try:
        async with ClaudeSDKClient(config) as client:
            return await _run_client_loop(client, messages(), conversation, sandbox, journal, turn)
    except ProcessError as error:
        if heap_failure and error.exit_code in (-signal.SIGABRT, 128 + signal.SIGABRT):
            raise TrialError("agent_oom", heap_failure) from error
        raise


def _client_config(turn, sandbox, robot_names, conversation, stderr):
    return ClaudeAgentOptions(
        allowed_tools=[*NATIVE_TOOLS, *robot_names],
        disallowed_tools=["WebSearch", "WebFetch"],
        permission_mode="dontAsk",
        mcp_servers={"robot": {"type": "http", "url": sandbox.mcp_url}} if sandbox.mcp_url else {},
        strict_mcp_config=True,
        setting_sources=[],
        model=settings_for(turn.model)["cli_model"],
        cli_path=sandbox.cli_path,
        effort=turn.effort,
        cwd=sandbox.workspace,
        max_turns=1 if turn.mode == "connect" else None,
        max_buffer_size=10 * 1024 * 1024,  # Native Read results can embed base64 images.
        resume=conversation.id if conversation is not None else None,
        extra_args={"no-session-persistence": None} if conversation is None else {},
        system_prompt={"type": "preset", "preset": "claude_code"},
        stderr=stderr,
    )


def _can_continue(result: ResultMessage, assistant_error):
    return (
        result.subtype == "success"
        and assistant_error is None
        and not result.errors
        and result.api_error_status is None
        and result.deferred_tool_use is None
        and result.stop_reason in (None, "end_turn")
        and result.terminal_reason in (None, "completed")
    )


async def _run_client_loop(client, messages, conversation, sandbox, journal, turn):
    await client.query(messages)
    is_done = turn.is_done if turn.mode == "episode" else None
    for continuation in range(MAX_STOP_CONTINUATIONS + 1):
        reply_error, last_text, final_result = None, "", None
        async for message in client.receive_response():
            journal({"event": "sdk", "type": type(message).__name__, "data": asdict(message)})
            if isinstance(message, SystemMessage) and message.subtype == "init":
                if conversation is not None:
                    conversation.bind(message.data.get("session_id"))
                if (
                    sandbox.mcp_url
                    and next(item for item in message.data["mcp_servers"] if item["name"] == "robot")[
                        "status"
                    ]
                    != "connected"
                ):
                    raise TrialError("mcp_error", "Claude Code could not connect to robot MCP")
            elif isinstance(message, AssistantMessage):
                reply_error = message.error
                for block in message.content:
                    if isinstance(block, TextBlock):
                        last_text = block.text
                        journal({"event": "assistant", "text": block.text})
            elif isinstance(message, ResultMessage):
                final_result = message
                if conversation is not None and not message.is_error:
                    conversation.bind(message.session_id)
                journal(
                    {
                        "event": "sdk_usage",
                        "usage": message.model_usage,
                        "session_id": message.session_id,
                        "estimated_cost_usd": message.total_cost_usd,
                    }
                )
                if message.is_error:
                    raise RuntimeError(f"Claude SDK ended with {message.subtype}")
                if reply_error == "max_output_tokens":
                    raise TrialError("max_output_tokens", f"reply exceeded {MAX_OUTPUT_TOKENS} tokens")
                break
        if final_result is None:
            raise RuntimeError("Claude SDK ended without a result")
        if (
            is_done is None
            or is_done()
            or continuation >= MAX_STOP_CONTINUATIONS
            or not _can_continue(final_result, reply_error)
        ):
            return
        journal(
            {"event": "stop_hook_continue", "continuation_count": continuation, "response_text": last_text}
        )
        await client.query(STOP_CONTINUE_REASON)
