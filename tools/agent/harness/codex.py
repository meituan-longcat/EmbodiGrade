"""Codex SDK harness."""

import json
import subprocess
from pathlib import Path

from openai_codex import ApprovalMode, AsyncCodex, CodexConfig, LocalImageInput, Sandbox, TextInput
from openai_codex.generated.v2_all import CommandExecResponse

from tools.agent.core.error import sdk_error_event
from tools.agent.core.settings import (
    CLI_REQUEST_TIMEOUT_S,
    CONTEXT_WINDOW_TOKENS,
    RESPONSES_IMAGE_LIMIT,
)

HOME = ".home/codex"
AUTO_COMPACT_TOKENS = 150_000
MAX_STOP_CONTINUATIONS = 8
STOP_CONTINUE_REASON = (
    "You ended your turn with plain text without calling done while move budget remains. "
    "Do not stop to summarize status or next steps—execute the next robot tool call now, "
    "or call done only if the task is complete or truly impossible."
)
SETTINGS = {
    "context_window_tokens": CONTEXT_WINDOW_TOKENS,
    "auto_compact_tokens": AUTO_COMPACT_TOKENS,
    "auto_compact_scope": "total",
    "response_image_limit": RESPONSES_IMAGE_LIMIT,
    "max_output_tokens": None,  # Codex sends no output limit.
    "stream_idle_timeout_s": CLI_REQUEST_TIMEOUT_S,
    "cli_retries": 0,
}


def environment(sandbox, _model, token):
    home = sandbox.workspace / HOME
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text(
        "check_for_update_on_startup = false\n"
        f"model_context_window = {CONTEXT_WINDOW_TOKENS}\n"
        f"model_auto_compact_token_limit = {AUTO_COMPACT_TOKENS}\n"
        'model_auto_compact_token_limit_scope = "total"\n'
        "\n[model_providers.eva]\n"
        'name = "EmbodiGrade"\n'
        f"base_url = {json.dumps(sandbox.model_url + '/v1')}\n"
        'env_key = "EVA_MODEL_TOKEN"\n'
        'wire_api = "responses"\n'
        "supports_websockets = false\n"
        "request_max_retries = 0\n"
        "stream_max_retries = 0\n"
        f"stream_idle_timeout_ms = {CLI_REQUEST_TIMEOUT_S * 1000}\n"
    )
    return {"CODEX_HOME": f"{sandbox.cwd}/{HOME}", "EVA_MODEL_TOKEN": token}


def config(sandbox):
    disabled = (
        "multi_agent",
        "multi_agent_v2",
        "apps",
        "plugins",
        "remote_plugin",
        "hooks",
        "goals",
        "browser_use",
        "computer_use",
        "code_mode",
        "image_generation",
        "enable_request_compression",
        "api_key_model_discovery",
    )
    return CodexConfig(
        codex_bin=str(sandbox.cli_path),
        cwd=str(sandbox.workspace),
        config_overrides=(
            'approval_policy="never"',
            'sandbox_mode="danger-full-access"',
            'web_search="disabled"',
            "allow_login_shell=false",
            "skills.bundled.enabled=false",
            *(f"features.{name}=false" for name in disabled),
        ),
    )


def catalog_override(sandbox, model):
    binary = sandbox.template / sandbox.binary.lstrip("/")
    listing = json.loads(subprocess.check_output([binary, "debug", "models", "--bundled"], text=True))
    bundled = {entry["slug"]: entry for entry in listing["models"]}
    # Third-party model IDs keep the CLI's own instructions and native tool settings via gpt-5.5.
    entry = {**bundled.get(model, bundled["gpt-5.5"]), "slug": model, "display_name": model}
    # Every model gets the robot tools declared up front instead of behind tool search.
    entry["supports_search_tool"] = False
    name = ".home/codex-models.json"
    (sandbox.workspace / name).write_text(json.dumps({"models": [entry]}))
    return (f"model_catalog_json={json.dumps(f'{sandbox.cwd}/{name}')}",)


async def probe(sandbox, command, evidence, journal):
    async with AsyncCodex(config(sandbox)) as client:
        result = await client._client.request(
            "command/exec",
            {
                "command": ["/bin/bash", "-c", command],
                "cwd": sandbox.cwd,
                "sandboxPolicy": {"type": "dangerFullAccess"},
                "timeoutMs": 10000,
            },
            response_model=CommandExecResponse,
        )
        journal({"event": "boundary_sdk", "data": result.model_dump(mode="json")})
        if result.exit_code or not evidence.is_file():
            raise RuntimeError("Codex command/exec boundary probe failed")


def has_persisted_session(workspace: Path, session_id: str | None) -> bool:
    """Check for a saved rollout before asking Codex to resume a thread."""
    if not session_id or Path(session_id).name != session_id:
        return False
    sessions = workspace / HOME / "sessions"
    suffix = f"-{session_id}.jsonl"
    return any(
        path.is_file() and (path.name == f"{session_id}.jsonl" or path.name.endswith(suffix))
        for path in sessions.rglob("*.jsonl")
    )


async def run(turn, sandbox, _tool_names, prompt, reference, journal):
    conversation = getattr(sandbox, "conversation", None)
    settings = config(sandbox)
    settings.config_overrides += catalog_override(sandbox, turn.model)
    if sandbox.mcp_url:
        settings.config_overrides += (
            f"mcp_servers.robot={{url={json.dumps(sandbox.mcp_url)},required=true}}",
        )
    async with AsyncCodex(settings) as client:
        thread_args = dict(
            model=turn.model,
            model_provider="eva",
            cwd=sandbox.cwd,
            sandbox=Sandbox.full_access,
            approval_mode=ApprovalMode.deny_all,
        )
        if conversation is not None and conversation.id is not None:
            thread = await client.thread_resume(conversation.id, **thread_args)
        else:
            thread = await client.thread_start(ephemeral=conversation is None, **thread_args)
        if conversation is not None:
            conversation.bind(thread.id)
        content = [TextInput(prompt)]
        if turn.mode == "connect":
            content.append(LocalImageInput(f"{sandbox.cwd}/{reference}"))
        last_text, terminal_error = await _turn(thread, content, turn.effort, journal)
        is_done = turn.is_done if turn.mode == "episode" else None
        continuations = 0
        while (
            not terminal_error
            and is_done is not None
            and not is_done()
            and continuations < MAX_STOP_CONTINUATIONS
        ):
            journal(
                {
                    "event": "stop_hook_continue",
                    "continuation_count": continuations,
                    "response_text": last_text,
                }
            )
            continuations += 1
            last_text, terminal_error = await _turn(
                thread, [TextInput(STOP_CONTINUE_REASON)], turn.effort, journal
            )


async def _turn(thread, content, effort, journal):
    inference = await thread.turn(content, effort=effort, approval_mode=ApprovalMode.deny_all)
    latest_usage = None
    last_text = ""
    terminal_error = False
    try:
        async for notification in inference.stream():
            payload = notification.payload
            data = (
                payload.model_dump(mode="json", by_alias=True) if hasattr(payload, "model_dump") else payload
            )
            row = {"event": "sdk", "type": notification.method, "data": data}
            journal(row)
            if sdk_error_event(row) is not None:
                terminal_error = True
            if notification.method == "thread/tokenUsage/updated":
                latest_usage = data["tokenUsage"]["total"]
            if notification.method == "item/completed" and data["item"]["type"] == "agentMessage":
                last_text = data["item"]["text"]
                journal({"event": "assistant", "text": last_text})
            if notification.method == "turn/completed" and data["turn"]["status"] != "completed":
                raise RuntimeError(f"Codex SDK turn did not complete: {data['turn'].get('error')}")
    finally:
        if latest_usage is not None:
            journal({"event": "sdk_usage", "usage": latest_usage})
    return last_text, terminal_error
