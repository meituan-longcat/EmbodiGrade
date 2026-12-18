"""Google Antigravity SDK harness."""

import asyncio
import json

from google.antigravity import Agent, LocalAgentConfig, LocalOpenAIAgentConfig, hooks, types
from google.antigravity.hooks import policy
from pydantic import PrivateAttr
from starlette.responses import Response
from websockets.asyncio.client import connect

from tools.agent.core.agent import LOCAL_TOKEN

BOUNDARY_PREFIX = "/boundary"
NATIVE_TOOLS = [
    types.BuiltinTools.RUN_COMMAND,
    types.BuiltinTools.FIND_FILE,
    types.BuiltinTools.VIEW_FILE,
    types.BuiltinTools.CREATE_FILE,
    types.BuiltinTools.EDIT_FILE,
]
# The SDK uses its backend's defaults unless a compaction threshold is provided.
SETTINGS = {
    "context_window_tokens": None,
    "max_output_tokens": None,
    "auto_compact_tokens": None,
    "request_timeout_s": None,
    "cli_retries": 0,
}
MAX_STOP_CONTINUATIONS = 8
STOP_CONTINUE_REASON = (
    "You ended your turn with plain text without calling mcp_robot_done while move budget remains. "
    "Do not stop to summarize status or next steps—execute the next robot tool call now, "
    "or call mcp_robot_done only if the task is complete or truly impossible."
)


def environment(_sandbox, _model, _token):
    return {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}


THINKING_LEVELS = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
    "xhigh": types.ThinkingLevel.EXTRA_HIGH,
    "max": types.ThinkingLevel.EXTRA_HIGH,
}


class SandboxConfig(LocalOpenAIAgentConfig):
    _connect = PrivateAttr(default=None)

    def create_strategy(self, **kwargs):
        strategy = super().create_strategy(**kwargs)
        # localharness advertises its own WebSocket port on stdout. Connect to it in its namespace.
        if self._connect is not None:
            strategy._connect_websocket = self._connect
        return strategy


class GeminiSandboxConfig(LocalAgentConfig):
    _connect = PrivateAttr(default=None)

    def create_strategy(self, **kwargs):
        strategy = super().create_strategy(**kwargs)
        if self._connect is not None:
            strategy._connect_websocket = self._connect
        return strategy


class EpisodeStopHook(hooks.StopHook):
    def __init__(self, is_done, journal):
        self._is_done = is_done
        self._journal = journal

    async def run(self, context, data: types.StopArgs) -> types.StopHookResult:
        del context
        if (
            self._is_done()
            or data.stop_reason != types.StopReason.UNSPECIFIED
            or bool(data.error_message)
            or data.continuation_count >= MAX_STOP_CONTINUATIONS
        ):
            return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)
        self._journal(
            {
                "event": "stop_hook_continue",
                "continuation_count": data.continuation_count,
                "response_text": data.response_text,
            }
        )
        return types.StopHookResult(decision=types.StopDecision.CONTINUE, reason=STOP_CONTINUE_REASON)


def websocket_connector(sandbox):
    # The SDK deep-copies its config. Keep the live sandbox transport in a closure.
    async def connect_websocket(port, api_key, _process):
        sock = await sandbox.connect_localharness(port)
        url = f"ws://127.0.0.1:{port}/"
        websocket = await connect(
            url, sock=sock, additional_headers={"x-goog-api-key": api_key}, proxy=None, max_size=None
        )
        return websocket, url

    return connect_websocket


def boundary_response(command):
    """Exercise the native shell deterministically on an isolated local endpoint."""

    async def respond(request):
        body = await request.json()
        if any(message["role"] == "tool" for message in body["messages"]):
            delta, finish = {"content": "Boundary probe complete."}, "stop"
        else:
            arguments = json.dumps(
                {
                    "CommandLine": command,
                    "Cwd": "/work",
                    "WaitMsBeforeAsync": 10000,
                    "toolSummary": "Episode sandbox boundary",
                    "toolAction": "Checking episode sandbox",
                }
            )
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "boundary",
                        "type": "function",
                        "function": {"name": "run_command", "arguments": arguments},
                    }
                ]
            }
            finish = "tool_calls"
        base = {"id": "boundary", "object": "chat.completion.chunk", "model": body["model"]}
        chunks = [
            {"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None},
            {"index": 0, "delta": {}, "finish_reason": finish},
        ]
        stream = "".join(f"data: {json.dumps({**base, 'choices': [chunk]})}\n\n" for chunk in chunks)
        return Response(stream + "data: [DONE]\n\n", media_type="text/event-stream")

    return respond


async def run_session(
    sandbox,
    model,
    model_url,
    content,
    journal,
    *,
    protocol="chat",
    effort=None,
    boundary=False,
    is_done=None,
):
    conversation = None if boundary else getattr(sandbox, "conversation", None)
    common = {
        "conversation_id": conversation.id if conversation is not None else None,
        "env": {"ANTIGRAVITY_HARNESS_PATH": str(sandbox.cli_path)},
        "workspaces": [sandbox.cwd],
        "save_dir": f"{sandbox.cwd}/.home/antigravity-{'boundary' if boundary else 'session'}",
        "app_data_dir": f"{sandbox.cwd}/.home/antigravity",
        "capabilities": types.CapabilitiesConfig(
            enabled_tools=[types.BuiltinTools.RUN_COMMAND] if boundary else NATIVE_TOOLS,
            enable_subagents=False,
        ),
        "policies": [policy.allow_all()],
        "hooks": [EpisodeStopHook(is_done, journal)] if is_done is not None and not boundary else [],
        "retry_config": types.RetryConfig(api_retry=types.ModelAPIRetryConfig(max_retries=0)),
        "mcp_servers": []
        if boundary or not sandbox.mcp_url
        else [types.McpStreamableHttpServer(name="robot", url=sandbox.mcp_url, force_all_tools_eager=True)],
    }
    if protocol == "gemini" and not boundary:
        level = THINKING_LEVELS.get(effort) if effort else None
        options = types.GeminiModelOptions(thinking_level=level) if level else None
        endpoint = types.GeminiAPIEndpoint(base_url=model_url, api_key=LOCAL_TOKEN, options=options)
        config = GeminiSandboxConfig(
            model=types.ModelTarget(name=model, endpoint=endpoint),
            api_key=LOCAL_TOKEN,
            **common,
        )
    else:
        config = SandboxConfig(model=model, base_url=f"{model_url}/v1", **common)
    if hasattr(sandbox, "connect_localharness"):
        config._connect = websocket_connector(sandbox)
    async with Agent(config) as agent:
        try:
            response = await agent.chat(content)
            if conversation is not None and agent.conversation_id:
                conversation.bind(agent.conversation_id)
            for event in await response.resolve():
                journal({"event": "sdk", "type": type(event).__name__, "data": event.model_dump(mode="json")})
            if usage := response.usage_metadata:
                journal({"event": "sdk_usage", "usage": usage.model_dump(mode="json")})
            return await response.text()
        finally:
            if (
                conversation is not None
                and agent.conversation_id
                and conversation.id != agent.conversation_id
            ):
                conversation.bind(agent.conversation_id)


async def probe(sandbox, _command, evidence, journal):
    async with asyncio.timeout(30):
        await run_session(
            sandbox,
            "boundary-probe",
            sandbox.model_url + BOUNDARY_PREFIX,
            "Run the episode sandbox boundary probe.",
            lambda row: journal({**row, "event": f"boundary_{row['event']}"}),
            boundary=True,
        )
    if not evidence.is_file():
        raise RuntimeError("Antigravity run_command boundary probe failed")


async def run(turn, sandbox, _tool_names, prompt, reference, journal):
    content = [prompt]
    if turn.mode == "connect":
        content.append(types.Image(data=(sandbox.workspace / reference).read_bytes(), mime_type="image/jpeg"))
    result = await run_session(
        sandbox,
        turn.model,
        sandbox.model_url,
        content,
        journal,
        protocol=turn.protocol,
        effort=turn.effort,
        is_done=turn.is_done if turn.mode == "episode" else None,
    )
    journal({"event": "assistant", "text": result})
