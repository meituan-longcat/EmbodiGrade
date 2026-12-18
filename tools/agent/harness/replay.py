"""Replay recorded robot control commands through the episode's Streamable HTTP MCP proxy."""

import asyncio
import json
import shlex
import sys
from itertools import islice
from pathlib import Path
from urllib.request import Request, urlopen

SETTINGS = {"transport": "streamable-http", "model_calls": 0}
TRAJECTORY_FILE = "trajectory.jsonl"
COMMAND_TOOL = "replay_commands"
CHUNK_SIZE = 128


def environment(_sandbox, _model, _token):
    return {}


async def probe(sandbox, command, evidence, _journal):
    # The replay runtime is already the Python interpreter used by the boundary probe.
    _, *arguments = shlex.split(command)
    await _execute(sandbox, *arguments)
    if not evidence.is_file():
        raise RuntimeError("Replay sandbox did not produce boundary evidence")


async def run(_turn, sandbox, _tool_names, _prompt, _reference, journal):
    result = await _execute(
        sandbox, "-c", Path(__file__).read_text(), sandbox.mcp_url, f"/work/{TRAJECTORY_FILE}"
    )
    journal({"event": "assistant", "text": f"Replayed {json.loads(result)} recorded control steps."})


def replay(url, path):
    """Send the committed command timeline in batches, then finish the episode."""
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}

    def send(method, params=None, request_id=None):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if request_id is not None:
            message["id"] = request_id
        with urlopen(Request(url, json.dumps(message).encode(), headers)) as response:
            body = response.read()
        if request_id is None:
            return None
        reply = json.loads(body)
        if reply.get("id") != request_id or "error" in reply:
            raise ValueError(f"MCP {method} failed: {reply}")
        return reply["result"]

    negotiated = send(
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "replay", "version": "1"},
        },
        0,
    )
    headers["MCP-Protocol-Version"] = negotiated["protocolVersion"]
    send("notifications/initialized")

    def call(name, arguments, request_id):
        reply = send("tools/call", {"name": name, "arguments": arguments}, request_id)
        packet = json.loads(reply["content"][0]["text"])
        if not packet["ok"]:
            raise ValueError(f"MCP {name} failed: {packet['error']}")

    count = 0
    request_id = 1
    with Path(path).open() as stream:
        while rows := [json.loads(line) for line in islice(stream, CHUNK_SIZE)]:
            call(COMMAND_TOOL, {"commands": rows}, request_id)
            count += len(rows)
            request_id += 1
    call("done", {}, request_id)
    return count


async def _execute(sandbox, *arguments):
    process = await asyncio.create_subprocess_exec(
        sandbox.cli_path, *arguments, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        output, errors = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        raise RuntimeError(errors.decode(errors="replace").strip())
    return output.decode()


if __name__ == "__main__":
    print(json.dumps(replay(*sys.argv[1:])))
