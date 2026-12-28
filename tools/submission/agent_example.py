"""Standalone example for the EmbodiGrade evaluator's --agent-endpoint."""

import argparse
import base64
import json
import logging
from ipaddress import IPv4Address
from urllib.parse import urlsplit

import httpx
from aiohttp import web
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

EVALUATOR_HOST = web.AppKey("evaluator_host", str)


async def solve(episode: dict, robot: ClientSession) -> None:
    """Replace this example with your agent's per-episode decision loop."""
    cameras = episode["robot_description"]["cameras"]
    views = {"cameras": [cameras[0]["name"]]} if cameras else {}
    reply = await call(robot, "get_observation", **views)
    if reply["finished"]:
        return

    observation = reply["result"]["observation"]
    if cameras and "mcp_token" in episode:
        jpeg = observation["images"][0]["jpeg"]
        frame = base64.b64decode(jpeg["data"], validate=True)
        if not frame.startswith(b"\xff\xd8"):
            raise ValueError("Expected a JPEG frame from the evaluator")
    # Exercise one control step without choosing a task-specific target.
    reply = await call(robot, "move", actions=[observation["hold_action"]])
    if not reply["finished"]:
        await call(robot, "done")


async def call(robot: ClientSession, name: str, **arguments) -> dict:
    """Return the full tool packet, including the terminal flag and remaining budget information."""
    result = await robot.call_tool(name, arguments)
    if result.isError:
        raise RuntimeError(f"{name}: {result.content[0].text}")
    packet = json.loads(result.content[0].text)
    if not packet["ok"]:
        raise RuntimeError(f"{name}: {packet['error']}")
    return packet


async def handle_episode(request: web.Request) -> web.Response:
    if request.remote != request.app[EVALUATOR_HOST]:
        raise web.HTTPForbidden(text="Unexpected evaluator address")
    episode = await request.json()
    if episode["finished"]:
        return web.Response(status=204)

    callback = urlsplit(episode["mcp_url"])
    if (
        callback.hostname != request.app[EVALUATOR_HOST]
        or callback.scheme != "http"
        or callback.path != "/mcp"
    ):
        raise web.HTTPForbidden(text="Unexpected MCP callback URL")
    token = episode.get("mcp_token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with (
            httpx.AsyncClient(trust_env=False, timeout=600, headers=headers) as http,
            streamable_http_client(episode["mcp_url"], http_client=http) as (read, write, _),
            ClientSession(read, write) as robot,
        ):
            await robot.initialize()
            await solve(episode, robot)
    except Exception as error:
        logging.exception("Episode failed")
        return web.json_response({"error_type": "unknown", "error": str(error)})
    return web.Response(status=204)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="local IPv4 address to listen on")
    parser.add_argument(
        "--evaluator-host", type=IPv4Address, default="127.0.0.1", help="allowed evaluator IPv4"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = web.Application()
    app[EVALUATOR_HOST] = str(args.evaluator_host)
    app.router.add_post("/episode", handle_episode)
    web.run_app(app, host=args.host, port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
