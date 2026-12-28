"""Standalone example for the EmbodiGrade evaluator's --policy."""

import argparse

import msgpack
from websockets.sync.server import ServerConnection, serve


def solve(start: dict, ws: ServerConnection) -> None:
    """Replace this example with your policy's per-episode decision loop."""
    cameras = start["robot_description"]["cameras"]
    views = {"cameras": [cameras[0]["name"]]} if cameras else {}
    reply = call(ws, "get_observation", **views)
    if reply["finished"]:
        return

    observation = reply["result"]["observation"]
    reply = call(ws, "move", source=observation["source_observation"], actions=[observation["hold_action"]])
    if not reply["finished"]:
        call(ws, "done")


def call(ws: ServerConnection, name: str, *, source: str | None = None, **arguments) -> dict:
    message = {"name": name, "arguments": arguments}
    if source is not None:
        message["source_observation"] = source
    ws.send(msgpack.packb(message))
    packet = msgpack.unpackb(ws.recv())
    if not packet["ok"]:
        raise RuntimeError(f"{name}: {packet['error']}")
    return packet


def handle_episode(ws: ServerConnection) -> None:
    start = msgpack.unpackb(ws.recv())
    if start["protocol"] != "sim.tools/1" or start["type"] != "start":
        raise ValueError("Expected a sim.tools/1 start packet")
    if not start["finished"]:
        solve(start, ws)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with serve(handle_episode, args.host, args.port, compression=None, max_size=None) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
