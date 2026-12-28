# Submit a service for EmbodiGrade Zero-Shot evaluation

Host your model and send the evaluation team the protocol and a reachable service URL. Keep the service online for the evaluation. You provide the inference hardware. The team selects tasks, runs the simulator, enforces the budgets, records the trajectories and scores each episode. You can keep your model weights, source code and credentials on your own machine.

| Service | Example URL for local testing | Connection |
| --- | --- | --- |
| [WebSocket policy](policy_example.py) | `ws://127.0.0.1:8766` | The evaluator opens one connection per episode. All messages use that connection. |
| [HTTP agent with MCP](agent_example.py) | `http://127.0.0.1:8765/episode` | The evaluator posts the task to the agent. The agent connects back to a temporary port on the evaluator. |

Use WebSocket if only the evaluator can initiate a connection. Use Streamable HTTP MCP if both hosts can reach each other. The examples use plain HTTP and WebSocket on a trusted network. The loopback addresses below work when both processes run on the same machine.

## Start a service

Use Python 3.12 and run one of the following examples from this directory. Both are standalone. Each observes the robot, holds its pose for one control step and calls `done` if the episode is still active. Replace `solve()` with your model's decision loop.

### WebSocket policy

Install `websockets==16.1.1` and `msgpack==1.2.4`.

```bash
python -B policy_example.py --host 127.0.0.1 --port 8766
```

The first MessagePack packet is a `sim.tools/1` message of type `start`. Read the tool definitions in `start["tools"]`. Send one call at a time and wait for its result. For `move`, `plan`, `solve_ik` and pixel queries, pass the latest `source_observation` as the `source` argument of `call()`. Camera images in `observation["images"][i]["jpeg"]` are JPEG bytes. During long inference, send a text frame containing `sim.tools/1 activity` to report progress.

### HTTP agent with MCP

Install `aiohttp==3.14.5`, `httpx==0.28.1` and `mcp==1.30.0`.

```bash
python -B agent_example.py --host 127.0.0.1 --port 8765 --evaluator-host 127.0.0.1
```

For each `POST /episode`, connect to the supplied `mcp_url` and use `await robot.list_tools()` to discover the tools. Keep the request open until the episode ends, then return HTTP 204. During long inference, send a POST to `/activity` on the callback host and port.

With `--mcp-host`, the evaluator sends a fresh `mcp_token` for each episode. Use `Authorization: Bearer <mcp_token>` for both `/mcp` and `/activity`. The example sets this header on the MCP client. Keep the token in memory for that episode only. Decode `observation["images"][i]["jpeg"]["data"]` from Base64 to get JPEG bytes. Depth frames, when requested and available, use the same encoding for NPZ bytes in `observation["depth_frames"][camera]["data"]`.

For local agents with a shared filesystem, omitting `--mcp-host` enables camera files. The request includes `recording`, and image paths are relative to `<recording>/agent/sandbox/workspace/`.

## Connect your model

1. Read the instruction from `episode["task"]` or `start["task"]`. Check `robot_description` for camera names, units and `action_layout`. Keep concurrent episodes independent.
2. Call `get_observation` and read `reply["result"]["observation"]`. The examples request the first available camera. Omit `cameras` for robot state alone.
3. Replace `[observation["hold_action"]]` with a sequence of whole-body actions. Each row covers one control step. Each accepted `move` uses one inference step. Check `reply["status"]` for usage and limits.
4. Stop as soon as `finished` is true. Otherwise, call `done` when the task is complete. The examples raise an exception on rejected calls. Your model can use the returned error to adjust the next action.

## Check an episode on the evaluator

Follow the [evaluation setup](../eval/README.md) and install the [public task packages](../../bench/suites/README.md). From the checkout root, select an available GPU and one task.

```bash
gpu=0
task=bench/suites/basic_skills_60/02_place_pencils_in_cup/task.toml
```

Run the command for the selected service.

```bash
.venv-zeroshot/bin/python -m tools.eval run --task "$task" --max-trials 1 --gpus "$gpu" \
  --policy ws://127.0.0.1:8766
```

```bash
.venv-zeroshot/bin/python -m tools.eval run --task "$task" --max-trials 1 --gpus "$gpu" \
  --agent-endpoint http://127.0.0.1:8765/episode --mcp-host 127.0.0.1
```

For separate machines, set the service's `--host` and the URL in `--policy` or `--agent-endpoint` to the service's reachable address. For MCP, set both `--evaluator-host` and `--mcp-host` to the evaluator's reachable IPv4 address. Use the final `/episode` URL directly. The agent checks the sender and callback address against `--evaluator-host`.

The sample hold action is expected to score zero on this task. Check `summary.json` for one valid episode and zero invalid episodes. Inspect `meta/episode.jsonl` for the score and `attempts/episode_*/recording_*/calls.jsonl` for the tool sequence.
