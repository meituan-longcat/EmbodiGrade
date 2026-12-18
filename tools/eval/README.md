# Zero-Shot evaluation

Run these commands from the root of a Git clone. The evaluator reads the Git index and `HEAD` to identify the scoring code. A source archive without Git metadata cannot run an evaluation.

| Suite | Task ID passed to `--task` | Tasks |
| --- | --- | ---: |
| Basic Skills 60 | `basic_skills_60` | 60 |
| Real TableTop manipulation 50 | `real_tabletop_manipulation_50` | 50 |

## Install and prepare the benchmark

Use Linux x86-64, Git, Python 3.12, `uv`, `patch` and an NVIDIA GPU with a CUDA 13-compatible driver and `nvidia-smi`. The installer syncs the locked dependencies, including two pinned GitHub repositories, and applies the Newton engine patch.

```bash
UV_PROJECT_ENVIRONMENT=.venv-zeroshot bash tools/installation/install.sh
.venv-zeroshot/bin/python -m tools.eval --help
```

Install the [task release](../../bench/suites/README.md) directly in `bench/suites/`. Each scene contains its own robot and objects. Use the matching evaluator revision so the packaged behavior scripts match the reviewed hashes in `bench/core/behavior.sha256`.

```bash
.venv-zeroshot/bin/python -m tools.eval tasks --task basic_skills_60 --split eval
.venv-zeroshot/bin/python -m tools.eval tasks --task real_tabletop_manipulation_50 --split eval
```

Only install trusted task bundles. Discovery and evaluation execute Python code from `tests/rubrics.py`. Check that discovery lists 60 and 50 items respectively. You can also pass a compatible custom `task.toml` through `--task`.

For each new evaluation, choose an unused `--output` path and pass the allocated physical GPU indices through `--gpus`. By default, the simulator chooses RTX or tiled rendering based on GPU type and available libraries. The tiled renderer shows collider geometry and omits authored materials. Keep the same backend across runs you compare or resume. Set `SIM_RENDERER=rtx` or `SIM_RENDERER=tiled` in the environment to pin it. If the RTX cache under `/log/ovrtx` is unwritable, set `OVRTX_CONFIG_CACHE_ROOT_PATH` to a writable directory before launch.

## Run a WebSocket policy

Start your own `sim.tools/1` service first. The evaluator connects to it as a WebSocket client. Pass one URL for all workers or one URL per GPU in the order listed in `--gpus`. Set a stable `--policy-id` on the first run if the same policy may later move to a different URL.

```bash
GPU=0
POLICY=ws://127.0.0.1:8000
OUTPUT=logs/eval/basic_skills_60/policy-smoke

.venv-zeroshot/bin/python -m tools.eval run \
  --policy "$POLICY" --task basic_skills_60 --gpus "$GPU" \
  --parallel 1 --task-items 59 --simulation-seed 0 --output "$OUTPUT"
```

### WebSocket protocol

The [worker](run/worker.py) opens a connection per episode and sends a binary MessagePack `start` packet with `task`, `observation`, `tools`, `trial_id` and stop state. The [serializer](run/policy_protocol.py) encodes NumPy arrays as maps with byte keys `__ndarray__`, `dtype`, `shape` and `data`.

Send one tool call per WebSocket message, using JSON text or a MessagePack map. Follow the advertised `tools` schemas. For instance, given a decoded `start` packet for an unfinished episode, this Python snippet constructs a `move` call that holds the initial pose for one control step.

```python
import json

obs = start["observation"]
reply = json.dumps({
    "name": "move",
    "arguments": {"actions": [obs["hold_action"]]},
    "source_observation": obs["source_observation"],
})
```

Read each `result` before sending another call. Check `ok` and `error`, update the observation from `result.observation` when present, and use the latest `source_observation` for `move`, `plan`, `solve_ik` and pixel arguments. Send `{"name":"done","arguments":{}}` to finish voluntarily. Stop when `finished` is true, including on the initial packet. Premature disconnects count as errors.

## Run an SDK agent

The simulator uses the allocated GPU. The SDK client launches the agent CLI in a Linux sandbox without direct access to the GPU, provider credentials or external network. A host proxy forwards model requests. Both SDK agents and reference replay require `/usr/bin/python3`, `/usr/bin/unshare`, and permission to create user, mount, network, IPC and PID namespaces. Check these capabilities on the host or in the container where you run the evaluator.

### Prepare the harness and provider

Choose a harness and its corresponding route key in the provider's `models` map.

| Harness | Route key | HTTPS endpoint |
| --- | --- | --- |
| `codex` | `responses` | Full Responses URL |
| `claudecode` | `anthropic` | Full Messages URL |
| `dsh` | `chat` | Full Chat Completions URL |
| `antigravity` | `gemini` if present, otherwise `chat` | Gemini base URL or full Chat Completions URL |

By default the evaluator reads provider files from `tools/agent/api/` and skips the template `provider.example.json`. To keep them outside the checkout, export `EMBODIGRADE_API_DIR` with the path to a private directory before running the commands below. This setting also applies to trajectory review and local price lookup.

The following example prepares Codex and copies the [provider template](../agent/api/provider.example.json) if needed. To reuse a prepared runtime, append `--source /path/to/runtime` to `prepare-harness`. The supplied directory should contain the harness's versioned subdirectory. The command verifies the pinned CLI checksums.

```bash
.venv-zeroshot/bin/python -m tools.eval prepare-harness codex
PROVIDERS=${EMBODIGRADE_API_DIR:-tools/agent/api}
install -d -m 700 "$PROVIDERS"
test -e "$PROVIDERS/example.json" || install -m 600 tools/agent/api/provider.example.json "$PROVIDERS/example.json"
```

Edit `$PROVIDERS/example.json` locally. Keep it as a regular file owned by the evaluator user with mode `600`. Use the filename stem (`example`) as `--provider` and the exact model key under `models` as `--model`. Replace the placeholder key and set the HTTPS endpoint for the route. Supported `auth` values are `bearer`, `x-api-key`, `raw` and `bearer_uid`. The last also requires `uid`. Keep credentials out of Git.

For Antigravity, a `gemini` route can use `"bridge": "gemini_to_openai"` with a full Chat Completions endpoint. The proxy converts the tool calls, images and response to the corresponding wire formats. Use `upstream_model` to map a local model alias to the model ID the Chat endpoint accepts. The optional `model_version_contains` field on a Gemini route checks a case-insensitive substring of the returned model version. Use `defaults` for missing request parameters and `overrides` for explicit replacements. Keep secrets out of these parameters because requests are recorded.

For cost estimates, supply `prices` in USD per million tokens for the applicable `input_tokens`, `output_tokens`, `cache_read_tokens` and `cache_write_tokens`. The optional `--max-cost` requires prices and stops a coordinator from admitting new agents once known costs reach the threshold. In-flight requests and incomplete usage reports can affect the final bill.

### Optional live provider check

This image probe runs a single agent turn without simulation or a GPU allocation. It sends data to the configured model and may incur charges. Retries can result in multiple requests.

```bash
MODEL=your-model-id
.venv-zeroshot/bin/python -m tools.eval run \
  --harness codex --provider example --model "$MODEL" \
  --check-provider --output logs/provider-probes
```

### Evaluate one task

```bash
GPU=0
MODEL=your-model-id
OUTPUT=logs/eval/basic_skills_60/agent-smoke

.venv-zeroshot/bin/python -m tools.eval run \
  --harness codex --provider example --model "$MODEL" \
  --task basic_skills_60 --gpus "$GPU" --parallel 1 --task-items 59 \
  --simulation-seed 0 --output "$OUTPUT"
```

The `agent` section of `run.json` records the provider, model, effective effort, route digest and harness settings. Pass `--effort` to override the configured value. Claude Code requests a 200,000-token window for evaluation and strips the optional `[1m]` suffix. DSH requests up to 64,000 output tokens. The upstream service may apply a different limit. Each evaluation request keeps the explicit image inputs and the newest tool images within a 50-image budget. The agent usage report records how many earlier tool images the proxy replaced with text.

## Optional trajectory review

Review is **off by default**. To enable it, append `--auto-agent-review --review-provider NAME --review-model MODEL` to the SDK evaluation command. Configure a multimodal `chat` route with streaming and JSON object support. Each valid attempt without a matching cached review can generate a separate billable request containing the task prompt, scoring information, sampled images and transcript excerpts. On resume, this can include earlier attempts in the same output directory. Confirm that you may share this data with the reviewer.

Automatic review runs after evaluation. It records its own status and estimated cost in `review_status.json` and the output of `tools.eval status`. A null cost means the total is unknown. Review failures leave the evaluation score and exit status unchanged.

To review a saved SDK run separately, set `OUTPUT` to its directory and supply the reviewer credentials through its local provider file.

```bash
REVIEW_PROVIDER=your-review-provider
REVIEW_MODEL=your-review-model
.venv-zeroshot/bin/python -m tools.eval.analyze.trajectory.review \
  --review-provider "$REVIEW_PROVIDER" --review-model "$REVIEW_MODEL" "$OUTPUT"
```

Both modes write `review.json` beside each reviewed `attempt.json` and a `review_summary.md` in the run directory.

## Replay a prepared reference

Obtain a matching reference trajectory separately. For a JSON reference, the evaluator uses `binding.seed` unless you pass `--simulation-seed`. Replay uses the simulator and sandbox without making model requests.

```bash
TASK=bench/suites/basic_skills_60/30_close_dish_cabinet_door/task.toml
REFERENCE=/path/to/reference-trajectory.json
GPU=0
OUTPUT=logs/eval/basic_skills_60/replay-smoke

.venv-zeroshot/bin/python -m tools.eval run \
  --harness replay --task "$TASK" --replay-commands "$REFERENCE" \
  --gpus "$GPU" --parallel 1 --output "$OUTPUT"
```

## Run a complete suite and inspect results

Omit `--task-items` to select the whole suite. Use `--task real_tabletop_manipulation_50` for Real TableTop manipulation 50. For a subset, pass zero-based indices or ascending ranges such as `--task-items 0-4,12`. For example, `--task-items 0` selects the task prefixed `01_` in the selected suite. Group results by suite and `task_item_id`. Inspect `skipped` in `run.json` for exclusions.

```bash
.venv-zeroshot/bin/python -m tools.eval status "$OUTPUT"
```

Each run writes `run.json`, `progress.json`, `summary.json` and the episode ledger at `meta/episode.jsonl`. Compare `planned`, `recorded` and `scored` before interpreting the success rate. `success_rate` is the fraction of scored episodes with `success=true`. `average_normalized_score` is the mean of `normalized_score` over the same episodes. Both include scored failures, exclude rows with `reward_valid=false`, and are null until an episode is scored. The `diagnostics` section in `summary.json` flags events such as a loss of success during settling without changing these metrics. Inspect `error_type` and `attempt_paths` to investigate errors.

During a live run, the simulator holds the last commanded pose for one simulated second when the task first meets its success conditions. If those conditions no longer hold at the end of the interval, the agent can continue when the task has not failed and both budgets allow another action. The attempt records these retries in `settle_retry_frames`. Reference replay follows the recorded command sequence and grades the final hold without asking for another action.

### Compare runs across a task rename

For runs from the same benchmark revision, pass a CSV with the columns `collection,index,old_id,new_id`. The index is zero-based within each suite. The report matches tasks by suite and ID, including runs that selected a single task. It leaves the source logs unchanged. Only combine runs with equivalent tasks and scoring rules.

```bash
.venv-zeroshot/bin/python -m tools.eval.rubrics --task-map task_ids.csv "$OLD_RUN" "$NEW_RUN"
```

Start a fresh output directory after a rename. To resume a previous run, use its original code and task packages.

## Resume an interrupted episode

To resume, repeat the original command with `--resume` and the same `--output`. Preserve the suite, selection, seed, inference and simulation budgets, robot tools, render profile and tested identity. The evaluator also checks SDK settings, route digest, effort, replay digest when applicable, task configuration, rubrics and scoring code. Use a new directory if these change or an older run lacks the required fields. If the repository moved, keep the same official suite or task path relative to `bench/suites/`.

For supported Newton scenes, the worker saves a checkpoint after each accepted command that advances the simulation and leaves the episode active. Each attempt retains the two most recent snapshots in `attempts/episode_*/recording_*/checkpoints/`. Keep the entire output directory private and resume only trusted runs. A checkpoint depends on its recording streams, scoring source and task package. If snapshot creation fails, the worker logs a warning and continues the episode without saving further snapshots.

With `--resume`, the worker checks `latest.json` in the last unfinished attempt. A compatible snapshot restores the simulation, scoring history, tool counters and recording position. Check the recording for a `resume` event and the restored frame. A missing or incompatible snapshot starts the episode at frame zero. Reference replay, cloth scenes and external force callbacks restart from the beginning.

Codex, Claude Code, Antigravity and DeepSeek Harness can also reconnect to a saved conversation when their local session data is available. If the saved Codex or Claude Code session is missing, the evaluator sends the task brief together with the restored observation context. Other clients must use the restored observation to continue. Keep the same account and client environment. Inspect usage and remaining budget before retrying. Interrupted upstream streams and truncated provider responses follow the transient server error policy.

Ordinary resume retains recorded invalid episodes. To retry a specific class of errors, append `--filter-error-type` once for each class, for example `--resume --filter-error-type worker_timeout`.

To join a running evaluation, wait for `run.json` and repeat the same command with `--resume` on another GPU allocation. All coordinators need the same shared output directory and a filesystem with atomic file creation and rename. Each coordinator claims one episode per worker and refreshes its claims every 15 seconds. The default stale-claim timeout is 180 seconds. Set `--claim-stale-timeout` in seconds to accommodate slower shared storage. Keep it above the heartbeat interval. A coordinator can finish its own work while the run status remains `running`. Check `tools.eval status` again after all coordinators exit.

For concurrent SDK runs, the cost limit applies to each coordinator's known usage, including usage already recorded when it joined. It cannot enforce a single shared spending limit. To review a shared run, use the separate review command after every coordinator finishes.
