"""Project model proxy and harness events into an ATIF trajectory."""

import json
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "ATIF-v1.8"
FILENAME = "trajectory.json"
HISTORY = {"anthropic": "messages", "responses": "input", "chat": "messages", "gemini": "contents"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
IMAGE_MEDIA = {".png": "image/png", ".gif": "image/gif", ".webp": "image/webp"}


def tool_observation(packet: dict) -> dict | None:
    """Read camera metadata from structured robot results, including results without cameras."""
    result = packet.get("result")
    return result.get("observation") if isinstance(result, dict) else None


def read_trajectory(path: Path) -> dict:
    trajectory = json.loads(path.read_text())
    if trajectory["schema_version"] != SCHEMA:
        raise ValueError(f"Unsupported trajectory schema version {trajectory['schema_version']}")
    return trajectory


def apply_request(protocol, previous, row):
    patch = row["request"]
    if row["base"]:
        return patch
    key = HISTORY[protocol]
    return (
        {name: value for name, value in previous.items() if name not in row["removed"]}
        | patch
        | {key: previous[key] + patch[key]}
    )


def anthropic_output(response: dict) -> Iterator[tuple[str, dict]]:
    for block in response.get("content", ()):
        match block["type"]:
            case "text":
                yield "text", {"text": block["text"]}
            case "image" | "image_url" | "output_image":
                yield "text", {"part": block}
            case "thinking":
                yield "reasoning", {"text": block["thinking"]}
            case "tool_use" | "server_tool_use":
                if "partial_json" not in block:
                    yield "tool_call", dict(id=block["id"], name=block["name"], arguments=block["input"])


def responses_output(response: dict) -> Iterator[tuple[str, dict]]:
    for item in response.get("output", ()):
        match item["type"]:
            case "message":
                for part in item["content"]:
                    if part["type"] in {"output_text", "refusal"}:
                        yield (
                            "text",
                            {"text": part["text"] if part["type"] == "output_text" else part["refusal"]},
                        )
                    elif part["type"] in {"image", "image_url", "output_image"}:
                        yield "text", {"part": part}
            case "reasoning":
                for part in (*item.get("summary", ()), *(item.get("content") or ())):
                    if part["type"] in {"summary_text", "reasoning_text"}:
                        yield "reasoning", {"text": part["text"]}
            case "function_call" | "custom_tool_call":
                arguments = item.get("arguments", item.get("input", ""))
                yield (
                    "tool_call",
                    dict(
                        id=item["call_id"],
                        name="__".join(filter(None, (item.get("namespace"), item["name"]))),
                        arguments=arguments,
                    ),
                )


def chat_output(response: dict) -> Iterator[tuple[str, dict]]:
    for choice in response.get("choices", ()):
        message = choice["message"]
        if text := message.get("reasoning_content") or message.get("reasoning"):
            yield "reasoning", {"text": text}
        if text := message.get("content"):
            if isinstance(text, str):
                yield "text", {"text": text}
            else:
                for part in text:
                    if part["type"] == "text":
                        yield "text", {"text": part["text"]}
                    elif part["type"] in {"image", "image_url", "output_image"}:
                        yield "text", {"part": part}
        if refusal := message.get("refusal"):
            yield "text", {"text": refusal}
        for tool in message.get("tool_calls") or ():
            if tool.get("type") == "function":
                function = tool["function"]
                yield "tool_call", dict(id=tool["id"], name=function["name"], arguments=function["arguments"])


def gemini_output(response: dict) -> Iterator[tuple[str, dict]]:
    for candidate in response.get("candidates", ()):
        for part in (candidate.get("content") or {}).get("parts") or ():
            if part.get("thought") and (text := part.get("text")):
                yield "reasoning", {"text": text}
            elif text := part.get("text"):
                yield "text", {"text": text}
            elif call := part.get("functionCall"):
                yield (
                    "tool_call",
                    dict(
                        id=call.get("id"),
                        name=call["name"],
                        arguments=call.get("args", {}),
                    ),
                )
            elif "inlineData" in part:
                yield "text", {"part": part}


OUTPUT = {
    "anthropic": anthropic_output,
    "responses": responses_output,
    "chat": chat_output,
    "gemini": gemini_output,
}


def request_content(
    protocol: str, request: dict, *, gemini_calls=None
) -> Iterator[tuple[str | None, object, bool]]:
    """Yield user attachments and tool replies, including their native call identifiers."""
    history = request.get(HISTORY[protocol])
    if not isinstance(history, list):
        return
    if protocol == "gemini" and gemini_calls:
        # A compacted history can start midway through a session. Match its replies
        # to the corresponding suffix of model calls, in order within each name.
        remaining = defaultdict(int)
        for message in history:
            for part in message.get("parts") or ():
                if reply := part.get("functionResponse"):
                    remaining[reply.get("name")] += 1
    for message in history:
        if protocol == "gemini":
            for part in message.get("parts") or ():
                if reply := part.get("functionResponse"):
                    items = []
                    if "response" in reply:
                        resp = reply["response"]
                        items.append(resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False))
                    items.extend(reply.get("parts") or ())
                    call_id = reply.get("id")
                    if gemini_calls:
                        name = reply.get("name")
                        calls = gemini_calls.get(name, ())
                        if not call_id and remaining[name] <= len(calls):
                            call_id = calls[-remaining[name]]
                        remaining[name] -= 1
                    yield call_id, items, False
                elif "inlineData" in part:
                    yield None, [part], False
            continue
        role = message.get("role")
        content = message.get("content")
        if message.get("type") in {"function_call_output", "custom_tool_call_output"}:
            yield message["call_id"], message["output"], False
        elif role == "tool":
            yield message.get("tool_call_id"), content, False
        elif role == "user" and isinstance(content, list):
            for part in content:
                if part["type"] == "tool_result":
                    yield part["tool_use_id"], part.get("content"), part.get("is_error", False)
                elif part["type"] in {"image", "image_url", "input_image", "output_image"}:
                    yield None, [part], False


def image_payload(part: dict) -> tuple[dict | str, str] | None:
    if isinstance(inline := part.get("inlineData"), dict) and "data" in inline:
        return inline["data"], inline.get("mimeType", "image/jpeg")
    if part.get("type") == "image":
        if source := part.get("source"):
            if source["type"] == "base64":
                return source["data"], source["media_type"]
        elif "data" in part:
            return part["data"], part.get("mimeType", "image/jpeg")
    elif part.get("type") in {"image_url", "input_image", "output_image"} and (url := part.get("image_url")):
        url = url.get("url", url) if isinstance(url, dict) else url
        if isinstance(url, (dict, str)):
            return url, ""
    return None


def arguments_object(arguments: dict | str) -> dict | str:
    if not isinstance(arguments, str):
        return arguments
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        # Native custom tools use a string, and interrupted or invalid JSON is displayable output.
        return arguments
    return parsed if isinstance(parsed, dict) else arguments


def image_part(path: str, media_type: str | None = None) -> dict:
    media_type = media_type or IMAGE_MEDIA.get(Path(path).suffix.lower(), "image/jpeg")
    return {"type": "image", "source": {"path": path, "media_type": media_type}}


def content_parts(content, filename=None) -> Iterator[dict]:
    if isinstance(content, str):
        if content:
            yield {"type": "text", "text": content}
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                yield from content_parts(part)
                continue
            kind = part.get("type")
            if kind in {"text", "input_text", "output_text", "summary_text", "reasoning_text"} or (
                kind is None and isinstance(part.get("text"), str)
            ):
                yield from content_parts(part.get("text"))
            elif kind == "refusal":
                yield from content_parts(part.get("refusal"))
            elif image := image_payload(part):
                payload, media_type = image
                if isinstance(payload, dict):
                    yield image_part(payload["path"], media_type or payload["data_url"].split(";")[0][5:])
                elif payload.startswith(("https://", "http://")):
                    yield image_part(payload, media_type or None)
                elif filename and "<base64:" in payload:
                    yield image_part(f"sandbox/workspace/{filename.removeprefix('/work/')}", media_type)
            elif kind == "image" and (source := part.get("source")) and source.get("type") == "url":
                yield image_part(source["url"], source.get("media_type"))


def multimodal(parts: list[dict]) -> str | list[dict]:
    if all(part["type"] == "text" for part in parts):
        return "\n".join(part["text"] for part in parts)
    return parts


def token_metrics(billing: dict) -> dict:
    tokens = billing["usage"]
    metrics = {"extra": {"tokens": tokens}}
    if "input_tokens" in tokens:
        metrics["prompt_tokens"] = sum(
            tokens.get(key, 0) for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens")
        )
    if "output_tokens" in tokens:
        metrics["completion_tokens"] = tokens["output_tokens"]
    if "cache_read_tokens" in tokens:
        metrics["cached_tokens"] = tokens["cache_read_tokens"]
    if billing.get("cost") is not None:
        metrics["cost_usd"] = billing["cost"]
    return metrics


@dataclass
class Tool:
    step: dict
    call: dict
    returned: bool = False
    sdk_result: dict | None = None

    def observe(self, content, **extra):
        observation = self.step.setdefault("observation", {"results": []})
        result = {"source_call_id": self.call["tool_call_id"], "content": content, "extra": extra}
        observation["results"].append(result)
        return result


@dataclass
class Inference:
    step: dict
    inputs: list[dict] = field(default_factory=list)


class Trajectory:
    def __init__(self, folder, metadata, session):
        self.folder = folder
        self.metadata = metadata
        self.protocol = metadata["protocol"]
        self.session = session
        self.steps = []
        self.requests = {}
        self.last_request = {}
        self.responses = {}
        self.parents = {}
        self.owners = {}
        self.children = defaultdict(list)
        self.calls = {}
        self.gemini_calls = defaultdict(list)
        self.robot = defaultdict(deque)
        self.pending_robot = defaultdict(deque)
        self.seen_turns = defaultdict(set)
        self.boundaries = {}
        self.copied_context = defaultdict(set)
        self.root_thread = None
        self.definitions = None
        self.frame = 0
        self.prompt = None
        self.assistant = None

    def consume(self, row):
        event = row["event"]
        when = row.get("time") or row.get("timestamp")
        if isinstance(when, (float, int)):
            when = datetime.fromtimestamp(when, UTC).isoformat()
        match event:
            case "model_request":
                self.request(row, when)
            case "model_response":
                self.response(row)
            case "model_usage":
                step = self.requests[row["id"]].step
                step["metrics"] = token_metrics(row)
                step["extra"]["billing"] = {
                    k: v
                    for k, v in row.items()
                    if k not in {"event", "id", "time", "timestamp", "usage", "cost"}
                }
            case "tool_call":
                self.dispatch(row, when)
            case "tool_result":
                self.tool_result(row, when)
            case "user":
                self.prompt = row["text"]
                parts = list(content_parts(self.prompt))
                if (path := row.get("image_path")) is not None:
                    parts.append(image_part(path))
                self.step("user", multimodal(parts), when, task_prompt=True)
            case "assistant":
                self.assistant = row["text"], when
            case "sdk":
                self.sdk(row, when)
            case (
                "upstream_error"
                | "agent_error"
                | "cost_exhausted"
                | "boundary_error"
                | "episode_finished_at_reset"
            ):
                self.step(
                    "system",
                    row.get("error", event),
                    when,
                    event=event,
                    details={k: v for k, v in row.items() if k != "event"},
                )

    def step(self, source, message, when, **extra):
        step = {"source": source, "message": message, "extra": {"frame": self.frame, **extra}}
        if when is not None:
            step["timestamp"] = when
        self.steps.append(step)
        return step

    def request(self, row, when):
        patch = row["request"]
        request = self.last_request = apply_request(self.protocol, self.last_request, row)
        key = HISTORY[self.protocol]
        thread = (
            (request.get("client_metadata") or {}).get("thread_id") if self.protocol == "responses" else None
        )
        if self.root_thread is None:
            self.root_thread = thread
        owner = self.thread_owner(thread)
        items = history_items(patch.get(key))
        if self.definitions is None and "tools" in request:
            self.definitions = request["tools"]
        inputs = []
        for system in ("system", "instructions"):
            if parts := list(content_parts(request.get(system))):
                self.input_turn(owner, "system", parts, when, inputs)
        if isinstance(sys_inst := request.get("systemInstruction"), dict) and (
            parts := list(content_parts(sys_inst.get("parts")))
        ):
            self.input_turn(owner, "system", parts, when, inputs)
        markers = {self.context_key(item) for item in items if self.is_compaction(item)}
        if markers - self.copied_context[owner]:
            self.compact(owner, when, {})
        self.copied_context[owner].update(markers)
        boundary = self.boundaries.pop(owner, None)
        if boundary is not None:
            self.replacement(boundary, history_items(request.get(key)), request)
        replies = request if self.protocol == "gemini" else patch
        for call_id, content, is_error in request_content(
            self.protocol, replies, gemini_calls=self.gemini_calls
        ):
            tool = self.calls.get(call_id)
            if tool is None or tool.returned:
                continue
            tool.returned = True
            arguments = tool.call["arguments"]
            filename = next(
                (
                    arguments[k]
                    for k in ("file_path", "path", "filename", "AbsolutePath")
                    if isinstance(arguments.get(k), str)
                ),
                None,
            )
            parts = list(content_parts(content, filename))
            tool.observe(multimodal(parts), timestamp=when, is_error=is_error, origin="model_input")
        for item in items:
            role = item.get("role")
            if role in {"user", "system", "developer"}:
                raw_content = item.get("content") if "content" in item else item.get("parts")
                parts = list(content_parts(raw_content))
                self.input_turn(
                    owner, "user" if role == "user" else "system", parts, when, inputs, emit=boundary is None
                )
        model = request.get("model") or self.metadata.get("model", "")
        effort = (request.get("reasoning") or {}).get("effort") or request.get("reasoning_effort")
        effort = (
            effort
            or (request.get("output_config") or {}).get("effort")
            or ((request.get("generationConfig") or {}).get("thinkingConfig") or {}).get("thinkingLevel")
            or self.metadata.get("effort")
        )
        step = self.step("agent", "", when, request_id=row["id"])
        step.update(model_name=model, llm_call_count=1)
        if effort is not None:
            step["reasoning_effort"] = effort
        inference = Inference(step, inputs)
        self.set_owner(inference, owner)
        self.requests[row["id"]] = inference

    def input_turn(self, owner, source, parts, when, inputs, *, emit=True):
        parts = [part for part in parts if part.get("text") != self.prompt or source != "user"]
        # Base requests can repeat the same context after provider/CLI history edits.
        seen = self.seen_turns[owner]
        new = [part for part in parts if (source, self.context_key(part)) not in seen]
        seen.update((source, self.context_key(part)) for part in new)
        if emit and new:
            inputs.append(self.step(source, multimodal(new), when))

    @staticmethod
    def context_key(item):
        return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def response(self, row):
        response = row["response"] or {}
        inference = self.requests[row["id"]]
        step = inference.step
        message, reasoning = [], []
        for kind, item in OUTPUT[self.protocol](response):
            if kind == "tool_call":
                if not row.get("incomplete"):
                    self.add_call(step, item)
            elif kind == "reasoning":
                reasoning.append(item["text"])
            elif "part" in item:
                message.extend(content_parts([item["part"]]))
            else:
                message.extend(content_parts(item["text"]))
        step["message"] = multimodal(message)
        if reasoning:
            step["reasoning_content"] = "\n".join(reasoning)
        # Only Anthropic content blocks carry server tool results; other protocols may reuse the key.
        blocks = response.get("content") or () if self.protocol == "anthropic" else ()
        for block in blocks:
            if call_id := block.get("tool_use_id"):
                content = block.get("content")
                self.sdk_result(
                    call_id,
                    content if isinstance(content, (str, list)) else self.context_key(content),
                    isinstance(content, dict) and "error_code" in content,
                    step.get("timestamp"),
                )
        if response_id := response.get("id") or response.get("responseId"):
            self.responses[response_id] = inference
            if parent := self.parents.get(response_id):
                self.assign_parent(inference, parent)
        if error := response.get("error"):
            step["extra"]["error"] = error

    def add_call(self, step, item):
        call_id, name = item["id"], item["name"]
        if self.protocol == "gemini" and not call_id:
            call_id = f"gemini-{len(self.calls) + 1}"
        if call_id in self.calls:
            return
        if self.protocol == "gemini":
            self.gemini_calls[name].append(call_id)
        arguments = arguments_object(item["arguments"])
        if not isinstance(arguments, dict):
            arguments = {"input": arguments}
        call = {"tool_call_id": call_id, "function_name": name, "arguments": arguments}
        step.setdefault("tool_calls", []).append(call)
        tool = self.calls[call_id] = Tool(step, call)
        if self.robot_name(name) is not None:
            self.robot[self.robot_key(self.robot_name(name), arguments)].append(tool)

    @staticmethod
    def robot_name(name):
        for prefix in ("mcp__robot__", "mcp_robot_"):
            if name.startswith(prefix):
                return name.removeprefix(prefix)
        return None

    @staticmethod
    def robot_key(name, arguments):
        return name, json.dumps(arguments, sort_keys=True, ensure_ascii=False)

    def dispatch(self, row, when):
        name, args = row["name"], row["arguments"]
        operation_id = row.get("operation_id")
        candidates = self.robot[self.robot_key(name, args)] if operation_id is None else None
        if candidates:
            tool = candidates.popleft()
        else:
            step = self.step("agent", "", when)
            step["llm_call_count"] = 0
            call_id = operation_id or f"mcp-{len(self.steps)}"
            function_name = f"mcp__robot__{name}"
            call = {"tool_call_id": call_id, "function_name": function_name, "arguments": args}
            step["tool_calls"] = [call]
            tool = self.calls[call_id] = Tool(step, call)
        tool.call["extra"] = {"timestamp": when, "frame": self.frame}
        if source := row.get("source_ref"):
            tool.call["extra"]["source_ref"] = source
        self.pending_robot[operation_id or row.get("mcp_id", name)].append(tool)

    def tool_result(self, row, when):
        name, packet = row["name"], row["result"]
        self.frame = (packet.get("status") or {}).get("sim_steps_used", self.frame)
        pending = self.pending_robot[row.get("operation_id") or row.get("mcp_id", name)]
        if pending:
            tool = pending.popleft()
            parts = list(content_parts(json.dumps(packet, ensure_ascii=False)))
            observation = tool_observation(packet) or {}
            for image in observation.get("images", ()):
                if "path" in image:
                    parts.append(image_part(f"sandbox/workspace/{image['path'].removeprefix('/work/')}"))
            tool.observe(
                multimodal(parts),
                timestamp=when,
                frame=self.frame,
                origin="robot",
                is_error=packet.get("ok") is False,
            )

    def sdk(self, row, when):
        kind, data = row.get("type"), row["data"]
        if kind == "SystemMessage" and data["subtype"] == "compact_boundary":
            self.compact(self.session, when, data["data"]["compact_metadata"])
        elif kind == "AssistantMessage" and (parent := data.get("parent_tool_use_id")):
            if response_id := data.get("message_id"):
                self.parents[response_id] = parent
                if response_id in self.responses:
                    self.assign_parent(self.responses[response_id], parent)
        elif kind == "UserMessage" and isinstance(content := data["content"], list):
            for result in content:
                if call_id := result.get("tool_use_id"):
                    self.sdk_result(call_id, result.get("content"), result.get("is_error"), when)
        elif kind == "item/completed":
            item = data["item"]
            match item["type"]:
                case "contextCompaction":
                    self.compact(self.thread_owner(data["threadId"]), when, {"item_id": item["id"]})
                case "collabAgentToolCall" if item["tool"] == "spawnAgent":
                    for thread in item["receiverThreadIds"]:
                        self.link_child(item["id"], self.thread_owner(thread))
                case "commandExecution":
                    self.sdk_result(
                        item["id"], item.get("aggregatedOutput"), bool(item.get("exitCode")), when
                    )
                case "mcpToolCall":
                    result = item.get("result") or {}
                    error = item.get("error")
                    self.sdk_result(
                        item["id"],
                        result.get("content") or (self.context_key(error) if error else ""),
                        bool(error) or result.get("isError"),
                        when,
                    )
                case "imageView":
                    path = f"sandbox/workspace/{item['path'].removeprefix('/work/')}"
                    if (self.folder / path).is_file():
                        self.sdk_result(item["id"], None, False, when, image=image_part(path))
        elif isinstance(data.get("payload"), dict) and data.get("method") == "session.event":
            event = data["payload"]["event"]
            if event["type"] == "tool/result":
                result = event["data"]["message"]
                self.sdk_result(result["toolCallId"], result["content"], result["isError"], when)
        elif kind == "thread/compacted":
            self.compact(self.thread_owner(data["threadId"]), when, {})
        elif kind == "turn/started" and self.root_thread is None:
            self.root_thread = data["threadId"]
        elif kind == "ResultMessage" and data.get("is_error"):
            self.step("system", data.get("result") or data["subtype"], when, event="sdk_error")

    def sdk_result(self, call_id, content, is_error, when, *, image=None):
        if tool := self.calls.get(call_id):
            parts = list(content_parts(content))
            if image is not None:
                parts.append(image)
            if parts or is_error:
                tool.sdk_result = {
                    "source_call_id": call_id,
                    "content": multimodal(parts),
                    "extra": {"origin": "sdk", "timestamp": when, "is_error": bool(is_error)},
                }

    def thread_owner(self, thread):
        return f"thread-{thread}" if thread and thread != self.root_thread else self.session

    def set_owner(self, inference, owner):
        for step in (*inference.inputs, inference.step):
            self.owners[id(step)] = owner

    def link_child(self, parent, child):
        if child not in self.children[parent]:
            self.children[parent].append(child)

    def assign_parent(self, inference, parent):
        child_id = f"tool-{parent}"
        self.set_owner(inference, child_id)
        self.link_child(parent, child_id)

    def compact(self, owner, when, metadata):
        if owner not in self.boundaries:
            boundary = self.step(
                "system",
                "Context compacted",
                when,
                context_management={"type": "compaction", "boundary": "replace"},
                compact_metadata=metadata,
            )
            self.owners[id(boundary)] = owner
            self.boundaries[owner] = boundary

    @staticmethod
    def is_compaction(item):
        return item.get("type") in {"compaction", "context_compaction"}

    def replacement(self, boundary, items, request):
        parts = list(content_parts(request.get("system") or request.get("instructions")))
        for item in items:
            if self.is_compaction(item):
                parts.append({"type": "text", "text": self.context_key(item)})
                continue
            block = list(content_parts(item.get("content")))
            if block:
                parts.append({"type": "text", "text": f"[{item.get('role', item.get('type', 'context'))}]"})
                parts.extend(block)
            elif "output" in item:
                parts.extend(content_parts(item["output"]))
        boundary["observation"] = {"results": [{"content": multimodal(parts)}]}

    def document(self, archive, final=False, cost_without_requests=None):
        if final and self.assistant is not None:
            text, when = self.assistant
            latest = next(
                (
                    step["message"]
                    for step in reversed(self.steps)
                    if step["source"] == "agent" and step["message"]
                ),
                None,
            )
            if text != latest:
                self.step("agent", text, when)["llm_call_count"] = 0
            self.assistant = None
        metadata = self.metadata
        agent = {
            "name": metadata["harness"],
            "version": metadata["cli_version"],
            "model_name": metadata["model"],
        }
        if self.definitions is not None:
            agent["tool_definitions"] = self.definitions
        linked = {
            child for parent, children in self.children.items() if parent in self.calls for child in children
        }
        steps = defaultdict(list)
        for step in self.steps:
            owner = self.owners.get(id(step), self.session)
            steps[owner if owner in linked else self.session].append(step)

        def build(identifier):
            own, children = [], []
            for step in steps[identifier]:
                current = {**step, "step_id": len(own) + 1}
                own.append(current)
                results = current.get("observation", {}).get("results", [])
                observed = {result.get("source_call_id") for result in results}
                additional = []
                for call in step.get("tool_calls", ()):
                    call_id = call["tool_call_id"]
                    if call_id not in observed and (result := self.calls[call_id].sdk_result):
                        additional.append(result)
                    for child_id in self.children.get(call_id, ()):
                        children.append(build(child_id))
                        additional.append(
                            {
                                "source_call_id": call_id,
                                "subagent_trajectory_ref": [{"trajectory_id": child_id}],
                            }
                        )
                if additional:
                    current["observation"] = {"results": [*results, *additional]}
            metrics = [step["metrics"] for step in own if "metrics" in step]
            metrics.extend(child["final_metrics"] for child in children)
            identity = (
                agent
                if identifier == self.session
                else {
                    **agent,
                    "model_name": next(
                        (step["model_name"] for step in own if "model_name" in step), agent["model_name"]
                    ),
                }
            )
            doc = {
                "schema_version": SCHEMA,
                "session_id": self.session,
                "trajectory_id": identifier,
                "agent": identity,
                "steps": own,
                "final_metrics": total_metrics(metrics, len(own)),
            }
            if children:
                doc["subagent_trajectories"] = children
            return doc

        document = build(self.session)
        document["extra"] = {"run_metadata": metadata, "archive": archive}
        if not self.requests and cost_without_requests is not None:
            document["final_metrics"]["total_cost_usd"] = cost_without_requests
        return document


def history_items(history):
    return [{"role": "user", "content": history}] if isinstance(history, str) else history or []


def total_metrics(metrics, steps):
    total = {"total_steps": steps}
    for name in ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd"):
        key = f"total_{name}"
        values = [metric.get(key, metric.get(name)) for metric in metrics]
        if any(value is not None for value in values):
            total[key] = sum(value for value in values if value is not None)
    tokens = {}
    for metric in metrics:
        for key, count in metric.get("extra", {}).get("tokens", {}).items():
            tokens[key] = tokens.get(key, 0) + count
    total["extra"] = {"tokens": tokens}
    return total
