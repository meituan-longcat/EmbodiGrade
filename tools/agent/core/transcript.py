"""Publish ATIF and retain a compact, reversible archive of its source events."""

import base64
import gzip
import hashlib
import json
import os
import zlib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from tools.agent.core.trajectory import HISTORY, IMAGE_SUFFIXES, Trajectory, apply_request, read_trajectory

ARCHIVE = "events.jsonl.gz"


def pack(events):
    data = json.dumps(events, ensure_ascii=False, separators=(",", ":")).encode()
    return base64.b64encode(zlib.compress(data)).decode("ascii")


def unpack(data):
    return json.loads(zlib.decompress(base64.b64decode(data)))


def map_images(value, transform, transform_url):
    if isinstance(value, list):
        return [map_images(item, transform, transform_url) for item in value]
    if isinstance(value, dict):
        if value.get("type") == "image":
            if value.get("source", {}).get("type") == "base64":
                source = value["source"]
                return {**value, "source": {**source, "data": transform(source["data"])}}
            if "data" in value:
                return {**value, "data": transform(value["data"])}
        if (
            isinstance(inline := value.get("inlineData"), dict)
            and "data" in inline
            and str(inline.get("mimeType", "")).startswith("image/")
        ):
            return {**value, "inlineData": {**inline, "data": transform(inline["data"])}}
        if value.get("type") in ("image_url", "input_image", "output_image") and "image_url" in value:
            url = value["image_url"]
            if isinstance(url, dict) and "url" in url:
                url = {**url, "url": transform_url(url["url"])}
            else:
                url = transform_url(url)
            return {**value, "image_url": url}
        return {key: map_images(item, transform, transform_url) for key, item in value.items()}
    return value


class ImageArchive:
    def __init__(self, folder):
        self.folder = folder
        self.observations = folder / "observations"
        self.paths = {}
        self.indexed = set()
        self.loaded = {}

    def store(self, encoded):
        data = base64.b64decode(encoded, validate=True)
        digest = hashlib.sha256(data).hexdigest()
        if digest in self.paths:
            cached = self.paths[digest]
            if cached.suffix.lower() != ".image" and (not cached.is_file() or cached.read_bytes() != data):
                self.paths.pop(digest, None)
                self.indexed.discard(cached)
        if digest not in self.paths:
            for path in sorted(self.observations.iterdir()) if self.observations.is_dir() else ():
                if path.suffix.lower() in IMAGE_SUFFIXES and path not in self.indexed:
                    self.paths.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
                    self.indexed.add(path)
        if digest not in self.paths:
            self.observations.mkdir(exist_ok=True)
            path = self.observations / f"{digest}.image"
            with NamedTemporaryFile(dir=self.observations, delete=False) as stream:
                try:
                    stream.write(data)
                    stream.flush()
                    if hashlib.sha256(Path(stream.name).read_bytes()).hexdigest() != digest:
                        raise ValueError(f"image archive write failed for {path}")
                    os.replace(stream.name, path)
                finally:
                    Path(stream.name).unlink(missing_ok=True)
            self.paths[digest] = path
        path = self.paths[digest]
        if path.read_bytes() != data:
            raise ValueError(f"image archive bytes differ at {path}")
        reference = {"sha256": digest, "path": path.relative_to(self.folder).as_posix()}
        canonical = base64.b64encode(data).decode("ascii")
        if encoded != canonical:
            prefix = next(
                (i for i, (a, b) in enumerate(zip(encoded, canonical, strict=False)) if a != b),
                min(len(encoded), len(canonical)),
            )
            reference["encoding"] = [prefix, encoded[prefix:]]
        return reference

    def load(self, reference):
        if isinstance(reference, str):
            return reference
        key = reference["path"], reference["sha256"]
        if key not in self.loaded:
            data = (self.folder / key[0]).read_bytes()
            if hashlib.sha256(data).hexdigest() != key[1]:
                raise ValueError(f"image archive hash mismatch at {key[0]}")
            self.loaded[key] = base64.b64encode(data).decode("ascii")
        encoded = self.loaded[key]
        if "encoding" in reference:
            prefix, suffix = reference["encoding"]
            encoded = encoded[:prefix] + suffix
        return encoded

    def archive(self, value):
        def store_url(url):
            if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
                prefix, encoded = url.split(",", 1)
                return {"data_url": prefix, **self.store(encoded)}
            return url

        return map_images(value, self.store, store_url)

    def restore(self, value):
        def load_url(url):
            return (
                f"{url['data_url']},{self.load(url)}" if isinstance(url, dict) and "data_url" in url else url
            )

        return map_images(value, self.load, load_url)


def equal_json(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_json(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(equal_json(a, b) for a, b in zip(left, right, strict=True))
    return repr(left) == repr(right) if isinstance(left, float) else left == right


class Transcript:
    def __init__(self, path, metadata, session, redact, encode_binary):
        self.path = path
        self.archive = path.with_name(ARCHIVE)
        self.protocol = metadata["protocol"]
        self.trajectory = Trajectory(path.parent, metadata, session)
        self.redact = redact
        self.encode_binary = encode_binary
        self.images = ImageArchive(path.parent)
        self.previous = {}
        self.sdk = None
        self.lock = Lock()
        self.buffer = []
        self.write({"event": "run_metadata", **metadata})
        self.publish()

    def write(self, row):
        self.buffer.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    def flush_archive(self):
        if self.buffer:
            fd = os.open(self.archive, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "ab") as stream:
                stream.write(gzip.compress("".join(self.buffer).encode(), compresslevel=3))
            self.buffer.clear()

    def publish(self, *, final=False, empty_cost=None):
        self.flush_archive()
        document = self.trajectory.document(self.archive.name, final, empty_cost)
        with NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            pending = Path(stream.name)
            try:
                json.dump(document, stream, ensure_ascii=False, separators=(",", ":"))
                stream.write("\n")
                stream.flush()
                pending.replace(self.path)
            finally:
                pending.unlink(missing_ok=True)

    def request(self, row):
        request, previous = row["request"], self.previous
        key = HISTORY[self.protocol]
        history, prior = request.get(key), previous.get(key)
        base = (
            not isinstance(history, list)
            or not isinstance(prior, list)
            or not equal_json(history[: len(prior)], prior)
        )
        if base:
            return {**row, "base": True, "request": self.images.archive(request)}
        changed = {
            k: v
            for k, v in request.items()
            if k != key and (k not in previous or not equal_json(v, previous[k]))
        }
        changed[key] = history[len(prior) :]
        removed = sorted(previous.keys() - request.keys())
        return {**row, "base": False, "request": self.images.archive(changed), "removed": removed}

    def response(self, request_id, events, streamed, *, complete):
        events = [json.loads(self.redact(json.dumps(event, ensure_ascii=False))) for event in events]
        archived = self.images.archive(events)
        row = {
            "event": "model_response",
            "id": request_id,
            "response": assemble(self.protocol, archived) if complete else None,
        }
        if streamed and archived:
            row["stream"] = pack(archived)
        if not complete:
            row["incomplete"] = True
        row["timestamp"] = datetime.now(UTC).isoformat()
        self(row, archived=True)
        return row["response"]

    def flush(self, empty_cost=None):
        with self.lock:
            self.flush_sdk()
            self.publish(final=True, empty_cost=empty_cost)

    def flush_sdk(self):
        if self.sdk is not None:
            row, parts = self.sdk
            row["data"]["delta"] = "".join(parts)
            row["delta_lengths"] = [len(part) for part in parts]
            self.write(row)
            self.sdk = None

    def __call__(self, row, *, archived=False):
        with self.lock:
            event = row["event"]
            if (
                event == "sdk"
                and row.get("type", "").lower().endswith("delta")
                and "delta_lengths" not in row
            ):
                data = row["data"]
                identity = {**row, "data": {key: value for key, value in data.items() if key != "delta"}}
                if self.sdk is None or self.sdk[0] != identity:
                    self.flush_sdk()
                    self.sdk = identity, []
                self.sdk[1].append(self.redact(data["delta"]))
                return
            self.flush_sdk()
            if not archived:
                if event == "model_request":
                    request = row["request"]
                    row = self.request(row)
                    self.previous = request
                else:
                    row = self.images.archive(row)
                row = json.loads(self.redact(json.dumps(row, ensure_ascii=False, default=self.encode_binary)))
                row.setdefault("timestamp", datetime.now(UTC).isoformat())
            self.write(row)
            projected = row
            if event == "model_response" and row.get("incomplete") and "stream" in row:
                projected = {**row, "response": assemble(self.protocol, unpack(row["stream"]))}
            self.trajectory.consume(projected)
            if event in {"user", "model_response", "tool_result", "agent_error"}:
                self.publish()
            elif event == "model_request":
                self.flush_archive()


def merge_delta(target, patch):
    for key, value in patch.items():
        if isinstance(value, dict):
            merge_delta(target.setdefault(key, {}), value)
        elif isinstance(value, list):
            items = target.setdefault(key, {})
            for item in value:
                merge_delta(items.setdefault(item["index"], {}), item)
        elif isinstance(value, str) and key not in {"type", "role"}:
            target[key] = target.get(key, "") + value
        elif value is not None or key not in target:
            target[key] = value


def chat_response(events):
    response, choices = {}, {}
    for event in events:
        response.update(
            {key: value for key, value in event.items() if key != "choices" and value is not None}
        )
        for item in event.get("choices", ()):
            choice = choices.setdefault(item["index"], {"message": {}})
            merge_delta(choice["message"], item["delta"])
            choice.update({key: value for key, value in item.items() if key != "delta"})
    for choice in choices.values():
        message = choice["message"]
        if "tool_calls" in message:
            message["tool_calls"] = list(message["tool_calls"].values())
    return {**response, "object": "chat.completion", "choices": list(choices.values())}


def _apply_anthropic_block_deltas(block, delta):
    """Apply accumulated Anthropic content_block_delta fields without assuming str-only values."""
    for key, parts in delta.items():
        if all(isinstance(part, str) for part in parts):
            text = "".join(parts)
            if key == "partial_json":
                # A tool called without arguments streams only empty fragments; its input stays {}.
                try:
                    block["input"] = json.loads(text) if text else block.get("input", {})
                except json.JSONDecodeError:
                    block["input"] = None
                    block["partial_json"] = text
            else:
                existing = block.get(key, "")
                block[key] = (existing if isinstance(existing, str) else "") + text
        elif isinstance(block.get(key), list):
            block[key] = [*block[key], *parts]
        elif len(parts) == 1:
            block[key] = parts[0]
        else:
            block[key] = parts


def anthropic_response(events):
    message, blocks, fields = {}, {}, {}
    for event in events:
        kind = event["type"]
        if kind == "message_start":
            message = {**event["message"], "usage": dict(event["message"].get("usage", {}))}
        elif kind == "content_block_start":
            blocks[event["index"]] = event["content_block"].copy()
        elif kind == "content_block_delta":
            field = fields.setdefault(event["index"], {})
            for key, part in event["delta"].items():
                if key != "type":
                    field.setdefault(key, []).append(part)
        elif kind == "content_block_stop":
            _apply_anthropic_block_deltas(blocks[event["index"]], fields.pop(event["index"], {}))
        elif kind == "message_delta":
            message.update(event["delta"])
            message.setdefault("usage", {}).update(event.get("usage", {}))
    for index, delta in fields.items():
        _apply_anthropic_block_deltas(blocks[index], delta)
    return {**message, "content": [*message.get("content", ()), *blocks.values()]}


def responses_response(events):
    for event in reversed(events):
        if event.get("type") in {"response.completed", "response.incomplete", "response.failed"}:
            return event["response"]
    response, items = {}, {}
    for event in events:
        kind = event.get("type", "")
        if "response" in event:
            response = event["response"].copy()
        if kind in {"response.output_item.added", "response.output_item.done"}:
            items[event["output_index"]] = event["item"].copy()
        elif kind == "response.function_call_arguments.delta":
            item = items[event["output_index"]]
            item["arguments"] += event["delta"]
        elif kind in {"response.content_part.added", "response.reasoning_summary_part.added"}:
            key = "summary" if kind == "response.reasoning_summary_part.added" else "content"
            item = items[event["output_index"]]
            item[key] = [*item.get(key, ()), event["part"].copy()]
        elif kind in {
            "response.output_text.delta",
            "response.reasoning_text.delta",
            "response.refusal.delta",
            "response.reasoning_summary_text.delta",
        }:
            item = items[event["output_index"]]
            if kind == "response.reasoning_summary_text.delta":
                part = item["summary"][event["summary_index"]]
            else:
                part = item["content"][event["content_index"]]
            field = "refusal" if kind == "response.refusal.delta" else "text"
            part[field] += event["delta"]
    return {**response, "output": list(items.values())}


def gemini_response(events):
    response = {}
    candidates = {}
    for event in events:
        for key in ("responseId", "modelVersion", "usageMetadata", "promptFeedback"):
            if key in event:
                response[key] = event[key]
        for candidate in event.get("candidates") or ():
            index = candidate.get("index", 0)
            target = candidates.setdefault(index, {"index": index, "content": {"role": "model", "parts": []}})
            if "finishReason" in candidate:
                target["finishReason"] = candidate["finishReason"]
            content = candidate.get("content") or {}
            if role := content.get("role"):
                target["content"]["role"] = role
            parts = target["content"]["parts"]
            for part in content.get("parts") or ():
                if (
                    "text" in part
                    and len(part) <= (2 if "thought" in part else 1)
                    and parts
                    and "text" in parts[-1]
                    and bool(parts[-1].get("thought")) == bool(part.get("thought"))
                    and "thoughtSignature" not in parts[-1]
                ):
                    parts[-1]["text"] += part["text"]
                else:
                    parts.append(part.copy())
    return {**response, "candidates": [candidates[i] for i in sorted(candidates)]}


def assemble(protocol, events):
    if not events:
        return None
    first = events[0]
    if protocol == "anthropic" and first.get("type") == "message_start":
        return anthropic_response(events)
    if protocol == "responses" and first.get("type", "").startswith("response."):
        return responses_response(events)
    if protocol == "chat" and first.get("object") == "chat.completion.chunk":
        return chat_response(events)
    if protocol == "gemini":
        return gemini_response(events)
    return first


def restore_transcript(path, fragments=False):
    """Yield full request/response records, optionally expanding original stream fragments."""
    trajectory = read_trajectory(path)
    archive = path.with_name(trajectory["extra"]["archive"])
    images = ImageArchive(path.parent)
    previous = {}
    with gzip.open(archive, "rt", encoding="utf-8") as source:
        header = json.loads(next(source))
        protocol = header["protocol"]
        yield header
        for line in source:
            row = json.loads(line)
            event = row["event"]
            if event == "model_request":
                previous = apply_request(protocol, previous, row)
                restored = {"event": event, "id": row["id"], "request": images.restore(previous)}
                if "image_context" in row:
                    restored["image_context"] = row["image_context"]
                yield restored
            elif event == "model_response" and fragments:
                events = unpack(row["stream"]) if "stream" in row else [row["response"]]
                for response in events:
                    if response is not None:
                        yield {"event": event, "id": row["id"], "response": images.restore(response)}
            elif event == "sdk" and "delta_lengths" in row:
                delta = row["data"]["delta"]
                offset = 0
                for length in row.pop("delta_lengths"):
                    yield {**row, "data": {**row["data"], "delta": delta[offset : offset + length]}}
                    offset += length
            else:
                row.pop("stream", None)
                yield images.restore(row)
