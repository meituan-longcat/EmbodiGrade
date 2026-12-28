"""Model proxy, robot MCP forwarding and one isolated SDK agent turn."""

import asyncio
import base64
import json
import os
import stat
import subprocess
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from email.utils import mktime_tz, parsedate_tz
from importlib import metadata
from random import uniform
from secrets import token_urlsafe
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.requests import ClientDisconnect, Request
from starlette.responses import PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from tools.agent.core.bridge import (
    format_gemini_sse,
    gemini_to_openai_request,
    openai_to_gemini_response,
)
from tools.agent.core.error import (
    MODEL_VERSION_MISMATCH,
    RETRYABLE_PROVIDER_ERRORS,
    TrialError,
    error_boundary,
    response_stop_error_type,
    sdk_exception,
    upstream_error,
)
from tools.agent.core.sandbox import Runtime
from tools.agent.core.settings import (
    API,
    EMPTY_REFUSAL_MAX_RETRIES,
    EMPTY_REFUSAL_RETRY_DELAY_S,
    HARNESS_VERSION,
    MODEL_RATE_LIMIT_MAX_DELAY_S,
    MODEL_REQUEST_RETRIES,
    MODEL_REQUEST_TIMEOUT_S,
    MODEL_RETRY_DELAY_S,
    MODEL_STREAM_IDLE_S,
    MODEL_TRANSIENT_ERROR_MAX_DELAY_S,
    MODEL_VERSION_MISMATCH_MAX_RETRIES,
    MODEL_VERSION_MISMATCH_RETRY_DELAY_S,
    RESPONSES_IMAGE_LIMIT,
    ROOT,
)
from tools.agent.core.trajectory import FILENAME, HISTORY
from tools.agent.core.transcript import Transcript, anthropic_response

# Model provider routes, proxy, and per-request usage.

ROUTES = {
    "anthropic": "/v1/messages",
    "responses": "/v1/responses",
    "chat": "/v1/chat/completions",
    "gemini": "/v1beta/models/",
}
TOOL_CALL_EXTRA_FIELDS = ("provider_specific_fields", "extra_content")
LOCAL_TOKEN = token_urlsafe(32)


def provider_files(directory, family=None):
    """Reserve the public template name for examples, even when its mode is 600."""
    template = "provider.example.json"
    if family is None:
        return sorted(path for path in directory.glob("*.json") if path.name != template)
    if not family or "/" in family:
        raise ValueError(f"provider must be a file stem under {directory}")
    path = directory / f"{family}.json"
    if path.name == template:
        raise ValueError(f"Copy {template} to a private provider file before use")
    return [path]


def private_json(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd) as stream:
        mode = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(mode.st_mode)
            or mode.st_uid != os.getuid()
            or stat.S_IMODE(mode.st_mode) != 0o600
        ):
            raise ValueError(f"{path.name} must be an owner-owned regular file with mode 600")
        return json.load(stream)


@dataclass(frozen=True)
class RunMetadata:
    harness_version: str
    harness_commit: str
    harness_dirty: bool
    harness: str
    cli_name: str
    cli_version: str
    sdk_name: str
    sdk_version: str
    provider: str
    model: str
    effort: str | None
    settings: dict

    @classmethod
    def capture(cls, runtime, provider, settings):
        git = ["git", "--no-optional-locks", "-C", str(ROOT)]
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output([*git, "status", "--porcelain"]))
        version = f"{HARNESS_VERSION}+{commit[:12]}" + (".dirty" if dirty else "")
        return cls(
            version,
            commit,
            dirty,
            runtime.harness,
            runtime.name,
            runtime.version,
            runtime.sdk,
            metadata.version(runtime.sdk) if runtime.sdk else "",
            provider.family,
            provider.name,
            provider.effort,
            settings,
        )

    def log_line(self):
        return f"[agent] {json.dumps(asdict(self), ensure_ascii=False)}\n"


@dataclass(frozen=True)
class Provider:
    name: str
    family: str
    protocol: str
    endpoint: str
    auth: str
    key: str = field(repr=False)
    prices: dict = field(default_factory=dict)
    uid: str = field(default="", repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    effort: str | None = None
    proxy: str | None = None
    defaults: dict = field(default_factory=dict)
    upstream_model: str | None = None
    overrides: dict = field(default_factory=dict)
    strip_billing_header: bool = False
    bridge: str | None = None
    omit_context_management: bool = False
    model_version_contains: str | None = None

    @classmethod
    def load(cls, family, harness, model):
        """Find the model in its family file (api/<family>.json) and take the route for the harness."""
        paths = provider_files(API, family)
        found = [(path, data) for path in paths if model in (data := private_json(path))["models"]]
        if len(found) != 1:
            raise ValueError(f"model {model} must be listed in exactly one file under {API}")
        path, data = found[0]
        entry = data["models"][model]
        protocol = "chat" if harness == "review" else Runtime.load(harness).protocol
        if harness == "antigravity" and "gemini" in entry:
            protocol = "gemini"
        if protocol not in entry:
            raise ValueError(f"{path.name} has no {harness} route for {model}")
        # File-level fields are defaults; the model entry and then its protocol route override them.
        settings = cls.model_settings(data, entry, protocol)
        url = urlsplit(settings["endpoint"])
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise ValueError("invalid provider endpoint")
        auth, uid, key = settings["auth"], settings.get("uid", ""), settings.get("key", "")
        if not key or auth not in {"bearer", "bearer_uid", "x-api-key", "raw"}:
            raise ValueError(f"{path.name} is missing usable authentication for {model}")
        if auth == "bearer_uid" and not uid:
            raise ValueError(f"{path.name} is missing the UID for {model}")
        bridge = settings.get("bridge")
        if bridge is not None and (bridge != "gemini_to_openai" or protocol != "gemini"):
            raise ValueError(f"{path.name} has unsupported bridge {bridge!r} for {model}")
        version = settings.get("model_version_contains")
        if version is not None and (protocol != "gemini" or not isinstance(version, str) or not version):
            raise ValueError(f"{path.name} has invalid model_version_contains for {model}")
        return cls(
            model,
            path.stem,
            protocol,
            settings["endpoint"],
            auth,
            key,
            settings.get("prices", {}),
            uid,
            settings.get("headers", {}),
            settings.get("effort"),
            settings.get("proxy"),
            settings.get("defaults") or {},
            settings.get("upstream_model") or settings.get("model"),
            settings.get("overrides") or {},
            bool(settings.get("strip_billing_header", False)),
            bridge,
            protocol == "anthropic" and settings.get("omit_context_management") is True,
            version,
        )

    @staticmethod
    def model_settings(data, entry, protocol):
        return (
            {key: value for key, value in data.items() if key != "models"}
            | {key: value for key, value in entry.items() if key not in ROUTES}
            | entry.get(protocol, {})
        )

    def prices_for(self, model):
        found = [data for path in provider_files(API) if model in (data := private_json(path))["models"]]
        if len(found) != 1:
            return {}
        data = found[0]
        return self.model_settings(data, data["models"][model], self.protocol).get("prices", {})

    def redact(self, text):
        for secret in sorted(
            {self.key, self.uid, LOCAL_TOKEN, *self.headers.values()} - {""}, key=len, reverse=True
        ):
            text = text.replace(secret, "[REDACTED]")
        return text

    def upstream_headers(self, request):
        # Only the host proxy holds provider credentials. Discard local authentication headers.
        connection = {part.strip().lower() for part in request.headers.get("connection", "").split(",")}
        excluded = connection | {
            "host",
            "content-length",
            "content-encoding",
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
            "authorization",
            "x-api-key",
            "x-goog-api-key",
            "api-key",
            "cookie",
            "accept-encoding",
        }
        result = {key.lower(): value for key, value in request.headers.items() if key.lower() not in excluded}
        result.update({key.lower(): value for key, value in self.headers.items()})
        result["content-type"] = "application/json"
        if self.auth == "x-api-key":
            result["x-api-key"] = self.key
        elif self.auth == "raw":
            result["authorization"] = self.key
        elif self.auth == "bearer_uid":
            result["authorization"] = f"Bearer {self.key}_{self.uid}"
        else:
            result["authorization"] = f"Bearer {self.key}"
        if self.uid and self.auth != "bearer_uid":
            result["uid"] = self.uid
        if self.protocol == "anthropic":
            result.setdefault("anthropic-version", "2023-06-01")
        return result


TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


def model_usage(protocol, response):
    if protocol == "gemini":
        usage = response.get("usageMetadata") or {}
        counts = {}
        if "promptTokenCount" in usage:
            counts["input_tokens"] = usage["promptTokenCount"]
        if "candidatesTokenCount" in usage or "thoughtsTokenCount" in usage:
            counts["output_tokens"] = usage.get("candidatesTokenCount", 0) + usage.get(
                "thoughtsTokenCount", 0
            )
        if "cachedContentTokenCount" in usage:
            counts["cache_read_tokens"] = usage["cachedContentTokenCount"]
            if "promptTokenCount" in usage:
                counts["input_tokens"] -= usage["cachedContentTokenCount"]
        return counts
    usage = response.get("usage") or {}
    if protocol == "anthropic":
        return {
            target: usage[source]
            for target, source in zip(
                TOKEN_FIELDS,
                ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"),
                strict=True,
            )
            if source in usage
        }
    if protocol == "responses":
        input_key, output_key, details_key = "input_tokens", "output_tokens", "input_tokens_details"
    else:
        input_key, output_key, details_key = "prompt_tokens", "completion_tokens", "prompt_tokens_details"
    counts = {}
    if input_key in usage:
        counts["input_tokens"] = usage[input_key]
    if output_key in usage:
        counts["output_tokens"] = usage[output_key]
    details = usage.get(details_key) or {}
    for source, target in (
        ("cached_tokens", "cache_read_tokens"),
        ("cache_write_tokens", "cache_write_tokens"),
    ):
        if source in details:
            counts[target] = details[source]
            if input_key in usage:
                counts["input_tokens"] -= details[source]
    return counts


def cost(prices, tokens):
    if not prices or any(tokens.get(key, 0) and key not in prices for key in TOKEN_FIELDS):
        return None
    return sum(tokens.get(key, 0) * prices.get(key, 0) for key in TOKEN_FIELDS) / 1_000_000


@dataclass
class ModelRequestUsage:
    model: str
    started: float = field(default_factory=time.monotonic)
    status: int | None = None
    wall_s: float | None = None
    response_model: str | None = None
    response_id: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    complete: bool = False
    cost: float | None = None

    def capture(self, protocol, event):
        if protocol == "anthropic" and event.get("type") == "message_start":
            response = event["message"]
        elif protocol == "responses":
            response = event.get("response") or event
        else:
            response = event
        self.response_model = response.get("model") or response.get("modelVersion") or self.response_model
        self.response_id = response.get("id") or response.get("responseId") or self.response_id
        if counts := model_usage(protocol, response):
            if protocol == "anthropic":
                # message_start and message_delta carry different fields. Each value is cumulative.
                self.usage.update(counts)
            else:
                self.usage = counts

    def finish(self, prices, complete):
        self.complete = complete and "input_tokens" in self.usage and "output_tokens" in self.usage
        self.wall_s = round(time.monotonic() - self.started, 6)
        self.cost = cost(prices, self.usage) if self.usage else None


def billing_totals(requests):
    costs = [row.cost for row in requests if row.cost is not None]
    return {
        "requests": len(requests),
        "tokens": {
            key: sum(row.usage.get(key, 0) for row in requests)
            for key in TOKEN_FIELDS
            if any(key in row.usage for row in requests)
        },
        "cost": sum(costs) if costs else None,
        "incomplete_usage_requests": sum(
            not row.complete and (row.status is None or 200 <= row.status < 300 or bool(row.usage))
            for row in requests
        ),
        "unpriced_requests": sum(bool(row.usage) and row.cost is None for row in requests),
    }


class ModelProxy:
    def __init__(
        self,
        provider,
        model,
        journal,
        episode,
        limit,
        *,
        stream_idle_s=MODEL_STREAM_IDLE_S,
        sse_keepalive=False,
    ):
        self.provider, self.model, self.journal, self.episode = provider, model, journal, episode
        self.limit = limit
        self.stream_idle_s = stream_idle_s
        self.sse_keepalive = sse_keepalive
        self.exhausted = asyncio.Event()
        self.failure = asyncio.get_running_loop().create_future()
        self.accepted = False
        self.requests = []
        self.prices = {provider.name: provider.prices}
        self.pending = set()
        self.draining = False
        self.sdk_usage = []
        self.sdk_cost_usd = None
        self.tool_call_fields = {}
        self.inspect_request = None
        self.compacted_requests = 0
        self.omitted_images = 0

    def summary(self):
        by_model = {}
        for row in self.requests:
            by_model.setdefault(row.model, []).append(row)
        totals = billing_totals(self.requests)
        if not self.requests:
            totals["cost"] = cost(self.provider.prices, {})
        return {
            "provider": self.provider.family,
            "model": self.model,
            **totals,
            "usage_by_model": {
                name: {"auxiliary": name != self.model, **billing_totals(rows)}
                for name, rows in by_model.items()
            },
            "sdk_usage": self.sdk_usage,
            "sdk_estimated_cost_usd": self.sdk_cost_usd,
            "request_wall_s": [
                row.wall_s if row.wall_s is not None else round(time.monotonic() - row.started, 6)
                for row in self.requests
            ],
            "image_context": {
                "compacted_requests": self.compacted_requests,
                "omitted_image_occurrences": self.omitted_images,
            },
            "http_429_responses": sum(row.status == 429 for row in self.requests),
            "episode_cost_limit": self.limit,
            "cost_exhausted": self.exhausted.is_set(),
        }

    async def drain(self):
        self.draining = True
        if self.pending:
            await asyncio.wait(tuple(self.pending))

    @property
    def admission_closed(self):
        return self.draining or self.exhausted.is_set()

    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        route = ROUTES[self.provider.protocol]
        matched = (
            request.url.path.startswith(route)
            if self.provider.protocol == "gemini"
            else request.url.path == route
        )
        if not matched:
            await PlainTextResponse("Unknown model endpoint", status_code=404)(scope, receive, send)
            return
        auth = request.headers
        if self.provider.protocol != "chat" and (
            auth.get("authorization") != f"Bearer {LOCAL_TOKEN}"
            and auth.get("x-api-key") != LOCAL_TOKEN
            and auth.get("x-goog-api-key") != LOCAL_TOKEN
        ):
            await PlainTextResponse("Unauthorized", status_code=401)(scope, receive, send)
            return
        try:
            body = await request.body()
            payload = json.loads(body)
        except ClientDisconnect:
            # No request reached the provider. The local client can retry independently.
            return
        except Exception as caught:
            error = sdk_exception(caught)
            self.fail(error)
            response = PlainTextResponse(
                error.error_type, status_code=502, headers={"x-should-retry": "false"}
            )
            await response(scope, receive, send)
            return
        if self.sse_keepalive and isinstance(payload, dict) and payload.get("stream"):
            response = StreamingResponse(
                self._stream_with_keepalive(request, body, payload),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache"},
            )
            await response(scope, receive, send)
            return
        try:
            response = await self.forward(request, body, payload)
        except Exception as caught:
            error = sdk_exception(caught)
            self.fail(error)
            response = PlainTextResponse(
                error.error_type, status_code=502, headers={"x-should-retry": "false"}
            )
        await response(scope, receive, send)

    async def _stream_with_keepalive(self, request, body, payload):
        task = asyncio.create_task(self.forward(request, body, payload))
        try:
            while not task.done():
                yield b": keepalive\n\n"
                done, _ = await asyncio.wait((task,), timeout=15.0)
                if done:
                    break
            response = task.result()
            if response.status_code < 300:
                yield response.body
            else:
                detail = (
                    response.body.decode(errors="replace")
                    if isinstance(response.body, (bytes, bytearray))
                    else str(response.body)
                )
                event = {"type": "error", "error": {"type": "api_error", "message": detail}}
                yield f"event: error\ndata: {json.dumps(event)}\n\n".encode()
        except Exception as caught:
            error = sdk_exception(caught)
            self.fail(error)
            event = {"type": "error", "error": {"type": error.error_type, "message": str(error)}}
            yield f"event: error\ndata: {json.dumps(event)}\n\n".encode()
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    async def forward(self, request, body=None, payload=None):
        if body is None:
            body = await request.body()
        if payload is None:
            payload = json.loads(body)
        updated = payload
        if self.provider.defaults and not self.provider.bridge and isinstance(updated, dict):
            missing = {
                key: value for key, value in self.provider.defaults.items() if updated.get(key) is None
            }
            if missing:
                updated = {**updated, **missing}
        if self.provider.protocol == "chat" and self.tool_call_fields and isinstance(updated, dict):
            updated = _restore_tool_call_fields(updated, self.tool_call_fields)
        image_context = None
        if self.episode is not None or self.provider.protocol == "responses":
            updated, image_context = _compact_tool_images(self.provider.protocol, updated)
        if updated is not payload:
            payload = updated
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        provider_retries = 0
        mismatch_retries = 0
        empty_refusal_retries = 0
        while True:
            if self.failure.done():
                raise self.failure.result()
            if not self.admission_closed:
                await self.activity()
            # Another reply can spend the remaining budget while activity is in flight.
            if self.admission_closed:
                return PlainTextResponse("Episode finished", status_code=503)
            response, error = await self.request(
                request, body, payload, mismatch_retry=mismatch_retries, image_context=image_context
            )
            if error is None:
                self.accepted = True
                return response
            if error.retryable_empty_refusal:
                if empty_refusal_retries >= EMPTY_REFUSAL_MAX_RETRIES:
                    raise TrialError(
                        error.error_type,
                        f"{error} (exceeded max empty refusal retries {EMPTY_REFUSAL_MAX_RETRIES})",
                    )
                empty_refusal_retries += 1
                print(
                    f"[model_proxy] empty refusal retry {empty_refusal_retries}/{EMPTY_REFUSAL_MAX_RETRIES}",
                    flush=True,
                )
                await asyncio.sleep(EMPTY_REFUSAL_RETRY_DELAY_S)
                continue
            if error.error_type == MODEL_VERSION_MISMATCH:
                if mismatch_retries >= MODEL_VERSION_MISMATCH_MAX_RETRIES:
                    raise TrialError(
                        MODEL_VERSION_MISMATCH,
                        f"{error} (exceeded max retries {MODEL_VERSION_MISMATCH_MAX_RETRIES})",
                    )
                mismatch_retries += 1
                await asyncio.sleep(MODEL_VERSION_MISMATCH_RETRY_DELAY_S)
                continue
            if error.error_type not in RETRYABLE_PROVIDER_ERRORS or provider_retries >= MODEL_REQUEST_RETRIES:
                raise error
            if error.error_type == "api_rate_limit":
                retry_after = error.retry_after_s or 0.0
                if retry_after > MODEL_RATE_LIMIT_MAX_DELAY_S:
                    raise error
                window = min(MODEL_RATE_LIMIT_MAX_DELAY_S, 2 ** (provider_retries + 1))
                floor = max(retry_after, window / 2)
                ceiling = min(MODEL_RATE_LIMIT_MAX_DELAY_S, max(window, retry_after + 1))
                delay = uniform(floor, ceiling)
            else:
                window = min(
                    MODEL_TRANSIENT_ERROR_MAX_DELAY_S,
                    MODEL_RETRY_DELAY_S * (2 ** min(provider_retries, 4)),
                )
                delay = (
                    uniform(window / 2, window)
                    if window > MODEL_RETRY_DELAY_S
                    else float(MODEL_RETRY_DELAY_S)
                )
            provider_retries += 1
            await asyncio.sleep(delay)

    def fail(self, error):
        if not self.failure.done():
            self.failure.set_result(error)

    async def activity(self):
        import aiohttp  # noqa: PLC0415 (b) Only agent HTTP needs the optional aiohttp extra.

        if self.episode is not None:
            with error_boundary("mcp_error"):
                async with aiohttp.request(
                    "POST", self.episode["mcp_url"].removesuffix("/mcp") + "/activity"
                ) as response:
                    response.raise_for_status()

    async def request(self, request, body, payload, *, mismatch_retry=0, image_context=None):
        import aiohttp  # noqa: PLC0415 (b) Only agent HTTP needs the optional aiohttp extra.

        request_id = len(self.requests) + 1
        record = ModelRequestUsage(_request_model(self.provider.protocol, request, payload, self.model))
        expected_version = self.provider.model_version_contains
        events = []
        streamed = False
        error = None
        policy_stop = None
        response = None
        complete = False

        call_ids_by_index = {}

        def log_response(data):
            nonlocal policy_stop
            try:
                event = json.loads(data)
            except (ValueError, UnicodeDecodeError):
                return
            if isinstance(event, dict):
                record.capture(self.provider.protocol, event)
                if self.provider.protocol == "chat":
                    _capture_tool_call_fields(event, self.tool_call_fields, call_ids_by_index)
                events.append(event)
                if error_type := response_stop_error_type(event):
                    policy_stop = TrialError(error_type, f"Provider response stopped with {error_type}")
                return event

        bridged = self.provider.bridge == "gemini_to_openai" and self.provider.protocol == "gemini"
        upstream_url = self.provider.endpoint
        if self.provider.protocol == "gemini" and not bridged:
            query = f"?{request.url.query}" if request.url.query else ""
            upstream_url = f"{self.provider.endpoint.rstrip('/')}{request.url.path}{query}"
        upstream_payload = payload
        if bridged and isinstance(payload, dict):
            upstream_model = self.provider.upstream_model or record.model
            upstream_payload = gemini_to_openai_request(
                payload,
                upstream_model,
                defaults=self.provider.defaults,
                overrides=self.provider.overrides,
            )
        elif isinstance(payload, dict):
            upstream_payload = _prepare_upstream_payload(payload, self.provider)
        upstream_body = body
        if upstream_payload is not payload:
            upstream_body = json.dumps(upstream_payload, ensure_ascii=False, separators=(",", ":")).encode()
        if self.inspect_request is not None:
            self.inspect_request(upstream_payload)
        with error_boundary("recording_error"):
            row = dict(event="model_request", id=request_id, request=payload if bridged else upstream_payload)
            if image_context is not None:
                row["image_context"] = image_context
                self.compacted_requests += int(image_context["omitted_count"] > 0)
                self.omitted_images += image_context["omitted_count"]
            if bridged:
                # The trajectory uses native Gemini history, while the provider receives Chat.
                self.journal(
                    dict(event="upstream_request", id=request_id, protocol="chat", request=upstream_payload)
                )
            self.journal(row)
        self.requests.append(record)
        task = asyncio.current_task()
        self.pending.add(task)
        try:
            async with aiohttp.request(
                "POST",
                upstream_url,
                data=upstream_body,
                headers=self.provider.upstream_headers(request),
                allow_redirects=False,
                proxy=self.provider.proxy,
                timeout=aiohttp.ClientTimeout(total=MODEL_REQUEST_TIMEOUT_S, sock_read=self.stream_idle_s),
                skip_auto_headers={"Accept-Encoding"},
            ) as upstream:
                record.status = status = upstream.status
                headers = {"content-type": upstream.headers.get("Content-Type", "application/json")}
                if bridged:
                    raw_data = await upstream.read()
                    try:
                        raw_event = json.loads(raw_data)
                    except (ValueError, UnicodeDecodeError):
                        raw_event = None
                    complete = True
                    data = raw_data
                    if status >= 300 or not isinstance(raw_event, dict) or raw_event.get("error"):
                        error = upstream_error(
                            status,
                            raw_event if isinstance(raw_event, dict) else None,
                            self.provider.redact(raw_data.decode(errors="replace")),
                        )
                        if status == 429 and error.error_type == "api_rate_limit":
                            error.retry_after_s = _retry_after_seconds(upstream.headers.get("Retry-After"))
                    else:
                        try:
                            gemini_event = openai_to_gemini_response(raw_event)
                        except (ValueError, json.JSONDecodeError) as caught:
                            error = TrialError(
                                "api_server_error",
                                f"Upstream sent malformed tool input JSON: {caught}",
                            )
                        else:
                            gemini_bytes = json.dumps(
                                gemini_event,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ).encode()
                            log_response(gemini_bytes)
                            wants_sse = (
                                request.url.path.endswith(":streamGenerateContent")
                                or "sse" in (request.url.query or "").lower()
                            )
                            if wants_sse:
                                data = format_gemini_sse(gemini_event)
                                headers = {"content-type": "text/event-stream"}
                            else:
                                data = gemini_bytes
                                headers = {"content-type": "application/json"}
                else:
                    streamed = status < 300 and upstream.content_type == "text/event-stream"
                    if streamed:
                        data, error = await self.read_stream(
                            upstream,
                            log_response,
                            expected_version=expected_version,
                            requested_model=record.model,
                            mismatch_retry=mismatch_retry,
                        )
                        complete = data is not None
                    else:
                        data = await upstream.read()
                        event = log_response(data)
                        complete = True
                        if status >= 300 or (event and event.get("error")):
                            error = upstream_error(
                                status, event, self.provider.redact(data.decode(errors="replace"))
                            )
                            if status == 429 and error.error_type == "api_rate_limit":
                                error.retry_after_s = _retry_after_seconds(
                                    upstream.headers.get("Retry-After")
                                )
                if (
                    error is None
                    and policy_stop is None
                    and expected_version
                    and expected_version.lower() not in (record.response_model or "").lower()
                ):
                    error = _model_mismatch_error(record.model, record.response_model, mismatch_retry)
                if error is None and policy_stop is None:
                    response = Response(data, status_code=status, headers=headers)
        except TimeoutError as caught:
            error = TrialError("api_stalled", f"{type(caught).__name__}: {caught}")
        except aiohttp.InvalidURL as caught:
            error = TrialError("configuration", f"{type(caught).__name__}: {caught}")
        except aiohttp.ClientError as caught:
            error = TrialError("api_connection", f"{type(caught).__name__}: {caught}")
        finally:
            self.pending.remove(task)
            # An explicit policy stop remains terminal if the connection fails before final usage.
            error = policy_stop or error
            if (
                error is not None
                and error.error_type == "refusal"
                and self.provider.protocol == "anthropic"
                and _is_empty_anthropic_refusal(events)
            ):
                error.retryable_empty_refusal = True
            with error_boundary("recording_error"):
                self.record_usage(request_id, record, complete)
                assembled = self.journal.response(request_id, events, streamed, complete=complete)
                if (
                    error is None
                    and self.provider.protocol == "anthropic"
                    and isinstance(assembled, dict)
                    and any(
                        block.get("type") == "tool_use" and "partial_json" in block
                        for block in assembled.get("content", ())
                    )
                ):
                    error = TrialError("api_server_error", "Upstream sent malformed tool input JSON.")
                if error is not None:
                    if error.error_type == MODEL_VERSION_MISMATCH:
                        print(f"[model_proxy] {error}", flush=True)
                    self.journal(
                        {
                            "event": "upstream_error",
                            "id": request_id,
                            "status": record.status,
                            "error_type": error.error_type,
                            "error": str(error),
                        }
                    )
            if self.limit is not None and sum(row.cost or 0 for row in self.requests) >= self.limit:
                self.exhausted.set()
        return response, error

    async def read_stream(
        self, upstream, log_response, *, expected_version=None, requested_model=None, mismatch_retry=0
    ):
        # Commit one complete reply to the SDK so retries cannot repeat already-delivered deltas.
        data = bytearray()
        pending = bytearray()
        event_data = []
        terminal = False
        gemini_finished = False
        terminal_events = {"message_stop", "response.completed", "response.incomplete"}
        async for chunk in upstream.content.iter_any():
            data.extend(chunk)
            lines = chunk.split(b"\n")
            for fragment in lines[:-1]:
                pending.extend(fragment)
                line = pending.rstrip(b"\r")
                pending.clear()
                if line.startswith(b"data:"):
                    event_data.append(line[5:].removeprefix(b" "))
                elif not line and event_data:
                    raw = b"\n".join(event_data)
                    event_data.clear()
                    if raw == b"[DONE]":
                        terminal = True
                    elif event := log_response(raw):
                        kind = event.get("type")
                        terminal |= kind in terminal_events
                        if self.provider.protocol == "gemini":
                            gemini_finished |= any(
                                c.get("finishReason") for c in event.get("candidates") or ()
                            ) or bool((event.get("promptFeedback") or {}).get("blockReason"))
                        if kind in {"error", "response.failed"} or event.get("error"):
                            detail = event["response"].get("error") if kind == "response.failed" else event
                            failure = upstream_error(
                                upstream.status, detail, self.provider.redact(raw.decode(errors="replace"))
                            )
                            return (bytes(data) if kind == "response.failed" else None), failure
                        if expected_version:
                            model_version = event.get("modelVersion") or event.get("model")
                            if (
                                model_version is not None
                                and expected_version.lower() not in model_version.lower()
                            ):
                                return None, _model_mismatch_error(
                                    requested_model, model_version, mismatch_retry
                                )
            pending.extend(lines[-1])
            if terminal:
                return bytes(data), None
        if self.provider.protocol == "gemini":
            line = pending.rstrip(b"\r")
            if line.startswith(b"data:"):
                event_data.append(line[5:].removeprefix(b" "))
            if event_data:
                raw = b"\n".join(event_data)
                if event := log_response(raw):
                    gemini_finished |= any(
                        c.get("finishReason") for c in event.get("candidates") or ()
                    ) or bool((event.get("promptFeedback") or {}).get("blockReason"))
                    if event.get("error"):
                        failure = upstream_error(
                            upstream.status, event, self.provider.redact(raw.decode(errors="replace"))
                        )
                        return None, failure
                    if expected_version:
                        model_version = event.get("modelVersion") or event.get("model")
                        if (
                            model_version is not None
                            and expected_version.lower() not in model_version.lower()
                        ):
                            return None, _model_mismatch_error(requested_model, model_version, mismatch_retry)
            if gemini_finished:
                return bytes(data), None
        return None, TrialError("api_connection", "upstream stream closed before its terminal event")

    def record_usage(self, request_id, record, complete):
        if record.usage and record.model not in self.prices:
            self.prices[record.model] = self.provider.prices_for(record.model)
        record.finish(self.prices.get(record.model, {}), complete)
        self.journal(
            {
                "event": "model_usage",
                "id": request_id,
                "model": record.model,
                "auxiliary": record.model != self.model,
                "response_model": record.response_model,
                "response_id": record.response_id,
                "status": record.status,
                "usage": record.usage,
                "usage_complete": record.complete,
                "cost": record.cost,
                "wall_s": record.wall_s,
            }
        )


class McpEventStream(StreamingResponse):
    """Keep the simulator response open for the lifetime of the relayed stream."""

    def __init__(self, upstream, headers, resources):
        super().__init__(upstream.content.iter_any(), status_code=upstream.status, headers=headers)
        self.resources = resources

    async def __call__(self, scope, receive, send):
        async with self.resources:
            await super().__call__(scope, receive, send)


def mcp_route(proxy, journal, *, project_result=None, stream_tool_results=False):
    """Mount the worker's MCP endpoint on the Agent's loopback server."""

    async def relay(request):
        try:
            with error_boundary("mcp_error"):
                return await proxy_mcp(request, proxy, journal, project_result=project_result)
        except TrialError as error:
            proxy.fail(error)
            return PlainTextResponse(error.error_type, status_code=502)

    async def tool_events(request, message):
        # Send headers promptly to clients with a short HTTP response-header deadline.
        yield b": tool call received\n\n"
        reply = await relay(request)
        if reply.status_code >= 400:
            body = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {"code": -32000, "message": f"MCP upstream HTTP {reply.status_code}"},
                }
            ).encode()
        else:
            body = reply.body
        yield b"event: message\n" + b"".join(b"data: " + line + b"\n" for line in body.splitlines()) + b"\n"

    async def forward(request):
        if (
            stream_tool_results
            and request.method == "POST"
            and "text/event-stream" in request.headers.get("accept", "")
        ):
            with suppress(ValueError):
                message = await request.json()
                if isinstance(message, dict) and message.get("method") == "tools/call" and "id" in message:
                    return StreamingResponse(tool_events(request, message), media_type="text/event-stream")
        return await relay(request)

    return Route("/mcp", forward, methods=["GET", "POST", "DELETE"])


async def proxy_mcp(request, proxy, journal, *, project_result=None):
    """Forward the CLI's MCP HTTP exchange and journal tool calls and replies."""
    import aiohttp  # noqa: PLC0415 (b) Only agent HTTP needs the optional aiohttp extra.

    body = await request.body()
    message = json.loads(body) if body else {}
    call = message.get("params") if message.get("method") == "tools/call" else None
    if call is not None:
        if proxy.admission_closed:
            return PlainTextResponse("Episode finished", status_code=503)
        journal(
            {
                "event": "tool_call",
                "name": call["name"],
                "arguments": call.get("arguments", {}),
                "mcp_id": message["id"],
            }
        )
    headers = {
        name: request.headers[name]
        for name in ("accept", "content-type", "mcp-protocol-version", "mcp-session-id", "last-event-id")
        if name in request.headers
    }
    async with AsyncExitStack() as resources:
        upstream = await resources.enter_async_context(
            aiohttp.request(
                request.method,
                proxy.episode["mcp_url"],
                data=body,
                headers=headers,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=None),
            )
        )
        session_expired = upstream.status == 404 and "mcp-session-id" in headers
        if upstream.status >= 500 or (
            request.method == "POST" and upstream.status in (401, 403, 404) and not session_expired
        ):
            raise TrialError("mcp_error", f"MCP upstream HTTP {upstream.status}")
        response_headers = {
            key: upstream.headers[key]
            for key in ("content-type", "mcp-session-id", "allow")
            if key in upstream.headers
        }
        if request.method == "GET" and upstream.content_type == "text/event-stream":
            return McpEventStream(upstream, response_headers, resources.pop_all())
        content = await upstream.read()
        if call is not None and upstream.status < 400:
            reply = json.loads(content)
            if (rpc_error := reply.get("error")) and rpc_error.get("code") == -32603:
                raise TrialError("mcp_error", json.dumps(rpc_error, ensure_ascii=False))
            result = reply.get("result", {}).get("content", [])
            if result:
                payload = (
                    json.loads(result[0]["text"]) if not reply["result"].get("isError") else result[0]["text"]
                )
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except ValueError:
                        payload = {"ok": False, "error": payload}
            else:
                payload = reply
            journal(
                {"event": "tool_result", "name": call["name"], "result": payload, "mcp_id": message["id"]}
            )
            if project_result is not None and result and not reply["result"].get("isError"):
                projected = project_result(call["name"], payload)
                if projected is not payload:
                    result[0]["text"] = json.dumps(projected, ensure_ascii=False, separators=(",", ":"))
                    content = json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode()
        return Response(content, status_code=upstream.status, headers=response_headers)


@asynccontextmanager
async def mcp_client(url, *, timeout=5.0, headers=None):
    async with (
        httpx.AsyncClient(trust_env=False, timeout=timeout, headers=headers) as transport,
        streamable_http_client(url, http_client=transport) as (read, write, _),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        yield client


def json_binary(value):
    if isinstance(value, bytes):
        return {"encoding": "base64", "data": base64.b64encode(value).decode("ascii")}
    raise TypeError(type(value).__name__)


def start_transcript(folder, provider, run):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder.chmod(0o700)
    return Transcript(
        folder / FILENAME,
        {"protocol": provider.protocol, **asdict(run)},
        uuid4().hex,
        provider.redact,
        json_binary,
    )


@dataclass(frozen=True)
class Turn:
    mode: str
    model: str
    effort: str | None
    protocol: str = "chat"
    is_done: Callable[[], bool] | None = None


def _request_model(protocol, request, payload, fallback):
    if isinstance(payload, dict) and (model := payload.get("model")):
        return model
    if protocol == "gemini":
        tail = request.url.path.removeprefix(ROUTES["gemini"])
        if tail:
            return tail.split(":", 1)[0]
    return fallback


def _model_mismatch_error(requested_model, actual_model, retry):
    return TrialError(
        MODEL_VERSION_MISMATCH,
        f"modelVersion mismatch (retry {retry}/{MODEL_VERSION_MISMATCH_MAX_RETRIES}): "
        f"requested {requested_model}, got {actual_model!r}",
    )


def _is_empty_anthropic_refusal(events):
    """Return True only for Bedrock-style empty refusal turns with zero output tokens."""
    if not events:
        return False
    first = events[0]
    message = anthropic_response(events) if first.get("type") == "message_start" else first
    if not isinstance(message, dict) or message.get("stop_reason") != "refusal":
        return False
    content = message.get("content") or ()
    has_output = any(
        isinstance(block, dict)
        and ((block.get("type") == "text" and bool(block.get("text"))) or block.get("type") == "tool_use")
        for block in content
    )
    output_tokens = (message.get("usage") or {}).get("output_tokens") or 0
    return not has_output and output_tokens == 0


def _compact_tool_images(protocol, payload):
    """Keep explicit inputs and the newest tool images, preserving native message structure."""
    key = HISTORY[protocol]
    history = payload.get(key)
    if not isinstance(history, list):
        return payload, None
    paths = []
    count = 0

    def scan(parts, prefix, tool):
        nonlocal count
        if not isinstance(parts, list):
            return
        for index, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            path = (*prefix, index)
            kind = part.get("type")
            if kind == "tool_result":
                scan(part.get("content"), (*path, "content"), True)
            elif reply := part.get("functionResponse"):
                scan(reply.get("parts"), (*path, "functionResponse", "parts"), True)
            elif kind in ("image", "image_url", "input_image") or str(
                (part.get("inlineData") or {}).get("mimeType", "")
            ).startswith("image/"):
                count += 1
                if tool:
                    paths.append(path)

    for index, item in enumerate(history):
        if not isinstance(item, dict):
            continue
        output = item.get("type") in ("function_call_output", "custom_tool_call_output")
        field = "parts" if protocol == "gemini" else "output" if output else "content"
        parts = item.get(field)
        tool = output or item.get("role") == "tool"
        # DSH sends tool attachments in a separate user message after the tool replies.
        if protocol == "chat" and item.get("role") == "user" and isinstance(parts, list) and parts:
            tool = (
                index > 0
                and history[index - 1].get("role") == "tool"
                and isinstance(parts[0], dict)
                and parts[0].get("text") == "Attached image(s) from tool result:"
            )
        if protocol == "gemini" and isinstance(parts, list):
            tool = any(isinstance(p, dict) and "functionResponse" in p for p in parts)
        scan(parts, (key, index, field), tool)
    if not count:
        return payload, None
    excess = max(0, count - RESPONSES_IMAGE_LIMIT)
    if excess > len(paths):
        raise TrialError("context_limit", "Reference images alone exceed the visual context limit")
    omitted = paths[:excess]
    context = dict(
        input_images=count, sent_images=count - excess, omitted_count=excess, omitted_paths=omitted
    )
    if not omitted:
        return payload, context
    updated = deepcopy(payload)
    for path in omitted:
        parent = updated
        for part in path[:-1]:
            parent = parent[part]
        image = parent[path[-1]]
        replacement = {"text": "[Earlier tool image omitted from visual context.]"}
        if protocol != "gemini":
            replacement["type"] = "input_text" if protocol == "responses" else "text"
        if "cache_control" in image:
            replacement["cache_control"] = image["cache_control"]
        parent[path[-1]] = replacement
    return updated, context


def _capture_tool_call_fields(event, cached, call_ids_by_index):
    """Remember upstream tool_call metadata such as thought_signature across turns."""
    for choice in event.get("choices") or ():
        if not isinstance(choice, dict):
            continue
        choice_index = choice.get("index", 0)
        container = choice.get("delta") or choice.get("message")
        if not isinstance(container, dict):
            continue
        for call in container.get("tool_calls") or ():
            if not isinstance(call, dict):
                continue
            key = (choice_index, call.get("index", 0))
            call_id = call.get("id") or call_ids_by_index.get(key)
            if not call_id:
                continue
            call_ids_by_index[key] = call_id
            for field_name in TOOL_CALL_EXTRA_FIELDS:
                value = call.get(field_name)
                if isinstance(value, dict) and value:
                    entry = cached.setdefault(call_id, {})
                    entry[field_name] = {**entry.get(field_name, {}), **value}


def _restore_tool_call_fields(payload, cached):
    """Re-attach cached provider_specific_fields/extra_content stripped by an OpenAI SDK."""
    messages = payload.get("messages")
    if not cached or not isinstance(messages, list):
        return payload
    updated_messages = None
    for msg_index, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if not isinstance(calls, list):
            continue
        updated_calls = None
        for call_index, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            extra = cached.get(call.get("id"))
            if not extra:
                continue
            missing = {key: value for key, value in extra.items() if key not in call}
            if not missing:
                continue
            if updated_calls is None:
                updated_calls = list(calls)
            updated_calls[call_index] = {**call, **missing}
        if updated_calls is not None:
            if updated_messages is None:
                updated_messages = list(messages)
            updated_messages[msg_index] = {**msg, "tool_calls": updated_calls}
    if updated_messages is None:
        return payload
    return {**payload, "messages": updated_messages}


def _retry_after_seconds(value):
    """Parse a provider Retry-After delay in seconds or as an HTTP date."""
    if not value:
        return None
    value = value.strip()
    if value.isdecimal():
        return float(value)
    when = parsedate_tz(value)
    return max(0.0, mktime_tz(when) - time.time()) if when is not None else None


def _is_anthropic_compaction_request(payload):
    """Return True when an Anthropic messages payload is a Claude Code auto-compaction request."""
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return False
    content = last.get("content")
    if isinstance(content, str):
        texts = (content,)
    elif isinstance(content, list):
        texts = tuple(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
    else:
        return False
    return any(
        "<analysis>" in text
        and "<summary>" in text
        and "Your task is to create a detailed summary of the conversation so far" in text
        for text in texts
    )


def _prepare_upstream_payload(payload, provider):
    """Apply provider overrides and Anthropic sanitization; return payload unchanged when untouched."""
    is_compaction = provider.protocol == "anthropic" and _is_anthropic_compaction_request(payload)
    if not (
        provider.upstream_model
        or provider.overrides
        or provider.strip_billing_header
        or provider.omit_context_management
        or is_compaction
    ):
        return payload
    incoming_thinking = payload.get("thinking")
    thinking_disabled = isinstance(incoming_thinking, dict) and incoming_thinking.get("type") == "disabled"
    overrides = provider.overrides
    if (is_compaction or thinking_disabled) and "thinking" in overrides:
        overrides = {key: value for key, value in overrides.items() if key != "thinking"}
    upstream_payload = {**payload, **overrides}
    if is_compaction:
        upstream_payload.pop("thinking", None)
        output_config = upstream_payload.get("output_config")
        if isinstance(output_config, dict) and "effort" in output_config:
            output_config = {key: value for key, value in output_config.items() if key != "effort"}
            if output_config:
                upstream_payload["output_config"] = output_config
            else:
                upstream_payload.pop("output_config", None)
    if provider.omit_context_management:
        upstream_payload.pop("context_management", None)
    if provider.upstream_model and upstream_payload.get("model"):
        upstream_payload["model"] = provider.upstream_model
    if provider.strip_billing_header and isinstance(upstream_payload.get("system"), list):
        filtered = [
            block
            for block in upstream_payload["system"]
            if not (
                isinstance(block, dict)
                and isinstance(block.get("text"), str)
                and block["text"].startswith("x-anthropic-billing-header:")
            )
        ]
        if filtered:
            upstream_payload["system"] = filtered
        else:
            upstream_payload.pop("system", None)
    return upstream_payload
