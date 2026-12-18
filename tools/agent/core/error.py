"""Shared episode policy and classifiers for trusted error evidence."""

import json
import re
from contextlib import contextmanager

PROVIDER_CONTENT_FILTER = "provider_content_filter"
MODEL_VERSION_MISMATCH = "model_version_mismatch"
RETRYABLE_PROVIDER_ERRORS = (
    "api_rate_limit",
    "api_server_error",
    "api_overloaded",
    "api_connection",
    "api_stalled",
)


# Apply only to provider error payloads and terminal harness events.
_ERROR_PATTERNS = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        (PROVIDER_CONTENT_FILTER, r"content[_ -]filter|content_policy_violation|violate our content policy"),
        (
            "authentication",
            r"invalid[_ ]api[_ ]key|incorrect API key|authentication_error|not logged in|unauthorized|"
            r"(?:API Error:|unexpected status) 40[13]\b",
        ),
        (
            "model_not_found",
            r"model_not_found|cannot use this model|model .{1,120} (?:not found|does not exist)",
        ),
        (
            "configuration",
            r"unsupported_parameter|invalid reasoning effort|invalid_request_error.*unsupported",
        ),
        (
            "context_limit",
            r"context[_ ](?:length|window)[_ ](?:exceeded|limit)|contextWindowExceeded|"
            r"prompt is too long|input token count exceeds|maximum context length|"
            r"max[_ ]context[_ ](?:length|window)",
        ),
        (
            "max_output_tokens",
            r"exceeded the \d+ output token maximum|claude_code_max_output_tokens",
        ),
        ("refusal", r"model_refusal_no_fallback|safety systems|safeguards|terminal_reason.*refusal"),
        ("max_inference_steps", r"error_max_turns|(?:^|\W)max_turns(?:$|\W)"),
        ("cost_exhausted", r"error_max_budget_usd|cost_exhausted"),
        ("api_rate_limit", r"rate[_ -]?limit|too many requests|(?:API Error:|unexpected status) 429\b"),
        ("api_overloaded", r"overloaded|serverOverloaded|model is at capacity"),
        (
            "api_server_error",
            r'server_error|internal_server_error|"type":\s*"api_error"|'
            r"(?:API Error:|unexpected status) 5\d\d\b|server error mid-response|"
            r"unexpected end of json input|upstream_stream_read_error|"
            r"upstream response stream was interrupted",
        ),
        ("api_stalled", r"stream idle timeout|response stalled|timed out|timeout"),
        (
            "api_connection",
            r"connection (?:closed|lost|reset|refused)|stream (?:closed|disconnected)|"
            r"responseStreamDisconnected|internal network failure",
        ),
    )
)
_SDK_TYPES = {
    "CLINotFoundError": "configuration",
    "CLIConnectionError": "sandbox_build",
    "AntigravityConnectionError": "sandbox_build",
    "AntigravityValidationError": "configuration",
    "InvalidRequestError": "configuration",
    "InvalidParamsError": "configuration",
    "MethodNotFoundError": "configuration",
    "TransportClosedError": "cli_exit",
    "AuthenticationError": "authentication",
    "PermissionDeniedError": "authentication",
    "NotFoundError": "model_not_found",
    "RateLimitError": "api_rate_limit",
    "InternalServerError": "api_server_error",
    "ServerBusyError": "api_overloaded",
    "RetryLimitExceededError": "api_overloaded",
    "APIConnectionError": "api_connection",
    "APITimeoutError": "api_stalled",
}


class TrialError(RuntimeError):
    def __init__(self, error_type, message):
        super().__init__(message)
        self.error_type = error_type
        self.retry_after_s = None
        self.retryable_empty_refusal = False


@contextmanager
def error_boundary(error_type):
    try:
        yield
    except TrialError:
        raise
    except Exception as error:
        raise TrialError(error_type, f"{type(error).__name__}: {error}") from error


def upstream_error(status, event, raw):
    """Classify a trusted HTTP status or an error frame from the model endpoint."""
    detail = _extract_error_detail(event)
    if isinstance(detail, dict):
        detail = {
            key: detail[key]
            for key in ("code", "status", "type", "message", "errors", "result")
            if key in detail
        }
    effective = (
        detail["code"]
        if status < 300 and isinstance(detail, dict) and isinstance(detail.get("code"), int)
        else status
    )
    matched = _match_error(json.dumps(detail, ensure_ascii=False))
    if matched == PROVIDER_CONTENT_FILTER:
        name = matched
    elif _is_transient_upstream_pool_error(effective, detail, event, raw):
        name = "api_server_error"
    elif effective in (401, 403):
        name = "authentication"
    elif effective == 429:
        name = "api_rate_limit"
    elif effective == 529:
        name = "api_overloaded"
    elif 500 <= effective < 600:
        name = "api_server_error"
    else:
        name = matched or {404: "model_not_found", 400: "configuration", 422: "configuration"}.get(
            effective, "unknown"
        )
    return TrialError(name, f"HTTP {status}: {raw}")


def _extract_error_detail(event):
    if not isinstance(event, dict):
        return event
    if event.get("error") is not None:
        return event["error"]
    response = event.get("response")
    if isinstance(response, dict) and response.get("error") is not None:
        return response["error"]
    return event


def _is_transient_upstream_pool_error(effective, detail, event, raw):
    """Treat transient proxy/vendor pool misrouting errors as retryable server errors."""
    payload = event
    if not isinstance(payload, dict) and raw:
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
    err_obj = detail if isinstance(detail, dict) else _extract_error_detail(payload)
    if effective in (200, 400) and isinstance(err_obj, dict):
        message = str(err_obj.get("message") or "").lower()
        if (
            str(err_obj.get("code") or "").lower() == "upstream_stream_read_error"
            or "upstream response stream was interrupted" in message
            or "unexpected end of json input" in message
        ):
            return True
    text = f"{json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else ''}\n{raw}"
    ext_error = (payload.get("ext") or {}).get("error") if isinstance(payload, dict) else None
    if isinstance(ext_error, dict) and ext_error.get("source") == "UPSTREAM_VENDOR":
        upstream_status = ext_error.get("upstreamStatus")
        if effective == 404 and upstream_status in (None, 404):
            return _not_missing_model(text)
        if effective == 403 and upstream_status in (None, 403) and isinstance(err_obj, dict):
            message = str(err_obj.get("message") or "").lower()
            return any(
                marker in message
                for marker in (
                    "verify your account",
                    "disabled in this account",
                    "account has been disabled",
                    "account is disabled",
                )
            )
        if effective == 400 and upstream_status in (None, 400) and isinstance(err_obj, dict):
            return "user location is not supported" in str(err_obj.get("message") or "").lower()
    if isinstance(err_obj, dict) and err_obj.get("type") == "upstream_error":
        if effective == 404:
            return _not_missing_model(text)
        if effective == 401:
            message = str(err_obj.get("message") or "").lower()
            return "wrong api endpoint" in message or "invalid subscription key" in message
        if effective in (200, 403):
            message = str(err_obj.get("message") or "").lower()
            return "upstream access forbidden" in message
    return False


def _not_missing_model(text):
    if _match_error(text) == "model_not_found":
        return False
    return not any(marker in text for marker in ("model_not_found", "不支持的模型类型", "配置不存在"))


def response_stop_error_type(event):
    """Classify policy stops from explicit fields in the provider response."""
    kind = event.get("type")
    response = event["response"] if kind == "response.incomplete" else event
    if (kind == "response.incomplete" or response.get("status") == "incomplete") and (
        response.get("incomplete_details") or {}
    ).get("reason") == "content_filter":
        return PROVIDER_CONTENT_FILTER
    if any(choice.get("finish_reason") == "content_filter" for choice in event.get("choices") or ()):
        return PROVIDER_CONTENT_FILTER
    if any(
        candidate.get("finishReason") in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
        for candidate in event.get("candidates") or ()
    ) or (event.get("promptFeedback") or {}).get("blockReason"):
        return PROVIDER_CONTENT_FILTER
    if (
        kind == "response.refusal.done"
        or (kind == "message_delta" and (event.get("delta") or {}).get("stop_reason") == "refusal")
        or (kind == "message" and event.get("stop_reason") == "refusal")
    ):
        return "refusal"
    return None


def sdk_error_event(event):
    """Extract terminal error metadata without scanning assistant or tool events."""
    kind = event.get("type")
    data = event.get("data", event)
    if not isinstance(data, dict):
        return None
    if kind in ("result", "ResultMessage"):
        if data.get("terminal_reason") == "rapid_refill_breaker":
            return TrialError(
                "context_limit", data.get("result") or "Claude CLI context refilled after compaction."
            )
        if not (
            data.get("is_error") is True
            or str(data.get("subtype", "")).startswith("error")
            or data.get("terminal_reason") == "api_error"
            or data.get("stop_reason") == "refusal"
        ):
            return None
        data = {
            key: data[key]
            for key in ("subtype", "errors", "terminal_reason", "api_error_status", "stop_reason")
            if key in data
        }
        if data.get("stop_reason") == "refusal":
            return TrialError("refusal", "Claude CLI terminal stop_reason=refusal")
        # An errored result carries the CLI's own message, such as "Request timed out".
        if (
            data.get("api_error_status") is not None
            or data.get("terminal_reason") == "api_error"
            or event.get("data", event).get("is_error") is True
        ):
            data["result"] = event.get("data", event).get("result")
        status = data.get("api_error_status")
        if isinstance(status, int):
            return upstream_error(status, data, json.dumps(data, ensure_ascii=False))
    elif kind == "turn/completed":
        turn = data["turn"]
        if turn["status"] == "completed":
            return None
        data = turn.get("error") or {"status": turn["status"]}
    elif kind in ("turn.failed", "error", "ErrorEvent", "SessionErrorEvent"):
        if data.get("willRetry") is True:
            return None
        data = data.get("error", data)
    else:
        # DSH SDK notification payloads have a separate event discriminator.
        if data.get("method") != "session.event":
            return None
        session = data["payload"]["event"]
        if session["type"] == "turn/end":
            data = session["data"]["reason"]
            if data["kind"] == "completed":
                return None
            if data["kind"] == "max-tokens":
                return TrialError("max_output_tokens", json.dumps(data, ensure_ascii=False))
        elif session["type"] in {"session/error", "assistant/error"}:
            data = session["data"]
        else:
            return None
    raw = json.dumps(data, ensure_ascii=False)
    return TrialError(_match_error(raw) or "unknown", raw)


def sdk_exception(error):
    if isinstance(error, TrialError):
        return error
    kind = type(error).__name__
    if kind == "ResultError":
        return sdk_error_event({"type": "result", "data": error.data}) or TrialError("unknown", str(error))
    if (kind == "ProcessError" and error.exit_code is not None) or kind == "CalledProcessError":
        return TrialError("cli_exit", f"{kind}: {error}")
    return TrialError(_SDK_TYPES.get(kind, "unknown"), f"{kind}: {error}")


def _match_error(text):
    return next((name for name, pattern in _ERROR_PATTERNS if pattern.search(text)), None)
