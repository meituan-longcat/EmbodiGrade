"""Protocol bridge between Gemini Native requests/responses and OpenAI Chat Completions."""

import json
from collections import deque

THINKING_LEVEL_TO_REASONING_EFFORT = {
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "extra_high": "xhigh",
    "max": "xhigh",
}

TOOL_MODE_TO_CHOICE = {
    "AUTO": "auto",
    "ANY": "required",
    "NONE": "none",
}

FINISH_REASON_MAP = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "function_call": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}


def gemini_to_openai_request(payload, model, *, defaults=None, overrides=None):
    """Translate a Gemini Native generateContent payload to an OpenAI Chat Completions payload."""
    messages = []
    if sys_text := _extract_system_text(payload.get("systemInstruction")):
        messages.append({"role": "system", "content": sys_text})

    pending_call_ids: dict[str, deque[str]] = {}
    call_counter = 0

    for content in payload.get("contents") or ():
        if not isinstance(content, dict):
            continue
        role = content.get("role", "user")
        parts = [part for part in (content.get("parts") or ()) if isinstance(part, dict)]
        if not parts:
            continue

        if any("functionResponse" in part for part in parts):
            tool_messages, followup_parts = _convert_function_responses(parts, pending_call_ids)
            messages.extend(tool_messages)
            if followup_parts:
                messages.append({"role": "user", "content": followup_parts})
        elif role == "model":
            assistant_msg, call_counter = _convert_model_parts(parts, pending_call_ids, call_counter)
            if assistant_msg is not None:
                messages.append(assistant_msg)
        else:
            user_content = _convert_user_parts(parts)
            if user_content is not None:
                messages.append({"role": "user", "content": user_content})

    result = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    if tools := _convert_tools(payload.get("tools")):
        result["tools"] = tools

    tool_mode = ((payload.get("toolConfig") or {}).get("functionCallingConfig") or {}).get("mode")
    if isinstance(tool_mode, str) and (choice := TOOL_MODE_TO_CHOICE.get(tool_mode.upper())):
        result["tool_choice"] = choice

    gen_cfg = payload.get("generationConfig") or {}
    if isinstance(gen_cfg, dict):
        if (max_tokens := gen_cfg.get("maxOutputTokens")) is not None:
            result["max_tokens"] = max_tokens
        if (temperature := gen_cfg.get("temperature")) is not None:
            result["temperature"] = temperature
        if (top_p := gen_cfg.get("topP")) is not None:
            result["top_p"] = top_p
        if stop_seqs := gen_cfg.get("stopSequences"):
            result["stop"] = stop_seqs
        thinking_cfg = gen_cfg.get("thinkingConfig") or {}
        if (
            isinstance(thinking_cfg, dict)
            and isinstance(level := thinking_cfg.get("thinkingLevel"), str)
            and (effort := THINKING_LEVEL_TO_REASONING_EFFORT.get(level.lower()))
        ):
            result["reasoning_effort"] = effort

    if defaults:
        for key, value in defaults.items():
            if result.get(key) is None:
                result[key] = value
    if overrides:
        result.update(overrides)
    return result


def openai_to_gemini_response(response):
    """Translate an OpenAI Chat Completions JSON response into a Gemini Native response dict."""
    candidates = []
    for choice in response.get("choices") or ():
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        parts = []
        if reasoning := message.get("reasoning_content"):
            parts.append({"text": reasoning, "thought": True})
        if content := message.get("content"):
            parts.append({"text": content})
        for call in message.get("tool_calls") or ():
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("Tool call arguments must decode to a JSON object.")
            else:
                args = {}
            func_call = {"name": fn.get("name", ""), "args": args}
            if call_id := call.get("id"):
                func_call["id"] = call_id
            part = {"functionCall": func_call}
            sig = (call.get("provider_specific_fields") or {}).get("thought_signature")
            if not sig:
                sig = ((call.get("extra_content") or {}).get("google") or {}).get("thought_signature")
            if sig:
                part["thoughtSignature"] = sig
            parts.append(part)
        if not parts:
            parts.append({"text": ""})
        finish_reason = FINISH_REASON_MAP.get(choice.get("finish_reason") or "", "STOP")
        candidates.append(
            {
                "index": choice.get("index", 0),
                "content": {"role": "model", "parts": parts},
                "finishReason": finish_reason,
            }
        )

    result = {"candidates": candidates}
    if usage_meta := _convert_usage(response.get("usage")):
        result["usageMetadata"] = usage_meta
    if model_version := response.get("model"):
        result["modelVersion"] = model_version
    if response_id := response.get("id"):
        result["responseId"] = response_id
    return result


def format_gemini_sse(gemini_response):
    """Wrap a single Gemini Native response dict as an SSE data frame."""
    encoded = json.dumps(gemini_response, ensure_ascii=False, separators=(",", ":"))
    return f"data: {encoded}\n\n".encode()


def _extract_system_text(system_instruction):
    if not isinstance(system_instruction, dict):
        return ""
    texts = [
        part["text"]
        for part in (system_instruction.get("parts") or ())
        if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]
    ]
    if not texts and isinstance(system_instruction.get("text"), str):
        texts.append(system_instruction["text"])
    return "\n".join(texts)


def _inline_image_part(inline_data):
    mime = inline_data.get("mimeType") or "image/jpeg"
    data = inline_data.get("data") or ""
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def _convert_user_parts(parts):
    items = []
    has_media = False
    for part in parts:
        if "text" in part and isinstance(part["text"], str) and not part.get("thought"):
            items.append({"type": "text", "text": part["text"]})
        elif isinstance(inline := part.get("inlineData"), dict):
            has_media = True
            items.append(_inline_image_part(inline))
    if not items:
        return None
    if not has_media:
        return "".join(item["text"] for item in items)
    return items


def _convert_model_parts(parts, pending_call_ids, call_counter):
    text_parts = []
    tool_calls = []
    for part in parts:
        if isinstance(fc := part.get("functionCall"), dict):
            name = fc.get("name", "")
            call_id = fc.get("id")
            if not call_id:
                call_counter += 1
                call_id = f"call_{call_counter}"
            pending_call_ids.setdefault(name, deque()).append(call_id)
            args = fc.get("args")
            args_str = json.dumps(args if args is not None else {}, ensure_ascii=False)
            tc = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
            if sig := part.get("thoughtSignature"):
                tc["provider_specific_fields"] = {"thought_signature": sig}
            tool_calls.append(tc)
        elif "text" in part and isinstance(part["text"], str) and part["text"] and not part.get("thought"):
            text_parts.append(part["text"])
    if not text_parts and not tool_calls:
        return None, call_counter
    message = {"role": "assistant", "content": "".join(text_parts) if text_parts else None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message, call_counter


def _convert_function_responses(parts, pending_call_ids):
    tool_messages = []
    followup_parts = []
    for part in parts:
        if isinstance(fr := part.get("functionResponse"), dict):
            name = fr.get("name", "")
            call_id = fr.get("id")
            queue = pending_call_ids.get(name)
            if call_id:
                if queue and call_id in queue:
                    queue.remove(call_id)
            elif queue:
                call_id = queue.popleft()
            else:
                call_id = f"call_{name}"

            resp = fr.get("response")
            if isinstance(resp, dict):
                if list(resp.keys()) == ["output"] and isinstance(resp["output"], str):
                    text_chunks = [resp["output"]]
                else:
                    text_chunks = [json.dumps(resp, ensure_ascii=False)]
            elif resp is not None:
                text_chunks = [str(resp)]
            else:
                text_chunks = []

            for subpart in fr.get("parts") or ():
                if not isinstance(subpart, dict):
                    continue
                if isinstance(inline := subpart.get("inlineData"), dict):
                    # Some Chat endpoints discard tool images. Attach them in a
                    # following role="user" message after all tool responses in this turn.
                    followup_parts.append({"type": "text", "text": f"[Image output from {name}]"})
                    followup_parts.append(_inline_image_part(inline))
                elif isinstance(subtext := subpart.get("text"), str) and subtext:
                    text_chunks.append(subtext)

            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "\n".join(text_chunks),
                }
            )
        elif isinstance(inline := part.get("inlineData"), dict):
            followup_parts.append(_inline_image_part(inline))
        elif "text" in part and isinstance(part["text"], str) and part["text"] and not part.get("thought"):
            followup_parts.append({"type": "text", "text": part["text"]})
    return tool_messages, followup_parts


def _convert_tools(tools):
    result = []
    for group in tools or ():
        if not isinstance(group, dict):
            continue
        for decl in group.get("functionDeclarations") or ():
            if not isinstance(decl, dict) or not decl.get("name"):
                continue
            raw_schema = decl.get("parametersJsonSchema") or decl.get("parameters")
            parameters = (
                _clean_json_schema(raw_schema)
                if isinstance(raw_schema, dict)
                else {"type": "object", "properties": {}}
            )
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": decl["name"],
                        "description": decl.get("description", ""),
                        "parameters": parameters,
                    },
                }
            )
    return result


def _clean_json_schema(obj):
    if isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            if key == "$schema":
                continue
            if key == "type" and isinstance(value, str):
                cleaned[key] = value.lower()
            else:
                cleaned[key] = _clean_json_schema(value)
        # Some Gemini endpoints validate each anyOf branch in isolation. Repeat the parent's
        # property definitions inside required-only branches, preserving the same set of valid goals.
        properties = cleaned.get("properties")
        if cleaned.get("type") == "object" and isinstance(properties, dict):
            for branch in cleaned.get("anyOf", ()):
                if isinstance(branch, dict) and branch.keys() == {"required"}:
                    names = branch["required"]
                    if names and all(name in properties for name in names):
                        branch.update(type="object", properties={name: properties[name] for name in names})
        return cleaned
    if isinstance(obj, list):
        return [_clean_json_schema(item) for item in obj]
    return obj


def _convert_usage(usage):
    if not isinstance(usage, dict):
        return {}
    meta = {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached_tokens is None:
        cached_tokens = usage.get("cached_tokens")
    if cached_tokens is None:
        cached_tokens = usage.get("cache_read_tokens")

    if isinstance(prompt_tokens, int):
        meta["promptTokenCount"] = prompt_tokens
    if isinstance(completion_tokens, int):
        if isinstance(reasoning_tokens, int) and reasoning_tokens > 0:
            meta["thoughtsTokenCount"] = reasoning_tokens
            meta["candidatesTokenCount"] = max(0, completion_tokens - reasoning_tokens)
        else:
            meta["candidatesTokenCount"] = completion_tokens
    elif isinstance(reasoning_tokens, int) and reasoning_tokens > 0:
        meta["thoughtsTokenCount"] = reasoning_tokens
    if isinstance(total_tokens, int):
        meta["totalTokenCount"] = total_tokens
    if isinstance(cached_tokens, int) and cached_tokens > 0:
        meta["cachedContentTokenCount"] = cached_tokens
    return meta
