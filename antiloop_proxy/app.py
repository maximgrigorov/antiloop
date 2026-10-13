from __future__ import annotations

import asyncio
import copy
import itertools
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

Mode = Literal["observe", "balanced", "strict"]

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

COMMON_TOKENS = {
    "true",
    "false",
    "null",
    "none",
    "http",
    "https",
    "json",
    "tool",
    "result",
    "error",
    "warning",
    "failed",
    "stderr",
    "stdout",
    "exit",
    "code",
}

SENSITIVE_PATTERNS = [
    re.compile(r"(?i)(authorization:\s*bearer\s+)[^\s]+"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(token\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(password\s*[=:]\s*)[^\s,;]+"),
]

XMLISH_FAKE_TOOL_CALL_PATTERNS = [
    re.compile(r"<tool_call>", re.IGNORECASE),
    re.compile(r"<function=[^>]+>", re.IGNORECASE),
    re.compile(r"<parameter=[^>]+>", re.IGNORECASE),
]

XMLISH_FAKE_TOOL_CALL_RETRY_PROMPT = (
    "Continue from the previous state. "
    "Do not emit XML-like or text-rendered tool calls such as <tool_call>, <function=...>, or <parameter=...>. "
    "Use only normal assistant text or native structured tool_calls."
)

ASSISTANT_TEXT_LOOP_RETRY_PROMPT = (
    "You are looping after a tool result. "
    "Do not restate prior tool output, apologize repeatedly, ask what to do next, or narrate intent without acting. "
    "Either emit the single next native structured tool_call now, or if the task is complete, answer once and stop."
)

POST_TOOL_STALL_RETRY_PROMPT = (
    "The previous continuation after the tool result stalled or took too long. "
    "Resume from the latest tool result immediately. "
    "Do not narrate intent or repeat the tool output. "
    "Either emit the single next native structured tool_call now, or if the task is complete, answer once and stop."
)

ASSISTANT_LOOP_SIGNAL_PATTERNS = [
    re.compile(r"\bthis is clearly a loop\b", re.IGNORECASE),
    re.compile(r"\bgoing in circles\b", re.IGNORECASE),
    re.compile(r"\bwhat (?:do we do )?next\b", re.IGNORECASE),
    re.compile(r"\bif needed\b", re.IGNORECASE),
    re.compile(r"\bplain text without markdown\b", re.IGNORECASE),
    re.compile(r"\bmarkdown\b", re.IGNORECASE),
    re.compile(r"\b(?:i(?:'|’)ll|i will) use the [a-z0-9_-]+ tool\b", re.IGNORECASE),
    re.compile(r"\blet me (?:run|check)\b", re.IGNORECASE),
]


@dataclass(slots=True)
class Settings:
    upstream: str = "http://127.0.0.1:8080"
    log_dir: Path = Path("~/antiloop/logs").expanduser()
    mode: Mode = "balanced"
    host: str = "0.0.0.0"
    port: int = 8081
    request_timeout: int = 300
    passthrough_timeout: int = 60
    post_tool_timeout: int = 20
    post_tool_retry_timeout: int = 30
    max_tokens_override: int = 32768
    preview_length: int = 160
    loop_message_lookback: int = 10
    loop_min_tool_results: int = 3
    loop_min_common_tokens: int = 2
    loop_similarity_ratio: float = 1.25
    loop_cycle_max_period: int = 4
    loop_cycle_min_repeats: int = 2
    redact_logs: bool = True
    force_tool_choice_when_tool_last: bool = True
    guard_stall_when_tools: bool = True
    # Recover a tool call the model rendered as markup inside `content`.
    salvage_tool_markup: bool = True
    # Copy tools declared only in prompt text into the `tools` field (fixes the cause).
    promote_prompt_tools: bool = True
    # Never let a tool call truncated by max_tokens reach the conversation history.
    guard_truncated_tool_call: bool = True
    # None = leave client/server default untouched; True/False = inject chat_template_kwargs.enable_thinking
    enable_thinking: bool | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()

        def env_str(name: str, default: str) -> str:
            value = os.getenv(name)
            return value if value not in (None, "") else default

        def env_int(name: str, default: int) -> int:
            value = os.getenv(name)
            if value in (None, ""):
                return default
            return int(value)

        def env_float(name: str, default: float) -> float:
            value = os.getenv(name)
            if value in (None, ""):
                return default
            return float(value)

        def env_bool(name: str, default: bool) -> bool:
            value = os.getenv(name)
            if value in (None, ""):
                return default
            return value.lower() in {"1", "true", "yes", "on"}

        mode = env_str("PROXY_MODE", defaults.mode)
        if mode not in {"observe", "balanced", "strict"}:
            raise RuntimeError("PROXY_MODE must be one of: observe, balanced, strict")

        _thinking = os.getenv("PROXY_ENABLE_THINKING")
        enable_thinking = (
            None if _thinking in (None, "")
            else _thinking.lower() in {"1", "true", "yes", "on"}
        )

        return cls(
            upstream=env_str("PROXY_UPSTREAM", defaults.upstream).rstrip("/"),
            log_dir=Path(env_str("PROXY_LOG_DIR", str(defaults.log_dir))).expanduser(),
            mode=mode,  # type: ignore[arg-type]
            host=env_str("PROXY_HOST", defaults.host),
            port=env_int("PROXY_PORT", defaults.port),
            request_timeout=env_int("PROXY_REQUEST_TIMEOUT", defaults.request_timeout),
            passthrough_timeout=env_int("PROXY_PASSTHROUGH_TIMEOUT", defaults.passthrough_timeout),
            post_tool_timeout=max(1, env_int("PROXY_POST_TOOL_TIMEOUT", defaults.post_tool_timeout)),
            post_tool_retry_timeout=max(
                1,
                env_int("PROXY_POST_TOOL_RETRY_TIMEOUT", defaults.post_tool_retry_timeout),
            ),
            max_tokens_override=env_int("PROXY_MAX_TOKENS_OVERRIDE", defaults.max_tokens_override),
            preview_length=env_int("PROXY_PREVIEW_LENGTH", defaults.preview_length),
            loop_message_lookback=env_int("PROXY_LOOP_MESSAGE_LOOKBACK", defaults.loop_message_lookback),
            loop_min_tool_results=max(2, env_int("PROXY_LOOP_MIN_TOOL_RESULTS", defaults.loop_min_tool_results)),
            loop_min_common_tokens=max(1, env_int("PROXY_LOOP_MIN_COMMON_TOKENS", defaults.loop_min_common_tokens)),
            loop_similarity_ratio=max(1.0, env_float("PROXY_LOOP_SIMILARITY_RATIO", defaults.loop_similarity_ratio)),
            loop_cycle_max_period=max(2, env_int("PROXY_LOOP_CYCLE_MAX_PERIOD", defaults.loop_cycle_max_period)),
            loop_cycle_min_repeats=max(2, env_int("PROXY_LOOP_CYCLE_MIN_REPEATS", defaults.loop_cycle_min_repeats)),
            redact_logs=env_bool("PROXY_REDACT_LOGS", defaults.redact_logs),
            force_tool_choice_when_tool_last=env_bool(
                "PROXY_FORCE_TOOL_CHOICE_WHEN_TOOL_LAST",
                defaults.force_tool_choice_when_tool_last,
            ),
            guard_stall_when_tools=env_bool(
                "PROXY_GUARD_STALL_WHEN_TOOLS",
                defaults.guard_stall_when_tools,
            ),
            salvage_tool_markup=env_bool(
                "PROXY_SALVAGE_TOOL_MARKUP",
                defaults.salvage_tool_markup,
            ),
            promote_prompt_tools=env_bool(
                "PROXY_PROMOTE_PROMPT_TOOLS",
                defaults.promote_prompt_tools,
            ),
            guard_truncated_tool_call=env_bool(
                "PROXY_GUARD_TRUNCATED_TOOL_CALL",
                defaults.guard_truncated_tool_call,
            ),
            enable_thinking=enable_thinking,
        )


@dataclass(slots=True)
class ProxyState:
    settings: Settings
    request_ids: itertools.count
    log_lock: Lock


@dataclass(slots=True)
class LoopResult:
    detected: bool
    consecutive_similar: int
    reason: str = ""


@dataclass(slots=True)
class RequestMeta:
    tools_count: int
    last_role: str | None
    last_content_preview: str
    tool_choice_original: Any
    tool_choice_effective: Any
    injected: bool
    injection_skipped: bool
    loop_detected: bool
    loop_reason: str
    consecutive_similar: int
    mode: Mode
    stream: bool
    max_tokens_effective: Any
    prompt_tools_promoted: tuple[str, ...] = ()


logger = logging.getLogger("antiloop_proxy")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")



def sanitize_text(text: str, redact: bool) -> str:
    if not redact:
        return text
    value = text
    for pattern in SENSITIVE_PATTERNS:
        value = pattern.sub(r"\1<redacted>", value)
    return value



def preview(value: Any, *, length: int, redact: bool) -> str:
    if value is None:
        return ""
    normalized = sanitize_text(str(value).replace("\n", " ").strip(), redact)
    return normalized[:length] + ("..." if len(normalized) > length else "")



def extract_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part.get("input"), str):
                    parts.append(part["input"])
                elif isinstance(part.get("output"), str):
                    parts.append(part["output"])
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts)
    if isinstance(value, dict):
        for key in ("text", "content", "input", "output"):
            if key in value:
                return extract_content(value[key])
    return str(value)



def significant_tokens(text: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_./:-]{4,}", text)
        if not token.isdigit() and token.lower() not in COMMON_TOKENS
    }



def detect_xmlish_fake_tool_call(content_text: str, *, tool_calls_count: int) -> bool:
    if tool_calls_count > 0 or not content_text:
        return False

    matches = sum(bool(pattern.search(content_text)) for pattern in XMLISH_FAKE_TOOL_CALL_PATTERNS)
    return matches >= 2



def _normalized_nonempty_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        normalized = re.sub(r"\s+", " ", raw_line).strip().strip("`*_#>-").strip()
        if normalized:
            lines.append(normalized.lower())
    return lines



def detect_assistant_text_loop(content_text: str, *, tool_calls_count: int) -> bool:
    if tool_calls_count > 0 or not content_text:
        return False

    lines = _normalized_nonempty_lines(content_text)
    if len(lines) < 4:
        return False

    repeated_lines = {line for line in lines if len(line) >= 12 and lines.count(line) >= 3}
    pattern_hits = sum(bool(pattern.search(content_text)) for pattern in ASSISTANT_LOOP_SIGNAL_PATTERNS)

    if len(repeated_lines) >= 2:
        return True
    if repeated_lines and pattern_hits >= 1:
        return True
    return False



def extract_reasoning_text(source: Any) -> str:
    """Текст размышлений из ответа, если модель думающая.

    Принимает и распарсенный payload, и сырую строку тела: в log_response
    payload недоступен, а content_text при пустом content и есть всё тело.

    Нужен только для журнала. В detect_* его подставлять нельзя: там content
    означает «модель написала текст вместо вызова», а раздумья — нормальная
    часть ответа, и xmlish-детектор начал бы срабатывать на упоминания
    <tool_call> внутри рассуждения.
    """
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except Exception:
            return ""
    try:
        message = ((source or {}).get("choices") or [{}])[0].get("message") or {}
        return str(message.get("reasoning_content") or "")
    except Exception:
        return ""


def extract_completion_details(resp: httpx.Response) -> tuple[str, int, str, Any]:
    finish_reason = "unknown"
    tool_calls_count = 0
    content_text = resp.text
    payload: Any = None
    try:
        payload = resp.json()
        choice = (payload.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason", "unknown")
        tool_calls_count = len(choice.get("message", {}).get("tool_calls") or [])
        content_text = extract_content(choice.get("message", {}).get("content")) or resp.text
    except Exception:
        pass
    return finish_reason, tool_calls_count, content_text, payload



def completion_payload_to_sse(payload: dict[str, Any]) -> bytes:
    """Convert a NON-streaming chat.completion payload into a streaming SSE sequence
    of chat.completion.chunk events. Streaming clients (e.g. Zed) require `object:
    chat.completion.chunk` with `choices[].delta` — feeding them a raw `chat.completion`
    with `choices[].message` makes them fail to extract content/tool_calls and stop."""
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")

    base = {
        "id": payload.get("id"),
        "object": "chat.completion.chunk",
        "created": payload.get("created"),
        "model": payload.get("model"),
    }
    if payload.get("system_fingerprint") is not None:
        base["system_fingerprint"] = payload["system_fingerprint"]

    delta: dict[str, Any] = {"role": message.get("role", "assistant")}
    if message.get("content") is not None:
        delta["content"] = message.get("content")
    if message.get("reasoning_content") is not None:
        delta["reasoning_content"] = message.get("reasoning_content")
    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        delta["tool_calls"] = [
            {
                "index": i,
                **({"id": tc["id"]} if tc.get("id") is not None else {}),
                "type": tc.get("type", "function"),
                "function": tc.get("function", {}),
            }
            for i, tc in enumerate(tool_calls)
        ]

    first = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
    return (
        f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
        f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
        "data: [DONE]\n\n"
    ).encode("utf-8")



async def maybe_retry_problematic_completion(
    *,
    client: httpx.AsyncClient,
    upstream: str,
    body: dict[str, Any],
    last_role: str | None,
    finish_reason: str,
    tool_calls_count: int,
    content_text: str,
    payload: Any,
    tools_count: int = 0,
    force_tool_choice: bool = False,
    salvage_tool_markup: bool = False,
    guard_truncated_tool_call: bool = False,
    tools: Any = None,
) -> tuple[
    httpx.Response | None, str, int, str, Any, bool, bool, bool, bool, bool, bool, bool, bool
]:
    salvaged = False
    payload_modified = False

    # A truncated tool call must be dealt with FIRST: passing it on poisons the history
    # and the next request dies with a 500 from the template renderer.
    if guard_truncated_tool_call:
        broken = truncated_tool_call_names(payload, finish_reason=finish_reason)
        if broken:
            retry_body = build_retry_body_for_truncated_tool_call(body, names=broken)
            retry_resp = await client.post(f"{upstream}/v1/chat/completions", json=retry_body)
            finish_reason, tool_calls_count, content_text, payload = extract_completion_details(retry_resp)
            payload_modified = True
            if truncated_tool_call_names(payload, finish_reason=finish_reason):
                payload = strip_broken_tool_calls(payload)
                finish_reason, tool_calls_count, content_text, _ = extract_completion_details_from_payload(payload)

    # Then try to recover a call the model rendered as markup, which costs no round trip.
    if salvage_tool_markup and tool_calls_count == 0:
        recovered, cleaned = salvage_tool_calls_from_content(content_text, tools=tools)
        if recovered:
            payload = inject_tool_calls_into_payload(payload, recovered, cleaned)
            finish_reason, tool_calls_count, content_text, _ = extract_completion_details_from_payload(payload)
            salvaged = True
            payload_modified = True
            return (
                None, finish_reason, tool_calls_count, content_text, payload,
                False, False, False, False, False, False, salvaged, payload_modified,
            )

    xmlish_retry_attempted = False
    xmlish_retry_recovered = False
    assistant_loop_retry_attempted = False
    assistant_loop_retry_recovered = False
    tool_intent_retry_attempted = False
    tool_intent_retry_recovered = False
    retry_resp: httpx.Response | None = None

    if detect_xmlish_fake_tool_call(content_text, tool_calls_count=tool_calls_count):
        xmlish_retry_attempted = True
        retry_body = build_retry_body_for_xmlish_fake_tool_call(body, content_text)
        retry_resp = await client.post(f"{upstream}/v1/chat/completions", json=retry_body)
        finish_reason, tool_calls_count, content_text, payload = extract_completion_details(retry_resp)
        xmlish_retry_recovered = not detect_xmlish_fake_tool_call(content_text, tool_calls_count=tool_calls_count)

    if last_role == "tool" and detect_assistant_text_loop(content_text, tool_calls_count=tool_calls_count):
        assistant_loop_retry_attempted = True
        retry_body = build_retry_body_for_assistant_text_loop(body, content_text)
        retry_resp = await client.post(f"{upstream}/v1/chat/completions", json=retry_body)
        finish_reason, tool_calls_count, content_text, payload = extract_completion_details(retry_resp)
        assistant_loop_retry_recovered = not detect_assistant_text_loop(content_text, tool_calls_count=tool_calls_count)

    if detect_tool_intent_without_call(
        content_text,
        tool_calls_count=tool_calls_count,
        tools_available=tools_count > 0,
        finish_reason=finish_reason,
    ):
        tool_intent_retry_attempted = True
        retry_body = build_retry_body_for_tool_intent(
            body, content_text, force_tool_choice=force_tool_choice
        )
        retry_resp = await client.post(f"{upstream}/v1/chat/completions", json=retry_body)
        finish_reason, tool_calls_count, content_text, payload = extract_completion_details(retry_resp)
        tool_intent_retry_recovered = tool_calls_count > 0

    return (
        retry_resp,
        finish_reason,
        tool_calls_count,
        content_text,
        payload,
        xmlish_retry_attempted,
        xmlish_retry_recovered,
        assistant_loop_retry_attempted,
        assistant_loop_retry_recovered,
        tool_intent_retry_attempted,
        tool_intent_retry_recovered,
        salvaged,
        payload_modified or retry_resp is not None,
    )



def extract_completion_details_from_payload(payload: Any) -> tuple[str, int, str, Any]:
    """Same shape as extract_completion_details, but for an already-parsed payload
    (used after a repair rewrites it in place, with no HTTP response to re-read)."""
    choice = ((payload or {}).get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return (
        choice.get("finish_reason") or "",
        len(message.get("tool_calls") or []),
        extract_content(message.get("content")),
        payload,
    )


def inject_tool_calls_into_payload(
    payload: Any, tool_calls: list[dict[str, Any]], cleaned_content: str
) -> Any:
    """Rewrite a completion payload so a salvaged call looks like a native one."""
    if not isinstance(payload, dict) or not payload.get("choices"):
        payload = {"choices": [{"index": 0, "message": {"role": "assistant"}}]}
    choice = payload["choices"][0]
    message = choice.setdefault("message", {})
    message["role"] = message.get("role", "assistant")
    message["content"] = cleaned_content or None
    message["tool_calls"] = tool_calls
    choice["finish_reason"] = "tool_calls"
    return payload



def build_retry_body_for_xmlish_fake_tool_call(body: dict[str, Any], content_text: str) -> dict[str, Any]:
    retry_body = copy.deepcopy(body)
    retry_messages = list(retry_body.get("messages", []) or [])
    retry_messages.append({"role": "assistant", "content": content_text})
    retry_messages.append({"role": "user", "content": XMLISH_FAKE_TOOL_CALL_RETRY_PROMPT})
    retry_body["messages"] = retry_messages
    return retry_body



def build_retry_body_for_assistant_text_loop(body: dict[str, Any], content_text: str) -> dict[str, Any]:
    retry_body = copy.deepcopy(body)
    retry_body["stream"] = False
    retry_messages = list(retry_body.get("messages", []) or [])
    retry_messages.append({"role": "assistant", "content": content_text})
    retry_messages.append({"role": "user", "content": ASSISTANT_TEXT_LOOP_RETRY_PROMPT})
    retry_body["messages"] = retry_messages
    return retry_body



def build_retry_body_for_post_tool_stall(body: dict[str, Any]) -> dict[str, Any]:
    retry_body = copy.deepcopy(body)
    retry_body["stream"] = False
    retry_messages = list(retry_body.get("messages", []) or [])
    retry_messages.append({"role": "user", "content": POST_TOOL_STALL_RETRY_PROMPT})
    retry_body["messages"] = retry_messages
    return retry_body



# Shell/command code fence written as prose instead of a native tool call.
SHELL_FENCE_PATTERN = re.compile(
    r"```[ \t]*(?:bash|sh|shell|shell-session|console|zsh|cmd|powershell|ps1)\b",
    re.IGNORECASE,
)

# Turn that ENDS by announcing a next action (RU/EN, first-person near-future) but
# emits no tool_call — "Сначала посмотрю содержимое директории.", "Let me check ...".
NEXT_ACTION_INTENT_PATTERNS = [
    re.compile(
        r"\b(?:посмотрю|гляну|проверю|попробую|выполню|запущу|сделаю|найду|прочита|прочту|"
        r"использую|начну|перейд[уё]|изучу|уточню|определю|получу|запрошу|соберу|проанализирую)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i(?:'|’)?ll|i will|i(?:'|’)?m going to|i am going to|let me|let(?:'|’)?s|"
        r"next i|now i|first i)\s+(?:run|check|look|see|try|inspect|examine|start|use|read|"
        r"find|list|open|explore|begin|proceed|search|query|fetch|review|gather|analy[sz]e)\b",
        re.IGNORECASE,
    ),
]

TOOL_INTENT_RETRY_PROMPT = (
    "You described your next action in the message body (a command block, or an "
    "\"I'll look/check/run ...\" statement) but did not call any tool. Prose is NOT executed. "
    "Issue your very next action as a single native tool call now, with empty message content "
    "and no explanation."
)


def _trailing_line(content_text: str) -> str:
    lines = [ln.strip() for ln in content_text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def detect_tool_intent_without_call(
    content_text: str,
    *,
    tool_calls_count: int,
    tools_available: bool,
    finish_reason: str | None,
) -> bool:
    """Model ended a turn (finish_reason=stop) with tools available but no structured
    tool_calls, having instead either (a) written a shell-command code fence, or
    (b) closed the turn by announcing its next action in prose ("Сначала посмотрю ...",
    "Let me check ..."). Both are 'action described as text instead of a tool call'
    stalls (distinct from XML-ish fake markup). The trailing-line check keeps genuine
    final answers (past-tense summaries, user-facing conclusions) from matching."""
    if tool_calls_count > 0 or not content_text or not tools_available:
        return False
    if finish_reason not in ("stop", None):
        return False
    if SHELL_FENCE_PATTERN.search(content_text):
        return True
    tail = _trailing_line(content_text)
    return any(pattern.search(tail) for pattern in NEXT_ACTION_INTENT_PATTERNS)


def build_retry_body_for_tool_intent(
    body: dict[str, Any], content_text: str, *, force_tool_choice: bool = False
) -> dict[str, Any]:
    retry_body = copy.deepcopy(body)
    retry_body["stream"] = False
    # NOTE: forcing tool_choice="required" makes some models (Gemma 4 on llama.cpp b9664)
    # run away generating and never terminate. Only force it when explicitly enabled;
    # otherwise the nudge prompt alone reliably recovers a native tool call.
    if force_tool_choice and len(retry_body.get("tools", []) or []) > 0:
        retry_body["tool_choice"] = "required"
    retry_messages = list(retry_body.get("messages", []) or [])
    retry_messages.append({"role": "assistant", "content": content_text})
    retry_messages.append({"role": "user", "content": TOOL_INTENT_RETRY_PROMPT})
    retry_body["messages"] = retry_messages
    return retry_body



async def post_with_optional_timeout(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    *,
    timeout_seconds: int | None = None,
) -> httpx.Response:
    request_coro = client.post(url, json=body)
    if timeout_seconds is None:
        return await request_coro
    try:
        return await asyncio.wait_for(request_coro, timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise httpx.ReadTimeout(f"wall-clock timeout after {timeout_seconds}s", request=None) from exc



async def request_with_post_tool_stall_recovery(
    *,
    client: httpx.AsyncClient,
    upstream: str,
    body: dict[str, Any],
    last_role: str | None,
    tools_count: int,
    settings: Settings,
) -> tuple[httpx.Response, bool, bool]:
    stall_retry_attempted = False
    stall_retry_recovered = False

    should_guard = last_role == "tool" and tools_count > 0
    try:
        return (
            await post_with_optional_timeout(
                client,
                f"{upstream}/v1/chat/completions",
                body,
                timeout_seconds=settings.post_tool_timeout if should_guard else None,
            ),
            stall_retry_attempted,
            stall_retry_recovered,
        )
    except httpx.TimeoutException:
        if not should_guard:
            raise
        stall_retry_attempted = True
        retry_body = build_retry_body_for_post_tool_stall(body)
        retry_resp = await post_with_optional_timeout(
            client,
            f"{upstream}/v1/chat/completions",
            retry_body,
            timeout_seconds=settings.post_tool_retry_timeout,
        )
        stall_retry_recovered = True
        return retry_resp, stall_retry_attempted, stall_retry_recovered



def tool_call_signature(message: dict[str, Any]) -> str:
    """Подпись набора вызовов инструментов в одном ответе ассистента.

    Имя функции плюс нормализованные аргументы. Нужна, чтобы отличить
    «та же команда ещё раз» от «другая команда»: без аргументов любые два
    вызова read_file выглядели бы одинаково.
    """
    parts: list[str] = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        if isinstance(args, dict):
            norm = ",".join(f"{k}={str(args[k]).strip().lower()[:120]}" for k in sorted(args))
        else:
            norm = str(args).strip().lower()[:120]
        parts.append(f"{name}({norm})")
    return "|".join(parts)


def detect_tool_call_cycle(messages: list[dict[str, Any]], settings: Settings) -> LoopResult:
    """Чередование вызовов инструментов: A-B-A-B, A-B-C-A-B-C.

    evaluate_loop ловит только период 1 — когда подряд идут текстуально
    одинаковые tool-результаты. Наблюдённый отказ (2026-10-13, Grug на задаче
    про Jira) выглядел иначе: модель тринадцать ходов чередовала два разных
    вызова, получала два разных результата, и ни один детектор не сработал.
    Множество результатов состояло из двух элементов, а не из одного.

    Здесь ищем в хвосте последовательности подписей период от 2 до
    loop_cycle_max_period, повторённый не менее loop_cycle_min_repeats раз.
    """
    recent = (
        messages[-settings.loop_message_lookback :]
        if settings.loop_message_lookback > 0
        else messages
    )
    sigs = [
        tool_call_signature(m)
        for m in recent
        if m.get("role") == "assistant" and m.get("tool_calls")
    ]
    sigs = [x for x in sigs if x]
    if len(sigs) < 4:
        return LoopResult(False, 0, "")

    for period in range(2, settings.loop_cycle_max_period + 1):
        need = period * settings.loop_cycle_min_repeats
        if len(sigs) < need:
            continue
        window = sigs[-need:]
        base = window[:period]
        if len(set(base)) < 2:
            continue                      # период 1 — это забота evaluate_loop
        if all(window[i] == base[i % period] for i in range(need)):
            shown = " -> ".join(x.split("(")[0] or "?" for x in base)
            return LoopResult(
                True,
                need,
                f"tool calls cycle with period {period}: {shown}",
            )
    return LoopResult(False, 0, "")


def evaluate_loop(messages: list[dict[str, Any]], settings: Settings) -> LoopResult:
    recent_messages = (
        messages[-settings.loop_message_lookback :]
        if settings.loop_message_lookback > 0
        else messages
    )
    cycle = detect_tool_call_cycle(messages, settings)
    if cycle.detected:
        return cycle

    tool_contents = [
        extract_content(message.get("content"))
        for message in recent_messages
        if message.get("role") == "tool"
    ]

    if len(tool_contents) < settings.loop_min_tool_results:
        return LoopResult(False, 0, "")

    latest = tool_contents[-settings.loop_min_tool_results :]
    lengths = [len(item) for item in latest]
    min_len, max_len = min(lengths), max(lengths)
    consecutive_similar = 0
    if min_len == 0 and max_len == 0:
        consecutive_similar = len(latest)
    elif min_len > 0 and max_len / min_len <= settings.loop_similarity_ratio:
        consecutive_similar = len(latest)

    normalized = [item.strip().lower() for item in latest if item.strip()]
    if normalized and len(set(normalized)) == 1:
        return LoopResult(True, consecutive_similar, "recent tool results are textually identical")

    token_sets = [significant_tokens(item) for item in latest if item.strip()]
    if len(token_sets) < settings.loop_min_tool_results:
        return LoopResult(False, consecutive_similar, "")

    common = set.intersection(*token_sets) if token_sets else set()
    if len(common) >= settings.loop_min_common_tokens:
        sample = ", ".join(sorted(common)[:3])
        return LoopResult(True, consecutive_similar, f"common tokens across recent tool results: {sample}")

    return LoopResult(False, consecutive_similar, "")



def sanitize_headers(headers: httpx.Headers | dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in dict(headers).items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }



def choose_tool_policy(
    *,
    body: dict[str, Any],
    settings: Settings,
    loop_result: LoopResult,
) -> tuple[Any, Any, bool, bool]:
    messages = body.get("messages", []) or []
    last_role = messages[-1].get("role") if messages else None
    tools_count = len(body.get("tools", []) or [])
    original = body.get("tool_choice")

    injected = False
    skipped = False
    effective = original

    if settings.mode == "observe":
        return original, effective, injected, skipped

    if tools_count <= 0 or last_role != "tool" or not settings.force_tool_choice_when_tool_last:
        return original, effective, injected, skipped

    if loop_result.detected:
        skipped = True
        return original, effective, injected, skipped

    if settings.mode == "strict":
        effective = "required"
        body["tool_choice"] = effective
        injected = original != effective
        return original, effective, injected, skipped

    if original in (None, "auto"):
        effective = "required"
        body["tool_choice"] = effective
        injected = True

    return original, effective, injected, skipped



def apply_request_policy(body: dict[str, Any], settings: Settings) -> tuple[dict[str, Any], RequestMeta]:
    promoted: list[str] = []
    if settings.mode != "observe" and settings.promote_prompt_tools:
        promoted = promote_prompt_tools(body)

    messages = body.get("messages", []) or []
    last_message = messages[-1] if messages else {}
    loop_result = evaluate_loop(messages, settings)
    original_tool_choice, tool_choice_effective, injected, injection_skipped = choose_tool_policy(
        body=body,
        settings=settings,
        loop_result=loop_result,
    )

    if settings.max_tokens_override > 0 and body.get("max_tokens") in (None, 0, ""):
        body["max_tokens"] = settings.max_tokens_override

    if settings.enable_thinking is not None:
        kwargs = body.get("chat_template_kwargs")
        if not isinstance(kwargs, dict):
            kwargs = {}
        kwargs["enable_thinking"] = settings.enable_thinking
        body["chat_template_kwargs"] = kwargs

    meta = RequestMeta(
        tools_count=len(body.get("tools", []) or []),
        last_role=last_message.get("role"),
        last_content_preview=preview(
            extract_content(last_message.get("content")),
            length=settings.preview_length,
            redact=settings.redact_logs,
        ),
        tool_choice_original=original_tool_choice,
        tool_choice_effective=tool_choice_effective,
        injected=injected,
        injection_skipped=injection_skipped,
        loop_detected=loop_result.detected,
        loop_reason=loop_result.reason,
        consecutive_similar=loop_result.consecutive_similar,
        mode=settings.mode,
        stream=bool(body.get("stream", False)),
        max_tokens_effective=body.get("max_tokens"),
        prompt_tools_promoted=tuple(promoted),
    )
    return body, meta



# ---------------------------------------------------------------------------
# Repairing tool calls that never became structured tool_calls
#
# Measured on llama.cpp b10276 with three model families, all with tools passed
# ONLY as prose in the system prompt (no `tools` field in the request):
#
#   gemma-4-26B-A4B  4/4 attempts:  <|tool_call>call:functions.system_metrics({metric: "gpu"})<tool_call|>
#   GLM-4.7-Flash    3/6 attempts:  <tool_call>functions/system_metrics({metric: "gpu"})
#                                   function system_metrics(metric="gpu")
#                                   tool_calls parameter (for reference):
#                                   [{"name": "system_metrics", "arguments": "{\"metric\": \"gpu\"}"}]
#   gpt-oss-20b      0/6 leaks, but 0/6 native calls either — it answers in prose.
#
# Two lessons drive the code below.
#
# 1. The markup a model invents is NOT stable — one model produced four different
#    shapes in six attempts, and one of them is indistinguishable from prose. So
#    pattern-matching the markup can only ever be a safety net, never the fix.
# 2. The actual cause is the missing `tools` field: without it llama.cpp builds no
#    tool grammar and installs no parser, so the model imitates its template by hand.
#    Promoting prompt-declared tools into the field fixes the cause for every model
#    at once (all three: 6/6 native calls once the field is present).
#
# Hence `promote_prompt_tools` (cause) plus `salvage_tool_calls_from_content` (net).
# Salvage only fires when the extracted name matches a tool the request actually
# declared, which is what makes it safe: a hallucinated name is never salvaged.
# ---------------------------------------------------------------------------

LEFTOVER_MARKUP_RE = re.compile(
    r"<\|?/?tool_call\|?>|</?function[^>]*>|</?parameter[^>]*>|<\|channel\|>\w*",
    re.IGNORECASE,
)

_ARG_KEY_VALUE_RE = re.compile(
    r"<arg_key>\s*(?P<key>.*?)\s*</arg_key>\s*<arg_value>\s*(?P<value>.*?)\s*</arg_value>",
    re.DOTALL,
)

# `{metric: "gpu"}` — a JS-ish object literal with an unquoted key. Models emit this
# constantly and json.loads rejects it, so bare keys get quoted before parsing.
_BARE_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_.-]*)(\s*:)")

# NAME(key="value", other=3) — keyword-argument call form.
_KWARGS_CALL_RE = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)\s*\((?P<kwargs>[^()]*=[^()]*)\)"
)

_SALVAGE_NAME = r"(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)"
_SALVAGE_ARGS = r"(?P<args>\{.*?\})"

# Ordered most-specific first; every pattern must yield a name and a JSON-ish object.
SALVAGE_CALL_PATTERNS = [
    # <|tool_call>call:functions.NAME({...})<tool_call|>   (gemma-4, observed)
    re.compile(
        r"<\|?tool_call\|?>\s*(?:call\s*:\s*)?(?:functions?\s*[./]\s*)?"
        + _SALVAGE_NAME + r"\s*\(\s*" + _SALVAGE_ARGS + r"\s*\)",
        re.DOTALL | re.IGNORECASE,
    ),
    # <tool_call>functions/NAME({...})                     (GLM, observed)
    re.compile(
        r"<\|?tool_call\|?>\s*functions?\s*[./]\s*" + _SALVAGE_NAME
        + r"\s*\(\s*" + _SALVAGE_ARGS + r"\s*\)",
        re.DOTALL | re.IGNORECASE,
    ),
    # <function=NAME>{...}                                 (older Qwen-ish)
    re.compile(
        r"<function\s*=\s*" + _SALVAGE_NAME + r"\s*>\s*" + _SALVAGE_ARGS,
        re.DOTALL | re.IGNORECASE,
    ),
    # <|channel|>commentary to=functions.NAME ... {...}    (harmony)
    re.compile(
        r"to\s*=\s*functions?\s*[./]\s*" + _SALVAGE_NAME + r".*?" + _SALVAGE_ARGS,
        re.DOTALL | re.IGNORECASE,
    ),
    # bare functions.NAME({...}) anywhere in the prose
    re.compile(
        r"\bfunctions?\s*[./]\s*" + _SALVAGE_NAME + r"\s*\(\s*" + _SALVAGE_ARGS + r"\s*\)",
        re.DOTALL | re.IGNORECASE,
    ),
]

# <tool_call>{"name": ..., "arguments": {...}}</tool_call>  (Qwen native template)
SALVAGE_JSON_IN_TAG_RE = re.compile(
    r"<\|?tool_call\|?>\s*(?P<json>\{.*?\})\s*<\/?\|?tool_call\|?>?",
    re.DOTALL | re.IGNORECASE,
)

def balanced_json_spans(text: str) -> list[tuple[int, int]]:
    """Spans of balanced {...} / [...] regions, outermost first.

    A regex cannot do this: the narrated form GLM emits is `[{"name": ...}]`, i.e.
    nested, and any character-class attempt either stops at the first brace or runs
    past the end of the object.
    """
    spans: list[tuple[int, int]] = []
    openers = {"{": "}", "[": "]"}
    i = 0
    while i < len(text):
        if text[i] in openers:
            depth = 0
            in_string = False
            escape = False
            for j in range(i, len(text)):
                ch = text[j]
                if escape:
                    escape = False
                    continue
                if ch == "\\":
                    escape = True
                    continue
                if ch == '"':
                    in_string = not in_string
                    continue
                if in_string:
                    continue
                if ch in openers:
                    depth += 1
                elif ch in ("}", "]"):
                    depth -= 1
                    if depth == 0:
                        spans.append((i, j + 1))
                        i = j
                        break
            else:
                break
        i += 1
    return spans

# <tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>  (GLM native)
SALVAGE_ARGKEY_RE = re.compile(
    r"<\|?tool_call\|?>\s*(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)\s*(?P<body>(?:<arg_key>.*?</arg_value>\s*)+)",
    re.DOTALL | re.IGNORECASE,
)


def lenient_json_object(text: str) -> dict[str, Any] | None:
    """Parse an object literal a model wrote by hand.

    Handles strict JSON first, then the two deviations models actually produce:
    unquoted keys (`{metric: "gpu"}`) and single-quoted strings. Returns None when
    the text cannot be read as an object — callers must treat that as "do not salvage"
    rather than guessing.
    """
    if not text:
        return None
    for candidate in (text, _BARE_KEY_RE.sub(r'\1"\2"\3', text)):
        for attempt in (candidate, candidate.replace("'", '"')):
            try:
                parsed = json.loads(attempt)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def _coerce_scalar(raw: str) -> Any:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _parse_kwargs(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    depth = 0
    current = ""
    parts: list[str] = []
    for ch in text:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
            continue
        current += ch
    if current.strip():
        parts.append(current)
    for part in parts:
        if "=" not in part:
            continue
        key, _, value = part.partition("=")
        key = key.strip()
        if key:
            out[key] = _coerce_scalar(value)
    return out


def declared_tool_names(tools: Any) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _make_tool_call(name: str, arguments: dict[str, Any], index: int = 0) -> dict[str, Any]:
    return {
        "id": f"salvaged_{index}_{abs(hash((name, json.dumps(arguments, sort_keys=True)))) % (10**12)}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def salvage_tool_calls_from_content(
    content_text: str, *, tools: Any
) -> tuple[list[dict[str, Any]] | None, str]:
    """Recover structured tool_calls from tool markup a model wrote into `content`.

    Returns (tool_calls, remaining_content). Returns (None, content_text) unchanged
    when nothing could be recovered *and validated*: the recovered name must be one of
    the tools the request declared. Without that check a salvage step would invent
    calls out of prose, which is worse than the stall it is trying to fix — so a
    request with no `tools` field can never be salvaged, only promoted (see
    promote_prompt_tools).
    """
    names = declared_tool_names(tools)
    if not content_text or not names:
        return None, content_text

    def _accept(name: str, args: dict[str, Any], span: tuple[int, int]):
        cleaned = content_text[: span[0]] + content_text[span[1]:]
        # Strip markup fragments the matched span did not cover, so the client is not
        # shown orphaned tokens such as gemma's trailing `<tool_call|>`.
        cleaned = LEFTOVER_MARKUP_RE.sub("", cleaned).strip()
        return [_make_tool_call(name, args)], cleaned

    # 1. <tool_call>NAME<arg_key>..</arg_key><arg_value>..</arg_value>  (GLM native)
    match = SALVAGE_ARGKEY_RE.search(content_text)
    if match and match.group("name") in names:
        args = {
            k: _coerce_scalar(v)
            for k, v in _ARG_KEY_VALUE_RE.findall(match.group("body"))
        }
        if args:
            return _accept(match.group("name"), args, match.span())

    # 2. name + object-literal argument forms
    for pattern in SALVAGE_CALL_PATTERNS:
        for match in pattern.finditer(content_text):
            name = match.group("name")
            if name not in names:
                continue
            args = lenient_json_object(match.group("args"))
            if args is not None:
                return _accept(name, args, match.span())

    # 3. <tool_call>{"name": ..., "arguments": ...}</tool_call>
    for match in SALVAGE_JSON_IN_TAG_RE.finditer(content_text):
        spec = lenient_json_object(match.group("json"))
        if not spec:
            continue
        name = spec.get("name")
        if not isinstance(name, str) or name not in names:
            continue
        raw_args = spec.get("arguments", spec.get("parameters", {}))
        args = raw_args if isinstance(raw_args, dict) else lenient_json_object(str(raw_args)) or {}
        return _accept(name, args, match.span())

    # 4. a narrated JSON spec: [{"name": ..., "arguments": "..."}]
    for start, end in balanced_json_spans(content_text):
        raw = content_text[start:end]
        if '"name"' not in raw:
            continue
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        entries = parsed if isinstance(parsed, list) else [parsed]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or name not in names:
                continue
            raw_args = entry.get("arguments", entry.get("parameters", {}))
            if isinstance(raw_args, str):
                args = lenient_json_object(raw_args) or {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            return _accept(name, args, (start, end))

    # 5. NAME(key="value") keyword form — last, it is the loosest
    for match in _KWARGS_CALL_RE.finditer(content_text):
        name = match.group("name")
        if name not in names:
            continue
        args = _parse_kwargs(match.group("kwargs"))
        if args:
            return _accept(name, args, match.span())

    return None, content_text


# --------------------------------------------------------------------------
# Promoting tools that the client described in the prompt into the `tools` field
# --------------------------------------------------------------------------

# <tools> {...} {...} </tools>  — Qwen/GLM style block of JSON specs.
PROMPT_TOOLS_TAG_RE = re.compile(r"<tools>(?P<body>.*?)</tools>", re.DOTALL | re.IGNORECASE)

# namespace functions { type NAME = (_: {...}) => any; }  — harmony/TypeScript style.
PROMPT_TOOLS_TS_RE = re.compile(
    r"type\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(\s*_?\s*:\s*(?P<params>\{.*?\})\s*\)\s*=>",
    re.DOTALL,
)

_TS_FIELD_RE = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<optional>\?)?\s*:\s*(?P<type>[^,\n}]+)"
)


def _ts_type_to_schema(raw: str) -> dict[str, Any]:
    raw = raw.strip().rstrip(",").strip()
    if "|" in raw and '"' in raw:
        values = [part.strip().strip('"\'') for part in raw.split("|")]
        return {"type": "string", "enum": [v for v in values if v]}
    mapping = {
        "string": "string", "number": "number", "integer": "integer",
        "boolean": "boolean", "any": "string",
    }
    if raw.endswith("[]"):
        return {"type": "array", "items": {"type": mapping.get(raw[:-2].strip(), "string")}}
    return {"type": mapping.get(raw, "string")}


def parse_prompt_tool_specs(text: str) -> list[dict[str, Any]]:
    """Extract OpenAI tool specs from tool documentation embedded in prompt text.

    Supports the two forms clients actually emit: a <tools> block of JSON specs, and
    a TypeScript-ish `namespace functions { type NAME = (_: {...}) => any }` block.
    Anything unparseable is skipped rather than guessed at.
    """
    if not text:
        return []
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()

    for block in PROMPT_TOOLS_TAG_RE.finditer(text):
        for raw in re.finditer(r"\{.*?\}(?=\s*(?:\{|$))", block.group("body"), re.DOTALL):
            parsed = lenient_json_object(raw.group(0))
            if not parsed:
                continue
            fn = parsed.get("function") if isinstance(parsed.get("function"), dict) else parsed
            name = fn.get("name")
            if not isinstance(name, str) or name in seen:
                continue
            seen.add(name)
            specs.append({"type": "function", "function": {
                "name": name,
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            }})

    for match in PROMPT_TOOLS_TS_RE.finditer(text):
        name = match.group("name")
        if name in seen:
            continue
        properties: dict[str, Any] = {}
        required: list[str] = []
        for field in _TS_FIELD_RE.finditer(match.group("params")):
            key = field.group("key")
            properties[key] = _ts_type_to_schema(field.group("type"))
            if not field.group("optional"):
                required.append(key)
        seen.add(name)
        specs.append({"type": "function", "function": {
            "name": name,
            "description": "",
            "parameters": {"type": "object", "properties": properties, "required": required},
        }})

    return specs


def promote_prompt_tools(body: dict[str, Any]) -> list[str]:
    """If the request declares tools only in prompt text, copy them into `tools`.

    This fixes the cause of tool markup leaking into `content`: llama.cpp only builds
    a tool grammar and installs a tool parser when the `tools` field is present.
    Measured with three model families — with tools only in the prompt, 0/6 native
    calls; with the field present, 6/6. Sending tools twice (field and prose) is
    harmless: also 6/6.

    Returns the names promoted (empty list when nothing was done).
    """
    if body.get("tools"):
        return []
    text_parts = [
        extract_content(message.get("content"))
        for message in body.get("messages", []) or []
        if message.get("role") in ("system", "developer")
    ]
    specs = parse_prompt_tool_specs("\n".join(part for part in text_parts if part))
    if not specs:
        return []
    body["tools"] = specs
    return [spec["function"]["name"] for spec in specs]


# --------------------------------------------------------------------------
# A tool call truncated by max_tokens must never reach the conversation history
# --------------------------------------------------------------------------

TRUNCATED_TOOL_CALL_RETRY_PROMPT = (
    "Your previous tool call was cut off by the token limit, so its arguments were "
    "not valid JSON and it was discarded. Issue the same call again with compact "
    "arguments: keep every value short, and do not restate file contents or command "
    "output inside an argument."
)


def truncated_tool_call_names(payload: Any, *, finish_reason: str | None) -> list[str]:
    """Names of tool calls whose `arguments` is not parseable JSON.

    llama.cpp renders the whole message history through the chat template on every
    request, so an unparseable `arguments` string sent back in a later request makes
    the server answer `500 Failed to parse tool call arguments as JSON` — which kills
    the session permanently, not just the one turn. Observed with a submit_findings
    summary truncated at max_tokens=1400.
    """
    if not isinstance(payload, dict):
        return []
    broken: list[str] = []
    for choice in payload.get("choices") or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        for call in (message or {}).get("tool_calls") or []:
            fn = call.get("function") or {}
            raw = fn.get("arguments")
            if raw in (None, ""):
                continue
            try:
                json.loads(raw)
            except (json.JSONDecodeError, TypeError, ValueError):
                broken.append(fn.get("name") or "?")
    return broken


def build_retry_body_for_truncated_tool_call(
    body: dict[str, Any], *, names: list[str]
) -> dict[str, Any]:
    retry_body = copy.deepcopy(body)
    retry_body["stream"] = False
    called = ", ".join(names) or "the tool"
    retry_messages = list(retry_body.get("messages", []) or [])
    retry_messages.append({
        "role": "user",
        "content": f"[{called}] " + TRUNCATED_TOOL_CALL_RETRY_PROMPT,
    })
    retry_body["messages"] = retry_messages
    return retry_body


def strip_broken_tool_calls(payload: Any) -> Any:
    """Last resort: drop unparseable tool_calls so the payload cannot poison history."""
    if not isinstance(payload, dict):
        return payload
    for choice in payload.get("choices") or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not message:
            continue
        keep = []
        for call in message.get("tool_calls") or []:
            raw = (call.get("function") or {}).get("arguments")
            try:
                json.loads(raw) if raw not in (None, "") else None
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            keep.append(call)
        if keep:
            message["tool_calls"] = keep
        else:
            message.pop("tool_calls", None)
            if choice.get("finish_reason") == "tool_calls":
                choice["finish_reason"] = "length"
    return payload


def build_problem_summary(
    meta: RequestMeta,
    finish_reason: str | None,
    tool_calls_count: int,
    content_text: str,
) -> str:
    problem = ""
    if meta.last_role == "tool" and not meta.injection_skipped and finish_reason == "stop":
        problem += "  *** PROBLEM: finish_reason=stop after tool result — upstream may have abandoned tool calling.\n"
    if meta.last_role == "tool" and not meta.injection_skipped and tool_calls_count == 0:
        problem += "  *** PROBLEM: 0 tool_calls after tool result — client may terminate early.\n"
    if detect_xmlish_fake_tool_call(content_text, tool_calls_count=tool_calls_count):
        problem += "  *** PROBLEM: fake XML-ish tool call markup detected in assistant text with no structured tool_calls.\n"
    if detect_tool_intent_without_call(
        content_text,
        tool_calls_count=tool_calls_count,
        tools_available=meta.tools_count > 0,
        finish_reason=finish_reason,
    ):
        problem += "  *** PROBLEM: shell command written as text/markdown code fence with no structured tool_calls.\n"
    if meta.last_role == "tool" and detect_assistant_text_loop(content_text, tool_calls_count=tool_calls_count):
        problem += "  *** PROBLEM: assistant text loop detected after tool result — repeated narration without structured tool_calls.\n"
    if finish_reason == "length":
        problem += "  *** WARNING: response truncated due to max_tokens.\n"
    return problem


class DailyLogger:
    def __init__(self, state: ProxyState):
        self.state = state
        self.state.settings.log_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, suffix: str) -> Path:
        date_prefix = datetime.now().strftime("%Y-%m-%d")
        return self.state.settings.log_dir / f"{date_prefix}.{suffix}"

    def human(self, text: str) -> None:
        with self.state.log_lock:
            with self._path("log").open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")

    def jsonl(self, record: dict[str, Any]) -> None:
        with self.state.log_lock:
            with self._path("jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")



def log_request(log_writer: DailyLogger, request_id: int, meta: RequestMeta, messages_count: int) -> None:
    ts = utc_now()
    inject_note = str(meta.tool_choice_effective)
    if meta.injected:
        inject_note = f"{meta.tool_choice_original} -> injected: {meta.tool_choice_effective}"
    elif meta.injection_skipped:
        inject_note = f"{meta.tool_choice_original} -> skipped ({meta.loop_reason})"

    summary = (
        f"\n[{ts}] REQUEST #{request_id}\n"
        f"  messages: {messages_count}, last_role={meta.last_role}, preview=\"{meta.last_content_preview}\"\n"
        f"  tools: {meta.tools_count}, mode={meta.mode}, stream={meta.stream}\n"
        f"  tool_choice: {inject_note}\n"
        f"  max_tokens: {meta.max_tokens_effective}\n"
    )
    if meta.consecutive_similar:
        summary += f"  consecutive_similar_tool_results: {meta.consecutive_similar}\n"

    logger.warning(summary.rstrip())
    log_writer.human(summary.rstrip())
    payload = asdict(meta)
    payload.update({"type": "request", "id": request_id, "timestamp": ts, "messages_count": messages_count})
    log_writer.jsonl(payload)



def log_response(
    log_writer: DailyLogger,
    request_id: int,
    meta: RequestMeta,
    *,
    streamed: bool,
    finish_reason: str | None,
    tool_calls_count: int,
    content_text: str,
    duration_ms: int,
    status_code: int,
    redact: bool,
    xmlish_retry_attempted: bool = False,
    xmlish_retry_recovered: bool = False,
    assistant_loop_retry_attempted: bool = False,
    assistant_loop_retry_recovered: bool = False,
    tool_intent_retry_attempted: bool = False,
    tool_intent_retry_recovered: bool = False,
    salvaged: bool = False,
    stall_retry_attempted: bool = False,
    stall_retry_recovered: bool = False,
    initial_finish_reason: str | None = None,
    initial_tool_calls_count: int | None = None,
    initial_content_text: str = "",
) -> None:
    ts = utc_now()
    problem = build_problem_summary(meta, finish_reason, tool_calls_count, content_text)
    initial_xmlish_detected = detect_xmlish_fake_tool_call(
        initial_content_text,
        tool_calls_count=initial_tool_calls_count or 0,
    )
    summary = (
        f"[{ts}] RESPONSE #{request_id}{' (stream)' if streamed else ''}\n"
        f"  upstream_status: {status_code}\n"
        f"  finish_reason: {finish_reason}\n"
        f"  tool_calls: {tool_calls_count}\n"
        f"  content_preview: \"{preview(content_text, length=160, redact=redact)}\"\n"
        f"  duration_ms: {duration_ms}\n"
        f"{problem}"
    ).rstrip()
    if xmlish_retry_attempted:
        summary += (
            f"\n  xmlish_retry_attempted: true"
            f"\n  xmlish_retry_recovered: {'true' if xmlish_retry_recovered else 'false'}"
            f"\n  initial_finish_reason: {initial_finish_reason}"
            f"\n  initial_tool_calls: {initial_tool_calls_count}"
            f"\n  initial_content_preview: \"{preview(initial_content_text, length=160, redact=redact)}\""
        )
    if assistant_loop_retry_attempted:
        summary += (
            f"\n  assistant_loop_retry_attempted: true"
            f"\n  assistant_loop_retry_recovered: {'true' if assistant_loop_retry_recovered else 'false'}"
        )
    if tool_intent_retry_attempted:
        summary += (
            f"\n  tool_intent_retry_attempted: true"
            f"\n  tool_intent_retry_recovered: {'true' if tool_intent_retry_recovered else 'false'}"
        )
    if stall_retry_attempted:
        summary += (
            f"\n  stall_retry_attempted: true"
            f"\n  stall_retry_recovered: {'true' if stall_retry_recovered else 'false'}"
        )
    logger.warning(summary)
    log_writer.human(summary)
    log_writer.jsonl(
        {
            "type": "response_stream" if streamed else "response",
            "id": request_id,
            "timestamp": ts,
            "upstream_status": status_code,
            "finish_reason": finish_reason,
            "tool_calls_count": tool_calls_count,
            "content_preview": preview(
                content_text if content_text.lstrip()[:1] not in ("{", "[")
                else (extract_reasoning_text(content_text) or content_text),
                length=160, redact=redact,
            ),
            "duration_ms": duration_ms,
            "truncated": finish_reason == "length",
            "problem": bool(problem),
            "problem_text": problem.strip(),
            "xmlish_detected": detect_xmlish_fake_tool_call(content_text, tool_calls_count=tool_calls_count),
            "xmlish_retry_attempted": xmlish_retry_attempted,
            "xmlish_retry_recovered": xmlish_retry_recovered,
            "assistant_loop_detected": detect_assistant_text_loop(content_text, tool_calls_count=tool_calls_count),
            "assistant_loop_retry_attempted": assistant_loop_retry_attempted,
            "assistant_loop_retry_recovered": assistant_loop_retry_recovered,
            "tool_intent_retry_attempted": tool_intent_retry_attempted,
            "tool_intent_retry_recovered": tool_intent_retry_recovered,
            "salvaged": salvaged,
            "stall_retry_attempted": stall_retry_attempted,
            "stall_retry_recovered": stall_retry_recovered,
            "initial_finish_reason": initial_finish_reason,
            "initial_tool_calls_count": initial_tool_calls_count,
            "initial_xmlish_detected": initial_xmlish_detected,
            "initial_content_preview": preview(initial_content_text, length=160, redact=redact) if xmlish_retry_attempted else "",
        }
    )



def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    state = ProxyState(settings=settings, request_ids=itertools.count(1), log_lock=Lock())
    log_writer = DailyLogger(state)
    app = FastAPI(title="antiloop-proxy")
    app.state.proxy_state = state

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "upstream": settings.upstream,
            "mode": settings.mode,
            "redact_logs": settings.redact_logs,
        }

    @app.get("/configz")
    async def configz() -> dict[str, Any]:
        payload = asdict(settings)
        payload["log_dir"] = str(settings.log_dir)
        return payload

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def proxy_chat(request: Request):
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc

        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        request_id = next(state.request_ids)
        body, meta = apply_request_policy(body, settings)
        log_request(log_writer, request_id, meta, len(body.get("messages", []) or []))
        started = time.monotonic()
        timeout = httpx.Timeout(settings.request_timeout)

        guard_stall = settings.guard_stall_when_tools and meta.tools_count > 0
        if body.get("stream", False) and meta.tools_count > 0 and (meta.last_role == "tool" or guard_stall):
            async with httpx.AsyncClient(timeout=timeout) as client:
                request_body = copy.deepcopy(body)
                request_body["stream"] = False
                resp, stall_retry_attempted, stall_retry_recovered = await request_with_post_tool_stall_recovery(
                    client=client,
                    upstream=settings.upstream,
                    body=request_body,
                    last_role=meta.last_role,
                    tools_count=meta.tools_count,
                    settings=settings,
                )
                finish_reason, tool_calls_count, content_text, payload = extract_completion_details(resp)
                initial_finish_reason = finish_reason
                initial_tool_calls_count = tool_calls_count
                initial_content_text = content_text
                (
                    retry_resp,
                    finish_reason,
                    tool_calls_count,
                    content_text,
                    payload,
                    xmlish_retry_attempted,
                    xmlish_retry_recovered,
                    assistant_loop_retry_attempted,
                    assistant_loop_retry_recovered,
                    tool_intent_retry_attempted,
                    tool_intent_retry_recovered,
                    salvaged,
                    payload_modified,
                ) = await maybe_retry_problematic_completion(
                    client=client,
                    upstream=settings.upstream,
                    body=request_body,
                    last_role=meta.last_role,
                    finish_reason=finish_reason,
                    tool_calls_count=tool_calls_count,
                    content_text=content_text,
                    payload=payload,
                    tools_count=meta.tools_count,
                    force_tool_choice=settings.force_tool_choice_when_tool_last,
                    salvage_tool_markup=settings.salvage_tool_markup and settings.mode != "observe",
                    guard_truncated_tool_call=settings.guard_truncated_tool_call,
                    tools=body.get("tools"),
                )
                if retry_resp is not None:
                    resp = retry_resp

            duration_ms = int((time.monotonic() - started) * 1000)
            log_response(
                log_writer,
                request_id,
                meta,
                streamed=True,
                finish_reason=finish_reason,
                tool_calls_count=tool_calls_count,
                content_text=content_text,
                duration_ms=duration_ms,
                status_code=resp.status_code,
                redact=settings.redact_logs,
                xmlish_retry_attempted=xmlish_retry_attempted,
                xmlish_retry_recovered=xmlish_retry_recovered,
                assistant_loop_retry_attempted=assistant_loop_retry_attempted,
                assistant_loop_retry_recovered=assistant_loop_retry_recovered,
                tool_intent_retry_attempted=tool_intent_retry_attempted,
                tool_intent_retry_recovered=tool_intent_retry_recovered,
                salvaged=salvaged,
                stall_retry_attempted=stall_retry_attempted,
                stall_retry_recovered=stall_retry_recovered,
                initial_finish_reason=initial_finish_reason,
                initial_tool_calls_count=initial_tool_calls_count,
                initial_content_text=initial_content_text,
            )
            payload = payload or {"choices": [{"finish_reason": finish_reason, "message": {"content": content_text}}]}
            return Response(
                content=completion_payload_to_sse(payload),
                status_code=resp.status_code,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        if body.get("stream", False):
            client = httpx.AsyncClient(timeout=timeout)
            req = client.build_request("POST", f"{settings.upstream}/v1/chat/completions", json=body)
            resp = await client.send(req, stream=True)
            if resp.status_code >= 400:
                raw = await resp.aread()
                await resp.aclose()
                await client.aclose()
                duration_ms = int((time.monotonic() - started) * 1000)
                log_response(
                    log_writer,
                    request_id,
                    meta,
                    streamed=False,
                    finish_reason="error",
                    tool_calls_count=0,
                    content_text=raw.decode("utf-8", errors="replace"),
                    duration_ms=duration_ms,
                    status_code=resp.status_code,
                    redact=settings.redact_logs,
                )
                return Response(
                    content=raw,
                    status_code=resp.status_code,
                    headers=sanitize_headers(resp.headers),
                    media_type=resp.headers.get("content-type"),
                )

            async def iterator():
                finish_reason = None
                tool_calls_seen = 0
                content_parts: list[str] = []
                try:
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        yield line + "\n\n"
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                data = json.loads(line[6:])
                            except json.JSONDecodeError:
                                continue
                            choice = (data.get("choices") or [{}])[0]
                            delta = choice.get("delta", {})
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                            for tool_call in delta.get("tool_calls", []):
                                if tool_call.get("id"):
                                    tool_calls_seen += 1
                            if delta.get("content"):
                                content_parts.append(str(delta["content"]))
                finally:
                    duration_ms = int((time.monotonic() - started) * 1000)
                    log_response(
                        log_writer,
                        request_id,
                        meta,
                        streamed=True,
                        finish_reason=finish_reason,
                        tool_calls_count=tool_calls_seen,
                        content_text="".join(content_parts),
                        duration_ms=duration_ms,
                        status_code=resp.status_code,
                        redact=settings.redact_logs,
                    )
                    await resp.aclose()
                    await client.aclose()

            return StreamingResponse(
                iterator(),
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "text/event-stream"),
                headers={
                    **sanitize_headers(resp.headers),
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp, stall_retry_attempted, stall_retry_recovered = await request_with_post_tool_stall_recovery(
                client=client,
                upstream=settings.upstream,
                body=body,
                last_role=meta.last_role,
                tools_count=meta.tools_count,
                settings=settings,
            )

            finish_reason, tool_calls_count, content_text, payload = extract_completion_details(resp)
            initial_finish_reason = finish_reason
            initial_tool_calls_count = tool_calls_count
            initial_content_text = content_text
            (
                retry_resp,
                finish_reason,
                tool_calls_count,
                content_text,
                payload,
                xmlish_retry_attempted,
                xmlish_retry_recovered,
                assistant_loop_retry_attempted,
                assistant_loop_retry_recovered,
                tool_intent_retry_attempted,
                tool_intent_retry_recovered,
                salvaged,
                payload_modified,
            ) = await maybe_retry_problematic_completion(
                client=client,
                upstream=settings.upstream,
                body=body,
                last_role=meta.last_role,
                finish_reason=finish_reason,
                tool_calls_count=tool_calls_count,
                content_text=content_text,
                payload=payload,
                tools_count=meta.tools_count,
                force_tool_choice=settings.force_tool_choice_when_tool_last,
                salvage_tool_markup=settings.salvage_tool_markup and settings.mode != "observe",
                guard_truncated_tool_call=settings.guard_truncated_tool_call,
                tools=body.get("tools"),
            )
            if retry_resp is not None:
                resp = retry_resp

        duration_ms = int((time.monotonic() - started) * 1000)

        log_response(
            log_writer,
            request_id,
            meta,
            streamed=False,
            finish_reason=finish_reason,
            tool_calls_count=tool_calls_count,
            content_text=content_text,
            duration_ms=duration_ms,
            status_code=resp.status_code,
            redact=settings.redact_logs,
            xmlish_retry_attempted=xmlish_retry_attempted,
            xmlish_retry_recovered=xmlish_retry_recovered,
            assistant_loop_retry_attempted=assistant_loop_retry_attempted,
            assistant_loop_retry_recovered=assistant_loop_retry_recovered,
            tool_intent_retry_attempted=tool_intent_retry_attempted,
            tool_intent_retry_recovered=tool_intent_retry_recovered,
            salvaged=salvaged,
            stall_retry_attempted=stall_retry_attempted,
            stall_retry_recovered=stall_retry_recovered,
            initial_finish_reason=initial_finish_reason,
            initial_tool_calls_count=initial_tool_calls_count,
            initial_content_text=initial_content_text,
        )
        if payload_modified and payload is not None:
            # A repair rewrote the payload in place; returning resp.content here would
            # hand the client the original broken body and silently undo the fix.
            return Response(
                content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                status_code=resp.status_code,
                media_type="application/json",
            )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=sanitize_headers(resp.headers),
            media_type=resp.headers.get("content-type", "application/json"),
        )

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
    async def passthrough(request: Request, path: str):
        async with httpx.AsyncClient(timeout=settings.passthrough_timeout) as client:
            url = f"{settings.upstream}/{path.lstrip('/')}"
            resp = await client.request(
                method=request.method,
                url=url,
                params=dict(request.query_params),
                headers=sanitize_headers(dict(request.headers)),
                content=await request.body(),
            )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=sanitize_headers(resp.headers),
            media_type=resp.headers.get("content-type"),
        )

    @app.exception_handler(httpx.HTTPError)
    async def httpx_error_handler(_: Request, exc: httpx.HTTPError):
        return JSONResponse(
            status_code=502,
            content={"error": "upstream_request_failed", "detail": str(exc)},
        )

    return app


app = create_app()
