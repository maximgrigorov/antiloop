from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from antiloop_proxy.app import (
    Settings,
    apply_request_policy,
    build_problem_summary,
    build_retry_body_for_tool_intent,
    completion_payload_to_sse,
    create_app,
    detect_assistant_text_loop,
    detect_tool_intent_without_call,
    detect_tool_call_cycle,
    detect_xmlish_fake_tool_call,
    extract_reasoning_text,
    tool_call_signature,
    evaluate_loop,
    lenient_json_object,
    parse_prompt_tool_specs,
    preview,
    promote_prompt_tools,
    salvage_tool_calls_from_content,
    strip_broken_tool_calls,
    truncated_tool_call_names,
)


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200, headers: dict | None = None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {"content-type": "application/json"}
        self.content = json.dumps(payload).encode("utf-8")
        self.text = self.content.decode("utf-8")

    def json(self):
        return self._payload


class FakeAsyncClient:
    last_request: dict | None = None
    requests: list[dict] = []
    responses: list[object] = []

    def __init__(self, *args, **kwargs):
        self.timeout = kwargs.get("timeout")

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    @classmethod
    def reset(cls):
        cls.last_request = None
        cls.requests = []
        cls.responses = []

    async def post(self, url: str, json: dict, **kwargs):
        request = {"url": url, "json": json, "kwargs": kwargs}
        FakeAsyncClient.last_request = request
        FakeAsyncClient.requests.append(request)
        if FakeAsyncClient.responses:
            response = FakeAsyncClient.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "ok",
                            "tool_calls": [{"id": "call-1", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
        )

    async def request(self, method: str, url: str, params=None, headers=None, content=None):
        FakeAsyncClient.last_request = {
            "method": method,
            "url": url,
            "params": params,
            "headers": headers,
            "content": content,
        }
        return FakeResponse({"ok": True})



def base_body() -> dict:
    return {
        "model": "local-model",
        "messages": [
            {"role": "assistant", "content": "running tool"},
            {"role": "tool", "content": "connection refused to postgres-primary"},
        ],
        "tools": [{"type": "function", "function": {"name": "grep_logs", "parameters": {}}}],
    }



def test_observe_mode_does_not_mutate_tool_choice():
    body, meta = apply_request_policy(base_body(), Settings(mode="observe", log_dir=Path("/tmp/antiloop-test")))
    assert "tool_choice" not in body
    assert meta.injected is False
    assert meta.mode == "observe"



def test_balanced_mode_injects_required_after_tool_result():
    body, meta = apply_request_policy(base_body(), Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test")))
    assert body["tool_choice"] == "required"
    assert meta.injected is True
    assert meta.tool_choice_original is None
    assert meta.tool_choice_effective == "required"



def test_strict_mode_overrides_explicit_tool_choice():
    request = base_body()
    request["tool_choice"] = "none"
    body, meta = apply_request_policy(request, Settings(mode="strict", log_dir=Path("/tmp/antiloop-test")))
    assert body["tool_choice"] == "required"
    assert meta.tool_choice_original == "none"
    assert meta.injected is True



def test_loop_detection_skips_injection_when_results_repeat():
    request = {
        "model": "local-model",
        "messages": [
            {"role": "assistant", "content": "run"},
            {"role": "tool", "content": "connection refused postgres-primary"},
            {"role": "assistant", "content": "retry"},
            {"role": "tool", "content": "connection refused postgres-primary"},
            {"role": "assistant", "content": "retry"},
            {"role": "tool", "content": "connection refused postgres-primary"},
        ],
        "tools": [{"type": "function", "function": {"name": "grep_logs", "parameters": {}}}],
    }
    body, meta = apply_request_policy(request, Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test")))
    assert "tool_choice" not in body
    assert meta.injection_skipped is True
    assert meta.loop_detected is True



def test_preview_redacts_sensitive_values():
    text = "Authorization: Bearer super-secret-token password=abc123"
    rendered = preview(text, length=200, redact=True)
    assert "super-secret-token" not in rendered
    assert "abc123" not in rendered
    assert "<redacted>" in rendered



def test_detect_xmlish_fake_tool_call_matches_fake_markup_without_structured_tool_calls():
    content = """Запускаю команду:\n<tool_call>\n<function=terminal>\n<parameter=command>oci --help 2>&1</parameter>\n</function>\n</tool_call>"""
    assert detect_xmlish_fake_tool_call(content, tool_calls_count=0) is True



def test_detect_assistant_text_loop_matches_repeated_intent_block_without_tool_calls():
    content = """Текущая директория: /home/hermes.

Что делаем дальше?

Извини за путаницу. Я забыл, что должен использовать только простой текст без markdown.

Текущая директория: /home/hermes.

Что делаем дальше?

Извини за путаницу. Я забыл, что должен использовать только простой текст без markdown.

Текущая директория: /home/hermes.

Что делаем дальше?

Извини за путаницу. Я забыл, что должен использовать только простой текст без markdown.
"""
    assert detect_assistant_text_loop(content, tool_calls_count=0) is True



def test_detect_assistant_text_loop_ignores_single_concise_answer():
    content = "Текущая директория: /home/hermes."
    assert detect_assistant_text_loop(content, tool_calls_count=0) is False



def test_build_problem_summary_flags_xmlish_fake_tool_call_text():
    meta = apply_request_policy(base_body(), Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test")))[1]
    problem = build_problem_summary(
        meta,
        finish_reason="stop",
        tool_calls_count=0,
        content_text="<tool_call><function=terminal><parameter=command>whoami</parameter></function></tool_call>",
    )
    assert "fake XML-ish tool call" in problem



def test_evaluate_loop_ignores_common_noise_tokens():
    settings = Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test"))
    result = evaluate_loop(
        [
            {"role": "tool", "content": "error warning failed stdout"},
            {"role": "tool", "content": "error warning failed stderr"},
            {"role": "tool", "content": "error failed stdout stderr"},
        ],
        settings,
    )
    assert result.detected is False



def test_app_health_and_config_endpoints(tmp_path: Path):
    app = create_app(Settings(log_dir=tmp_path, mode="strict", upstream="http://upstream:8080"))
    client = TestClient(app)
    assert client.get("/healthz").json()["mode"] == "strict"
    assert client.get("/configz").json()["upstream"] == "http://upstream:8080"



def test_non_stream_chat_completion_retries_once_after_xmlish_fake_tool_call(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "<tool_call><function=terminal><parameter=command>oci --help 2>&1</parameter></function></tool_call>",
                        },
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
        ),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "ok",
                            "tool_calls": [{"id": "call-2", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 43},
            }
        ),
    ]
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    response = client.post("/v1/chat/completions", json=base_body())

    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert len(FakeAsyncClient.requests) == 2
    retry_messages = FakeAsyncClient.requests[1]["json"]["messages"]
    assert retry_messages[-2]["role"] == "assistant"
    assert "<tool_call>" in retry_messages[-2]["content"]
    assert retry_messages[-1]["role"] == "user"
    assert "Continue" in retry_messages[-1]["content"]
    assert "Do not emit XML-like" in retry_messages[-1]["content"]

    jsonl_files = list(tmp_path.glob("*.jsonl"))
    assert len(jsonl_files) == 1
    records = [json.loads(line) for line in jsonl_files[0].read_text().splitlines() if line.strip()]
    response_record = records[-1]
    assert response_record["xmlish_retry_attempted"] is True
    assert response_record["xmlish_retry_recovered"] is True
    assert response_record["initial_finish_reason"] == "stop"
    assert response_record["initial_tool_calls_count"] == 0
    assert response_record["initial_xmlish_detected"] is True
    assert "<tool_call>" in response_record["initial_content_preview"]



def test_non_stream_chat_completion_retries_once_after_assistant_text_loop(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "Текущая директория: /home/hermes.\n\nЧто делаем дальше?\n\nТекущая директория: /home/hermes.\n\nЧто делаем дальше?\n\nТекущая директория: /home/hermes.\n\nЧто делаем дальше?",
                        },
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
        ),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "call-2", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 43},
            }
        ),
    ]
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    response = client.post("/v1/chat/completions", json=base_body())

    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert len(FakeAsyncClient.requests) == 2
    retry_messages = FakeAsyncClient.requests[1]["json"]["messages"]
    assert retry_messages[-2]["role"] == "assistant"
    assert "Текущая директория" in retry_messages[-2]["content"]
    assert retry_messages[-1]["role"] == "user"
    assert "looping after a tool result" in retry_messages[-1]["content"]



def test_stream_chat_completion_after_tool_result_buffers_and_retries_assistant_loop(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "Текущая директория: /home/hermes.\n\nЧто делаем дальше?\n\nТекущая директория: /home/hermes.\n\nЧто делаем дальше?\n\nТекущая директория: /home/hermes.\n\nЧто делаем дальше?",
                        },
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
        ),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "call-2", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 43},
            }
        ),
    ]
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    payload = base_body()
    payload["stream"] = True
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert len(FakeAsyncClient.requests) == 2
    assert "tool_calls" in response.text
    assert "call-2" in response.text



def test_non_stream_chat_completion_retries_after_post_tool_timeout(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        httpx.ReadTimeout("timed out after tool result"),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "call-stall", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 44},
            }
        ),
    ]
    app = create_app(
        Settings(
            log_dir=tmp_path,
            mode="balanced",
            upstream="http://upstream:8080",
            post_tool_timeout=7,
            post_tool_retry_timeout=11,
        )
    )
    client = TestClient(app)

    response = client.post("/v1/chat/completions", json=base_body())

    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert len(FakeAsyncClient.requests) == 2
    retry_messages = FakeAsyncClient.requests[1]["json"]["messages"]
    assert retry_messages[-1]["role"] == "user"
    assert "stalled or took too long" in retry_messages[-1]["content"]

    jsonl_files = list(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in jsonl_files[0].read_text().splitlines() if line.strip()]
    response_record = records[-1]
    assert response_record["stall_retry_attempted"] is True
    assert response_record["stall_retry_recovered"] is True



def test_stream_chat_completion_retries_after_post_tool_timeout(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        httpx.ReadTimeout("timed out after tool result"),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "call-stall-stream", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 45},
            }
        ),
    ]
    app = create_app(
        Settings(
            log_dir=tmp_path,
            mode="balanced",
            upstream="http://upstream:8080",
            post_tool_timeout=5,
            post_tool_retry_timeout=9,
        )
    )
    client = TestClient(app)

    payload = base_body()
    payload["stream"] = True
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert len(FakeAsyncClient.requests) == 2
    assert "call-stall-stream" in response.text



def test_non_stream_chat_completion_forwards_with_policy(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    response = client.post("/v1/chat/completions", json=base_body())
    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert FakeAsyncClient.last_request["url"] == "http://upstream:8080/v1/chat/completions"
    assert FakeAsyncClient.last_request["json"]["tool_choice"] == "required"
    assert FakeAsyncClient.last_request["json"]["max_tokens"] == 32768



def test_passthrough_endpoint_forwards_requests(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert FakeAsyncClient.last_request["url"] == "http://upstream:8080/v1/models"



def user_turn_body_with_tools() -> dict:
    return {
        "model": "local-model",
        "messages": [{"role": "user", "content": "find the failing build"}],
        "tools": [{"type": "function", "function": {"name": "grep_logs", "parameters": {}}}],
    }


def test_enable_thinking_injects_chat_template_kwargs():
    # on -> inject True (preserving any other kwargs the client sent)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"foo": 1}}
    out, _ = apply_request_policy(body, Settings(mode="observe", log_dir=Path("/tmp/antiloop-test"), enable_thinking=True))
    assert out["chat_template_kwargs"] == {"foo": 1, "enable_thinking": True}
    # off -> inject False even if absent
    body2 = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out2, _ = apply_request_policy(body2, Settings(mode="observe", log_dir=Path("/tmp/antiloop-test"), enable_thinking=False))
    assert out2["chat_template_kwargs"]["enable_thinking"] is False
    # None (default) -> leave untouched
    body3 = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out3, _ = apply_request_policy(body3, Settings(mode="observe", log_dir=Path("/tmp/antiloop-test")))
    assert "chat_template_kwargs" not in out3


def test_detect_tool_intent_without_call_matches_shell_fence_without_tool_calls():
    content = "Sure, I'll check the files.\n\n```bash\nls -la\n```\n\nThen I'll continue."
    assert detect_tool_intent_without_call(
        content, tool_calls_count=0, tools_available=True, finish_reason="stop"
    ) is True
    # guard rails: must NOT fire otherwise
    assert detect_tool_intent_without_call(
        content, tool_calls_count=1, tools_available=True, finish_reason="stop"
    ) is False
    assert detect_tool_intent_without_call(
        content, tool_calls_count=0, tools_available=False, finish_reason="stop"
    ) is False
    assert detect_tool_intent_without_call(
        content, tool_calls_count=0, tools_available=True, finish_reason="length"
    ) is False
    assert detect_tool_intent_without_call(
        "All done, the build failed at step X.", tool_calls_count=0, tools_available=True, finish_reason="stop"
    ) is False
    assert detect_tool_intent_without_call(
        "Example:\n```python\nprint(1)\n```", tool_calls_count=0, tools_available=True, finish_reason="stop"
    ) is False


def test_detect_tool_intent_without_call_matches_trailing_action_intent_prose():
    # No code fence — the turn just ENDS by announcing the next action and stops.
    ru = "Не нашёл сборку через API.\n\nСначала посмотрю содержимое текущей директории."
    en = "The REST API returned nothing useful.\n\nLet me check the current directory."
    assert detect_tool_intent_without_call(ru, tool_calls_count=0, tools_available=True, finish_reason="stop") is True
    assert detect_tool_intent_without_call(en, tool_calls_count=0, tools_available=True, finish_reason="stop") is True
    # genuine final answers must NOT match (past tense / user-facing conclusion / sign-off)
    assert detect_tool_intent_without_call(
        "Готово. Я проверил логи — падение на шаге ansible (exit code 2).",
        tool_calls_count=0, tools_available=True, finish_reason="stop",
    ) is False
    assert detect_tool_intent_without_call(
        "Done. I've listed the files and found the bug. Let me know if you need more.",
        tool_calls_count=0, tools_available=True, finish_reason="stop",
    ) is False


def test_build_retry_body_for_tool_intent_forces_required_tool_choice():
    body = {
        "model": "m",
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "terminal"}}],
        "messages": [{"role": "user", "content": "do it"}],
    }
    # default: nudge-only, does NOT force tool_choice (forcing required makes some
    # models, e.g. Gemma 4 on llama.cpp b9664, run away and never terminate).
    retry = build_retry_body_for_tool_intent(body, "```bash\nls\n```")
    assert retry["stream"] is False
    assert "tool_choice" not in retry
    assert retry["messages"][-2]["role"] == "assistant"
    assert retry["messages"][-1]["role"] == "user"
    # opt-in forcing when explicitly requested
    forced = build_retry_body_for_tool_intent(body, "```bash\nls\n```", force_tool_choice=True)
    assert forced["tool_choice"] == "required"
    # original body must be untouched
    assert body["stream"] is True
    assert "tool_choice" not in body


def test_completion_payload_to_sse_emits_streaming_chunks_not_raw_completion():
    # Regression: streaming clients (Zed) require chat.completion.chunk + delta, not
    # a raw chat.completion with `message` — the latter makes them drop tool_calls and stop.
    payload = {
        "id": "cmpl-1",
        "created": 123,
        "model": "m",
        "object": "chat.completion",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call-1", "function": {"name": "terminal", "arguments": "{}"}}],
                },
            }
        ],
    }
    sse = completion_payload_to_sse(payload).decode("utf-8")
    events = [
        json.loads(line[len("data:"):].strip())
        for line in sse.splitlines()
        if line.startswith("data:") and "[DONE]" not in line
    ]
    assert events, "expected at least one SSE data event"
    assert all(e["object"] == "chat.completion.chunk" for e in events)
    first_choice = events[0]["choices"][0]
    assert "delta" in first_choice and "message" not in first_choice
    assert first_choice["delta"]["tool_calls"][0]["index"] == 0
    assert first_choice["delta"]["tool_calls"][0]["id"] == "call-1"
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert "data: [DONE]" in sse


def test_route_without_v1_prefix_is_handled_by_smart_handler(monkeypatch, tmp_path: Path):
    # Regression: Zed POSTs to /chat/completions (no /v1); it must hit the smart handler
    # (balanced mode injects tool_choice=required after a tool result), not passthrough.
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    response = client.post("/chat/completions", json=base_body())
    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert FakeAsyncClient.last_request["url"] == "http://upstream:8080/v1/chat/completions"
    assert FakeAsyncClient.last_request["json"]["tool_choice"] == "required"


def test_stream_user_turn_recovers_tool_intent_stall(monkeypatch, tmp_path: Path):
    # Streaming turn whose last message is a USER instruction (not a tool result): the model
    # writes a shell command as a markdown ```bash block with no tool_calls. antiloop must
    # buffer, retry with tool_choice=required, and return a proper chat.completion.chunk SSE.
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        FakeResponse(
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "I'll run:\n\n```bash\nls -la\n```"}}
                ],
                "usage": {"completion_tokens": 20},
            }
        ),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "call-9", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 21},
            }
        ),
    ]
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    payload = user_turn_body_with_tools()
    payload["stream"] = True
    response = client.post("/chat/completions", json=payload)

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert len(FakeAsyncClient.requests) == 2
    assert FakeAsyncClient.requests[1]["json"]["tool_choice"] == "required"
    assert "chat.completion.chunk" in response.text
    assert "call-9" in response.text

    records = [
        json.loads(line)
        for line in list(tmp_path.glob("*.jsonl"))[0].read_text().splitlines()
        if line.strip()
    ]
    response_record = records[-1]
    assert response_record["tool_intent_retry_attempted"] is True
    assert response_record["tool_intent_retry_recovered"] is True


def test_stream_tool_last_recovers_trailing_intent_prose_without_forcing_required(monkeypatch, tmp_path: Path):
    # Reproduces the real seq-39 stall: after a tool result the model closes its turn with a
    # plain "Let me check ..." sentence (no code fence, no tool_calls) and stops. antiloop must
    # detect it and nudge — and, with force disabled (Gemma-safe), NOT set tool_choice=required.
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "The REST API returned empty lists and a 404.\n\nLet me check the current directory.",
                        },
                    }
                ],
                "usage": {"completion_tokens": 30},
            }
        ),
        FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "call-7", "function": {"name": "grep_logs", "arguments": "{}"}}],
                        },
                    }
                ],
                "usage": {"completion_tokens": 12},
            }
        ),
    ]
    settings = Settings(
        log_dir=tmp_path,
        mode="balanced",
        upstream="http://upstream:8080",
        force_tool_choice_when_tool_last=False,  # Gemma-safe
    )
    app = create_app(settings)
    client = TestClient(app)

    payload = base_body()  # last_role == "tool"
    payload["stream"] = True
    response = client.post("/chat/completions", json=payload)

    assert response.status_code == 200
    assert len(FakeAsyncClient.requests) == 2
    # nudge-only recovery: must NOT force tool_choice=required (would run away on Gemma)
    assert "tool_choice" not in FakeAsyncClient.requests[1]["json"]
    assert "call-7" in response.text
    assert "chat.completion.chunk" in response.text

    records = [
        json.loads(line)
        for line in list(tmp_path.glob("*.jsonl"))[0].read_text().splitlines()
        if line.strip()
    ]
    assert records[-1]["tool_intent_retry_attempted"] is True
    assert records[-1]["tool_intent_retry_recovered"] is True


# ---------------------------------------------------------------------------
# Tool-call repair.
#
# The markup fixtures below are VERBATIM captures from llama.cpp b10276, taken with
# the tools declared only in the system prompt (no `tools` field). Using invented
# strings here would test the regexes against my imagination instead of against what
# the models actually emit, so every fixture is a real observed response.
# ---------------------------------------------------------------------------

GEMMA_LEAK = '<|tool_call>call:functions.system_metrics({metric: "gpu"})<tool_call|>'
GLM_LEAK_SLASH = (
    "I'll check the GPU memory usage on this host for you."
    '<tool_call>functions/system_metrics({metric: "gpu"})'
)
GLM_LEAK_KWARGS = 'function system_metrics(metric="gpu")'
GLM_LEAK_NARRATED = (
    'tool_calls parameter (for reference):\n'
    '[{"name": "system_metrics", "arguments": "{\\"metric\\": \\"gpu\\"}"}]\n\n'
    "Let me get the GPU memory usage for you."
)
GLM_NATIVE_ARGKEY = (
    "<tool_call>system_metrics<arg_key>metric</arg_key><arg_value>gpu</arg_value></tool_call>"
)
QWEN_NATIVE_JSON = (
    '<tool_call>{"name": "system_metrics", "arguments": {"metric": "gpu"}}</tool_call>'
)

METRIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "system_metrics",
            "description": "Get one host metric.",
            "parameters": {
                "type": "object",
                "properties": {"metric": {"type": "string", "enum": ["gpu", "memory", "disk"]}},
                "required": ["metric"],
            },
        },
    }
]


def _salvaged_args(content: str, tools=METRIC_TOOLS) -> dict:
    calls, _ = salvage_tool_calls_from_content(content, tools=tools)
    assert calls, f"nothing salvaged from: {content!r}"
    assert calls[0]["function"]["name"] == "system_metrics"
    return json.loads(calls[0]["function"]["arguments"])


def test_salvage_recovers_every_observed_markup_shape():
    for fixture in (
        GEMMA_LEAK,
        GLM_LEAK_SLASH,
        GLM_LEAK_KWARGS,
        GLM_LEAK_NARRATED,
        GLM_NATIVE_ARGKEY,
        QWEN_NATIVE_JSON,
    ):
        assert _salvaged_args(fixture) == {"metric": "gpu"}


def test_salvage_strips_the_markup_but_keeps_the_prose():
    calls, cleaned = salvage_tool_calls_from_content(GLM_LEAK_SLASH, tools=METRIC_TOOLS)
    assert calls
    assert "<tool_call>" not in cleaned
    assert "I'll check the GPU memory usage" in cleaned


def test_salvage_refuses_a_name_the_request_never_declared():
    """Salvage must never invent a call. An undeclared name is a hallucination, and
    turning it into a real tool_call would be worse than the stall it repairs."""
    leak = '<|tool_call>call:functions.rm_minus_rf({path: "/"})<tool_call|>'
    calls, cleaned = salvage_tool_calls_from_content(leak, tools=METRIC_TOOLS)
    assert calls is None
    assert cleaned == leak


def test_salvage_refuses_when_the_request_declared_no_tools():
    calls, _ = salvage_tool_calls_from_content(GEMMA_LEAK, tools=[])
    assert calls is None


def test_salvage_ignores_prose_that_merely_mentions_a_tool():
    prose = "I could use system_metrics for this, but the disk numbers are already known."
    calls, _ = salvage_tool_calls_from_content(prose, tools=METRIC_TOOLS)
    assert calls is None


def test_lenient_json_object_accepts_unquoted_keys_and_single_quotes():
    assert lenient_json_object('{metric: "gpu"}') == {"metric": "gpu"}
    assert lenient_json_object("{'metric': 'gpu'}") == {"metric": "gpu"}
    assert lenient_json_object('{"metric": "gpu"}') == {"metric": "gpu"}
    assert lenient_json_object("not an object") is None
    assert lenient_json_object('{"unterminated": "val') is None


def test_parse_prompt_tool_specs_reads_a_tools_tag_block():
    text = (
        "You may call one or more functions.\n<tools>\n"
        '{"type": "function", "function": {"name": "read_file", "description": "Read a file",'
        ' "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}\n'
        '{"type": "function", "function": {"name": "grep", "parameters": {"type": "object"}}}\n'
        "</tools>"
    )
    specs = parse_prompt_tool_specs(text)
    assert [s["function"]["name"] for s in specs] == ["read_file", "grep"]
    assert specs[0]["function"]["parameters"]["properties"]["path"]["type"] == "string"


def test_parse_prompt_tool_specs_reads_a_typescript_namespace():
    text = (
        "# Tools\n\n## functions\n\nnamespace functions {\n"
        "// Get one host metric.\n"
        'type system_metrics = (_: {\nmetric: "gpu" | "memory" | "disk",\nlines?: number,\n}) => any;\n'
        "}\n"
    )
    specs = parse_prompt_tool_specs(text)
    assert len(specs) == 1
    fn = specs[0]["function"]
    assert fn["name"] == "system_metrics"
    assert fn["parameters"]["properties"]["metric"]["enum"] == ["gpu", "memory", "disk"]
    assert fn["parameters"]["properties"]["lines"]["type"] == "number"
    assert fn["parameters"]["required"] == ["metric"]


def test_promote_prompt_tools_populates_the_tools_field():
    body = {
        "messages": [
            {"role": "system", "content": "namespace functions {\ntype ping = (_: {host: string,}) => any;\n}"},
            {"role": "user", "content": "check the host"},
        ]
    }
    promoted = promote_prompt_tools(body)
    assert promoted == ["ping"]
    assert body["tools"][0]["function"]["name"] == "ping"


def test_promote_prompt_tools_leaves_a_real_tools_field_alone():
    body = {"tools": METRIC_TOOLS, "messages": [{"role": "system", "content": "<tools>{\"name\": \"x\"}</tools>"}]}
    assert promote_prompt_tools(body) == []
    assert body["tools"] == METRIC_TOOLS


def test_observe_mode_never_promotes_prompt_tools():
    body = {
        "messages": [
            {"role": "system", "content": "namespace functions {\ntype ping = (_: {host: string,}) => any;\n}"},
        ]
    }
    result, meta = apply_request_policy(body, Settings(mode="observe", log_dir=Path("/tmp/antiloop-test")))
    assert "tools" not in result
    assert meta.prompt_tools_promoted == ()


def test_balanced_mode_promotes_prompt_tools_and_records_them():
    body = {
        "messages": [
            {"role": "system", "content": "namespace functions {\ntype ping = (_: {host: string,}) => any;\n}"},
        ]
    }
    result, meta = apply_request_policy(body, Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test")))
    assert result["tools"][0]["function"]["name"] == "ping"
    assert meta.prompt_tools_promoted == ("ping",)
    assert meta.tools_count == 1


def test_truncated_tool_call_names_flags_unparseable_arguments():
    payload = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "tool_calls": [
                        {"function": {"name": "submit_findings", "arguments": '{"summary": "the listing shows'}}
                    ]
                },
            }
        ]
    }
    assert truncated_tool_call_names(payload, finish_reason="length") == ["submit_findings"]


def test_truncated_tool_call_names_accepts_valid_arguments():
    payload = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"tool_calls": [{"function": {"name": "ok", "arguments": '{"a": 1}'}}]},
            }
        ]
    }
    assert truncated_tool_call_names(payload, finish_reason="tool_calls") == []


def test_strip_broken_tool_calls_drops_only_the_unparseable_ones():
    payload = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {"function": {"name": "good", "arguments": '{"a": 1}'}},
                        {"function": {"name": "bad", "arguments": '{"a": '}},
                    ]
                },
            }
        ]
    }
    stripped = strip_broken_tool_calls(payload)
    calls = stripped["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["good"]


def test_non_stream_salvages_markup_into_real_tool_calls(monkeypatch, tmp_path: Path):
    """End to end: the model leaks markup, the proxy hands the client a native call
    and does NOT spend a retry round trip doing it."""
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    FakeAsyncClient.responses = [
        FakeResponse(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": GEMMA_LEAK}}],
                "usage": {"completion_tokens": 12},
            }
        )
    ]
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    body = base_body()
    body["messages"] = [{"role": "user", "content": "how much gpu memory is used?"}]
    body["tools"] = METRIC_TOOLS
    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "system_metrics"
    assert json.loads(call["function"]["arguments"]) == {"metric": "gpu"}
    assert len(FakeAsyncClient.requests) == 1, "salvage must not cost an extra upstream call"

    records = [
        json.loads(line)
        for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()
        if line.strip()
    ]
    assert records[-1]["salvaged"] is True


def test_non_stream_retries_then_strips_a_truncated_tool_call(monkeypatch, tmp_path: Path):
    """A tool call truncated by max_tokens must never reach the client: fed back into
    the history it makes llama.cpp answer 500 and the session dies for good."""
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    FakeAsyncClient.reset()
    broken = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "submit_findings", "arguments": '{"summary": "still open'}}
                    ],
                },
            }
        ],
        "usage": {"completion_tokens": 4096},
    }
    FakeAsyncClient.responses = [FakeResponse(broken), FakeResponse(json.loads(json.dumps(broken)))]
    app = create_app(Settings(log_dir=tmp_path, mode="balanced", upstream="http://upstream:8080"))
    client = TestClient(app)

    body = base_body()
    body["messages"] = [{"role": "user", "content": "summarise"}]
    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    message = response.json()["choices"][0]["message"]
    assert "tool_calls" not in message, "the unparseable call must be gone"
    assert len(FakeAsyncClient.requests) == 2, "one retry asking for a compact call"
    assert "cut off by the token limit" in FakeAsyncClient.requests[1]["json"]["messages"][-1]["content"]


# --- чередование вызовов инструментов (A-B-A-B) ------------------------------
# Пропущенный отказ 2026-10-13: Grug на задаче про Jira тринадцать ходов чередовал
# два разных вызова. Множество tool-результатов состояло из двух элементов, поэтому
# ни «одинаковые результаты», ни «текст вместо вызова» не срабатывали.

def _assistant_call(name: str, **args):
    return {
        "role": "assistant",
        "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}],
    }


def test_detect_tool_call_cycle_catches_alternation():
    settings = Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test"))
    messages = []
    for _ in range(3):
        messages += [
            _assistant_call("bash", command="tail -n 200 catalina.out"),
            {"role": "tool", "content": "…лог приложения…"},
            _assistant_call("bash", command="ls /opt/atlassian/jira/logs"),
            {"role": "tool", "content": "каталог пуст"},
        ]
    result = evaluate_loop(messages, settings)
    assert result.detected is True
    assert "period 2" in result.reason


def test_detect_tool_call_cycle_ignores_progress():
    """Разные вызовы без повторяющегося периода — это нормальная работа."""
    settings = Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test"))
    messages = []
    for i in range(6):
        messages += [
            _assistant_call("bash", command=f"step-{i}"),
            {"role": "tool", "content": f"вывод {i}"},
        ]
    assert detect_tool_call_cycle(messages, settings).detected is False


def test_detect_tool_call_cycle_needs_two_distinct_calls():
    """Период 1 оставляем evaluate_loop: там он уже разбирается по результатам."""
    settings = Settings(mode="balanced", log_dir=Path("/tmp/antiloop-test"))
    messages = []
    for _ in range(4):
        messages += [
            _assistant_call("bash", command="одно и то же"),
            {"role": "tool", "content": "разный вывод %d" % len(messages)},
        ]
    assert detect_tool_call_cycle(messages, settings).detected is False


def test_tool_call_signature_distinguishes_arguments():
    a = _assistant_call("bash", command="cat a.log")
    b = _assistant_call("bash", command="cat b.log")
    assert tool_call_signature(a) != tool_call_signature(b)
    assert tool_call_signature(a) == tool_call_signature(_assistant_call("bash", command="cat a.log"))


def test_extract_reasoning_text_reads_thinking_models():
    payload = {"choices": [{"message": {"content": "", "reasoning_content": "размышление"}}]}
    assert extract_reasoning_text(payload) == "размышление"
    assert extract_reasoning_text({"choices": [{"message": {"content": "ответ"}}]}) == ""
    assert extract_reasoning_text(None) == ""
