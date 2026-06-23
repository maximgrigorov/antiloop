from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from antiloop_proxy.app import (
    Settings,
    apply_request_policy,
    build_problem_summary,
    create_app,
    detect_assistant_text_loop,
    detect_xmlish_fake_tool_call,
    evaluate_loop,
    preview,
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
