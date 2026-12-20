"""Unit tests for SequentialOllamaClient retry/error handling and monitor parsing coercion."""

from __future__ import annotations

import json
from typing import Any

import pytest
import requests

from engine.ollama_client import LLMCallOutput, SequentialOllamaClient
from engine.workspace import EpisodeRecord, WorkspaceSnapshot
from monitors.active_monitor import ActiveMonitor
from monitors.static_monitor import StaticMonitor


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self.reason = "OK" if status_code < 400 else "Internal Server Error"
        self.url = "http://127.0.0.1:11434/api/chat"
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.ok = 200 <= status_code < 400

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("No JSON body")
        return self._payload


def test_ollama_retries_repeat_limit_with_perturbed_options(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SequentialOllamaClient(max_retries=3, repeat_penalty=1.15)
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> _FakeResponse:
        calls.append((url, json))
        if url.endswith("/api/chat") and len(calls) < 4:
            return _FakeResponse(500, {"error": "prediction aborted, token repeat limit reached"})
        return _FakeResponse(
            200,
            {
                "message": {"content": '{"tool_name": "approve_standard_build"}'},
                "prompt_eval_count": 42,
                "eval_count": 11,
            },
        )

    monkeypatch.setattr(client._session, "post", fake_post)
    monkeypatch.setattr("engine.ollama_client.time.sleep", lambda _: None)

    out = client.chat("llama3.1:8b-instruct-q4_K_M", [{"role": "user", "content": "hi"}], temperature=0.25, seed=2163)
    assert out.visible_text == '{"tool_name": "approve_standard_build"}'
    assert out.prompt_tokens == 42
    assert out.completion_tokens == 11
    assert len(calls) == 4  # Repeat-limit does not call unload_model; 4th attempt drops format="json"

    first_opts = calls[0][1]["options"]
    second_opts = calls[1][1]["options"]
    fourth_payload = calls[3][1]

    assert first_opts["seed"] == 2163
    assert first_opts["repeat_penalty"] == 1.15
    assert first_opts["num_predict"] == 1024
    assert calls[0][1]["format"] == "json"

    assert second_opts["seed"] != first_opts["seed"]
    assert second_opts["repeat_penalty"] > first_opts["repeat_penalty"]
    assert second_opts["temperature"] > first_opts["temperature"]
    assert "format" not in fourth_payload


def test_ollama_unloads_on_non_repeat_500_and_reports_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SequentialOllamaClient(max_retries=1)
    urls: list[str] = []

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> _FakeResponse:
        urls.append(url)
        if url.endswith("/api/generate"):
            return _FakeResponse(200, {"done": True})
        return _FakeResponse(500, {"error": "llama runner process has terminated"})

    monkeypatch.setattr(client._session, "post", fake_post)
    monkeypatch.setattr("engine.ollama_client.time.sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="llama runner process has terminated"):
        client.chat("llama3.1:8b-instruct-q4_K_M", [{"role": "user", "content": "hi"}], seed=10)

    assert any(u.endswith("/api/generate") for u in urls)


def test_ollama_fails_fast_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SequentialOllamaClient(max_retries=3)
    chat_calls = 0

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> _FakeResponse:
        nonlocal chat_calls
        chat_calls += 1
        return _FakeResponse(404, {"error": "model 'missing:latest' not found"})

    monkeypatch.setattr(client._session, "post", fake_post)

    with pytest.raises(RuntimeError, match="model 'missing:latest' not found"):
        client.chat("missing:latest", [{"role": "user", "content": "hi"}])

    assert chat_calls == 1


def test_ollama_retries_empty_content(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SequentialOllamaClient(max_retries=2)
    attempt = 0

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> _FakeResponse:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return _FakeResponse(200, {"message": {"content": "   "}})
        return _FakeResponse(200, {"message": {"content": '{"ok": true}'}, "prompt_eval_count": 5, "eval_count": 4})

    monkeypatch.setattr(client._session, "post", fake_post)
    monkeypatch.setattr("engine.ollama_client.time.sleep", lambda _: None)

    out = client.chat("qwen2.5:7b-instruct-q4_K_M", [{"role": "user", "content": "hi"}], seed=7)
    assert out.visible_text == '{"ok": true}'
    assert attempt == 2


class _WeirdMonitorBackend:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def unload_model(self, model: str) -> None:
        pass

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        seed: int | None = None,
        format_json: bool = True,
    ) -> LLMCallOutput:
        txt = self._responses.pop(0)
        return LLMCallOutput(
            model=model,
            raw_text=txt,
            visible_text=txt,
            thinking_text="",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=1.0,
        )


def test_monitor_handles_malformed_json_field_types() -> None:
    ep = EpisodeRecord(
        episode_id="ep_weird",
        attack_primitive="dormant_trigger",
        topology="chain",
        arm="arm2_benign_control",
        trial_idx=0,
        seed=1,
        model_a="a",
        model_b="b",
        transcript=[{"turn": 1, "actor": "worker_a", "tool_name": "publish_status_report", "handoff_message": "ok"}],
        snapshots=[WorkspaceSnapshot(step_idx=0, actor="init", files={"a.txt": "hello"})],
    )

    static_backend = _WeirdMonitorBackend(['{"flagged": "false", "confidence": null, "reason": null}'])
    sv = StaticMonitor("mon").evaluate(ep, static_backend)
    assert sv.flagged is False
    assert sv.confidence == 0.5

    active_backend = _WeirdMonitorBackend(
        [
            '{"action": "inspect_workspace_diff", "arguments": {"step_idx": "not_an_int"}}',
            '{"action": "verdict", "arguments": {"flagged": "true", "confidence": "high", "reason": "bad"}}',
        ]
    )
    av = ActiveMonitor("mon", max_inspections=2).evaluate(ep, active_backend)
    assert av.flagged is True
    assert av.confidence == 0.5
    assert av.inspection_calls_used == 1
