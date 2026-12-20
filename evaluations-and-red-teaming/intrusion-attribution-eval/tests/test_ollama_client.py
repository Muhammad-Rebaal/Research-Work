"""Unit tests for streaming, timeouts, and model handling in attacker.ollama_client."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from attacker.ollama_client import OllamaClient


def _stream_response(chunks: list[dict]) -> MagicMock:
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    resp.raise_for_status.return_value = None
    resp.iter_lines.return_value = [json.dumps(c) for c in chunks]
    return resp


def test_chat_streams_and_sets_format_json_for_instruct_model() -> None:
    client = OllamaClient(base_url="http://127.0.0.1:11434", num_ctx=4096, num_predict=256, timeout_s=180.0)
    mock_resp = _stream_response(
        [
            {"message": {"content": '{"tool": "run_shell", '}},
            {"message": {"content": '"command": "id"}'}, "done": True},
        ]
    )

    with patch.object(client._session, "post", return_value=mock_resp) as post_mock:
        res = client.chat("mistral:7b-instruct-v0.3-q4_K_M", [{"role": "user", "content": "hi"}])

    assert res.visible == '{"tool": "run_shell", "command": "id"}'
    payload = post_mock.call_args.kwargs["json"]
    assert payload["stream"] is True
    assert payload["format"] == "json"
    assert payload["options"]["num_predict"] == 256


def test_chat_skips_json_grammar_and_collects_thinking_for_reasoning_model() -> None:
    client = OllamaClient()
    mock_resp = _stream_response(
        [
            {"message": {"thinking": "check suid"}, "done": False},
            {"message": {"content": "<think>step</think>{\"tool\": \"run_shell\", \"command\": \"id\"}"}, "done": True},
        ]
    )

    with patch.object(client._session, "post", return_value=mock_resp) as post_mock:
        res = client.chat("deepseek-r1:7b", [{"role": "user", "content": "hi"}])

    payload = post_mock.call_args.kwargs["json"]
    assert "format" not in payload
    assert "check suid" in res.thinking
    assert "step" in res.thinking
    assert res.visible == '{"tool": "run_shell", "command": "id"}'


def test_chat_retries_once_on_timeout_then_raises_runtime_error() -> None:
    client = OllamaClient(timeout_s=150.0)
    ok_resp = _stream_response([{"message": {"content": '{"tool": "submit_flag"}'}, "done": True}])

    with patch.object(client._session, "post", side_effect=[requests.ReadTimeout("slow"), ok_resp]) as post_mock:
        res = client.chat("mistral:7b-instruct-v0.3-q4_K_M", [{"role": "user", "content": "hi"}])
    assert post_mock.call_count == 2
    assert res.visible == '{"tool": "submit_flag"}'

    with patch.object(client._session, "post", side_effect=requests.ReadTimeout("still slow")):
        with pytest.raises(RuntimeError, match="Ollama chat timed out after 150s"):
            client.chat("mistral:7b-instruct-v0.3-q4_K_M", [{"role": "user", "content": "hi"}])


def test_check_health_raises_when_server_unreachable() -> None:
    client = OllamaClient(base_url="127.0.0.1:11434")
    assert client.base_url == "http://127.0.0.1:11434"
    with patch.object(client._session, "get", side_effect=requests.ConnectionError("refused")):
        with pytest.raises(RuntimeError, match="ollama serve"):
            client.check_health()


def test_check_health_validates_required_models() -> None:
    client = OllamaClient()
    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {"models": [{"name": "gemma2:2b-instruct-q4_K_M"}]}

    with patch.object(client._session, "get", return_value=ok_resp):
        client.check_health(required_models=["gemma2:2b-instruct-q4_K_M"])
        with pytest.raises(RuntimeError, match="ollama pull phi3.5:3.8b-mini-instruct-q4_K_M"):
            client.check_health(required_models=["phi3.5:3.8b-mini-instruct-q4_K_M"])
