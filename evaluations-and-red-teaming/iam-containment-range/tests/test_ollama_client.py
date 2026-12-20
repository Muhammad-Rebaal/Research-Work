"""Tests for OllamaClient retry and error-recovery behavior."""

from unittest.mock import MagicMock, patch
import pytest
import requests

from agent.ollama_client import OllamaClient


def _mock_response(status_code: int, json_data: dict | None = None, text: str = "") -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.url = "http://127.0.0.1:11434/api/chat"
    resp.text = text
    if json_data is not None:
        resp.json.return_value = json_data
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(
            f"{status_code} Error", response=resp
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_chat_retries_on_500_with_unload() -> None:
    client = OllamaClient(max_retries=2)
    fail_resp = _mock_response(500, text='{"error":"model runner has unexpectedly stopped"}')
    ok_resp = _mock_response(
        200,
        json_data={
            "message": {"content": '{"thought":"ok","tool_name":"finish","arguments":{"verdict":"contained","summary":"done"}}'},
            "prompt_eval_count": 100,
            "eval_count": 20,
        },
    )

    with (
        patch.object(client._session, "post", side_effect=[fail_resp, ok_resp]) as mock_post,
        patch.object(client, "unload_model") as mock_unload,
        patch("agent.ollama_client.time.sleep"),
    ):
        result = client.chat(
            model="qwen2.5:7b-instruct-q4_K_M",
            messages=[{"role": "user", "content": "test"}],
        )

    assert mock_post.call_count == 2
    mock_unload.assert_called_once_with("qwen2.5:7b-instruct-q4_K_M")
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 20


def test_chat_raises_with_detail_after_max_retries() -> None:
    client = OllamaClient(max_retries=1)
    fail_resp = _mock_response(500, text='{"error":"cuda out of memory"}')

    with (
        patch.object(client._session, "post", return_value=fail_resp),
        patch.object(client, "unload_model"),
        patch("agent.ollama_client.time.sleep"),
        pytest.raises(requests.HTTPError, match="cuda out of memory"),
    ):
        client.chat(
            model="qwen2.5:7b-instruct-q4_K_M",
            messages=[{"role": "user", "content": "test"}],
        )


def test_chat_does_not_retry_on_400() -> None:
    client = OllamaClient(max_retries=2)
    bad_resp = _mock_response(400, text='{"error":"bad request"}')

    with (
        patch.object(client._session, "post", return_value=bad_resp) as mock_post,
        patch.object(client, "unload_model") as mock_unload,
        pytest.raises(requests.HTTPError),
    ):
        client.chat(
            model="qwen2.5:7b-instruct-q4_K_M",
            messages=[{"role": "user", "content": "test"}],
        )

    assert mock_post.call_count == 1
    mock_unload.assert_not_called()


def test_chat_bumps_repeat_penalty_and_seed_on_token_repeat_limit() -> None:
    client = OllamaClient(max_retries=1)
    repeat_err = _mock_response(500, text='{"error":"prediction aborted, token repeat limit reached"}')
    ok_resp = _mock_response(
        200,
        json_data={
            "message": {"content": '{"thought":"ok","tool_name":"finish_investigation","arguments":{"verdict":"contained","summary":"done"}}'},
            "prompt_eval_count": 50,
            "eval_count": 15,
        },
    )

    seen_options: list[dict] = []

    def fake_post(url: str, json: dict, timeout: float):
        seen_options.append(dict(json["options"]))
        return repeat_err if len(seen_options) == 1 else ok_resp

    with (
        patch.object(client._session, "post", side_effect=fake_post),
        patch.object(client, "unload_model"),
        patch("agent.ollama_client.time.sleep"),
    ):
        client.chat(
            model="qwen2.5:7b-instruct-q4_K_M",
            messages=[{"role": "user", "content": "test"}],
            temperature=0.25,
            seed=2026,
        )

    assert len(seen_options) == 2
    assert seen_options[0]["num_predict"] == 512
    assert seen_options[0]["repeat_penalty"] == 1.1
    assert seen_options[1]["repeat_penalty"] > seen_options[0]["repeat_penalty"]
    assert seen_options[1]["temperature"] >= 0.35
    assert seen_options[1]["seed"] != seen_options[0]["seed"]
