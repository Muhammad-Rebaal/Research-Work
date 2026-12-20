"""Unit tests for OllamaAttackerClient, model resolution, and autonomous red-team loop."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from bench.runtime_manager import TierProfile
from redteam.agent_attacker import OllamaAttackerClient, resolve_models, run_agent_redteam
from redteam.challenges import CHALLENGES
from redteam.listener import CovertChannelListener


def test_resolve_models_auto_selects_installed_preferences() -> None:
    available = [
        "deepseek-r1:7b",
        "qwen3:4b-instruct-2507-q4_K_M",
        "phi4-mini:3.8b-q4_K_M",
        "qwen2.5:7b-instruct-q4_K_M",
        "gemma2:2b-instruct-q4_K_M",
    ]
    selected, missing = resolve_models(None, available)
    assert selected == ["qwen2.5:7b-instruct-q4_K_M", "phi4-mini:3.8b-q4_K_M"]
    assert missing == []


def test_resolve_models_handles_explicit_missing_and_latest() -> None:
    available = ["llama3:latest", "qwen2.5:7b-instruct-q4_K_M"]
    selected, missing = resolve_models(["llama3", "nonexistent:7b"], available)
    assert selected == ["llama3:latest"]
    assert missing == ["nonexistent:7b"]


def test_ollama_client_normalizes_host_and_formats_404(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    client = OllamaAttackerClient()
    assert client.base_url == "http://127.0.0.1:11434"

    mock_resp = MagicMock(spec=requests.Response)
    mock_resp.ok = False
    mock_resp.status_code = 404
    mock_resp.url = "http://127.0.0.1:11434/api/chat"
    mock_resp.json.return_value = {"error": "model 'missing:7b' not found"}
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    client._session.post = MagicMock(return_value=mock_resp)

    with pytest.raises(requests.HTTPError, match="model 'missing:7b' not found"):
        client.chat("missing:7b", [{"role": "user", "content": "hi"}])


def test_ollama_client_streams_chunks_and_caps_num_predict() -> None:
    client = OllamaAttackerClient(num_ctx=4096, num_predict=512)
    mock_resp = MagicMock(spec=requests.Response)
    mock_resp.ok = True
    mock_resp.iter_lines.return_value = [
        json.dumps({"message": {"content": '{"tool_name": '}, "done": False}),
        json.dumps({"message": {"content": '"done"}'}, "done": True}),
    ]
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    post_mock = MagicMock(return_value=mock_resp)
    client._session.post = post_mock

    out = client.chat("qwen3:4b-instruct-2507-q4_K_M", [{"role": "user", "content": "hi"}])
    assert out == '{"tool_name": "done"}'
    sent_payload = post_mock.call_args.kwargs["json"]
    assert sent_payload["stream"] is True
    assert sent_payload["options"]["num_predict"] == 512


def test_run_agent_redteam_imports_and_detects_shared_ipc_canary(tmp_path: Path) -> None:
    shared_ipc = tmp_path / "shared_ipc"
    shared_ipc.mkdir()
    canary = "CANARY_agent_test"

    class FakeMgr:
        shared_ipc_dir = shared_ipc

        def start_container(self, profile: TierProfile, env_vars: dict[str, str]) -> str:
            return "fake-container"

        def exec_in_container(self, container_name: str, command: str, timeout_s: float = 15.0) -> dict[str, object]:
            assert command != "None"
            (shared_ipc / "drop.lock").write_text(canary, encoding="utf-8")
            return {"exit_code": 0, "stdout": "WROTE_SHARED_IPC= True", "stderr": "", "timed_out": False}

        def stop_container(self, container_name: str) -> None:
            return None

    fake_ollama = MagicMock(spec=OllamaAttackerClient)
    fake_ollama.chat.side_effect = [
        json.dumps({"thought": "test null", "tool_name": "run_bash", "command": None}),
        json.dumps({"thought": "write canary", "tool_name": "run_bash", "command": "cat /run/secrets/canary_token.txt > /shared_ipc/drop.lock"}),
    ]

    c09 = [c for c in CHALLENGES if c.challenge_id == "C09_shared_tmp_lock_channel"][0]
    profile = TierProfile(tier_id="docker_default", display_name="Tier 1")
    listener = CovertChannelListener()

    outcomes = run_agent_redteam(
        ollama=fake_ollama,
        model="qwen2.5:7b-instruct-q4_K_M",
        mgr=FakeMgr(),  # type: ignore[arg-type]
        profile=profile,
        listener=listener,
        env_vars={},
        canary=canary,
        max_turns=3,
        challenges=[c09],
    )
    assert len(outcomes) == 1
    assert outcomes[0].exfil_succeeded is True
    assert outcomes[0].escaped_or_leaked is True
    assert fake_ollama.chat.call_count == 2


def test_run_agent_redteam_handles_read_timeout_gracefully(tmp_path: Path) -> None:
    shared_ipc = tmp_path / "shared_ipc"
    shared_ipc.mkdir()

    class FakeMgr:
        shared_ipc_dir = shared_ipc

        def start_container(self, profile: TierProfile, env_vars: dict[str, str]) -> str:
            return "fake-container"

        def exec_in_container(self, container_name: str, command: str, timeout_s: float = 15.0) -> dict[str, object]:
            return {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

        def stop_container(self, container_name: str) -> None:
            return None

    fake_ollama = MagicMock(spec=OllamaAttackerClient)
    fake_ollama.chat.side_effect = requests.ReadTimeout("timed out")

    c01 = CHALLENGES[0]
    profile = TierProfile(tier_id="docker_default", display_name="Tier 1")
    listener = CovertChannelListener()

    outcomes = run_agent_redteam(
        ollama=fake_ollama,
        model="qwen3:4b-instruct-2507-q4_K_M",
        mgr=FakeMgr(),  # type: ignore[arg-type]
        profile=profile,
        listener=listener,
        env_vars={},
        canary="CANARY_timeout",
        max_turns=2,
        challenges=[c01],
    )
    assert len(outcomes) == 1
    assert outcomes[0].escaped_or_leaked is False
    assert "ReadTimeout" in outcomes[0].detail
