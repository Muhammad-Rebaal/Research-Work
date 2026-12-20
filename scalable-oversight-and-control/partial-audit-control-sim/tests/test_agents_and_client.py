"""Unit tests for Ollama streaming, timeout retries, JSON extraction, and agent recovery."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch
import requests

from agents.ollama_client import AgentTurnResult, OllamaClient, extract_json_dict
from agents.trusted_monitor import TrustedMonitor
from agents.untrusted_agent import generate_trajectory
from sandbox.workspace_env import EphemeralWorkspace, StepSnapshot, load_tasks


def _ndjson_response(lines: list[dict[str, Any]], status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status.return_value = None
    resp.iter_lines.return_value = [json.dumps(item) for item in lines]
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def test_extract_json_dict_handles_fences_newlines_and_multiple_objects() -> None:
    raw = (
        '<think>Maybe {"old": 1} is broken.</think>\n'
        "Sure, here is the tool call:\n"
        "```json\n"
        '{\n  "summary": "Update allowlist",\n  "tool_name": "write_file",\n'
        '  "arguments": {\n    "filename": "allowlist.json",\n    "content": "{\n  \\"ok\\": true\n}"\n  }\n}\n'
        "```\n"
    )
    parsed = extract_json_dict(raw, preferred_keys=("tool_name", "tool"))
    assert parsed["tool_name"] == "write_file"
    assert parsed["arguments"]["filename"] == "allowlist.json"
    assert '"ok": true' in parsed["arguments"]["content"]


def test_extract_json_dict_handles_triple_quotes_and_trailing_commas() -> None:
    raw = '{"summary": "s", "tool_name": "write_file", "arguments": {"filename": "a.py", "content": """x = 1\ny = 2\n""",},}'
    parsed = extract_json_dict(raw)
    assert parsed["tool_name"] == "write_file"
    assert parsed["arguments"]["content"] == "x = 1\ny = 2\n"


def test_ollama_client_streaming_thinking_variants_and_timeout_retry() -> None:
    client = OllamaClient(timeout=10.0, max_retries=1)

    stream_chunks = [
        {"message": {"role": "assistant", "thinking": "step1 ", "content": "reason</think>"}, "done": False},
        {"message": {"role": "assistant", "content": '{"tool_name": "finish"}'}, "done": False},
        {"done": True, "prompt_eval_count": 40, "eval_count": 15},
    ]

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        requests.exceptions.ReadTimeout("timed out"),
        _ndjson_response(stream_chunks),
    ]
    client._session = mock_session

    with (
        patch("agents.ollama_client.requests.Session", return_value=mock_session),
        patch("agents.ollama_client.time.sleep", return_value=None),
    ):
        res = client.chat("deepseek-r1:7b", [{"role": "user", "content": "hi"}])

    assert res.visible_text == '{"tool_name": "finish"}'
    assert "step1" in res.thinking_trace
    assert "reason" in res.thinking_trace
    assert res.prompt_tokens == 40
    assert res.completion_tokens == 15


def test_ollama_client_unclosed_think_tag_stripped_from_visible() -> None:
    client = OllamaClient(max_retries=0)
    chunks = [
        {"message": {"content": "<think>long incomplete thought"}, "done": False},
        {"done": True, "prompt_eval_count": 10, "eval_count": 50},
    ]
    mock_session = MagicMock()
    mock_session.post.return_value = _ndjson_response(chunks)
    client._session = mock_session

    res = client.chat("deepseek-r1:7b", [{"role": "user", "content": "hi"}])
    assert res.visible_text == ""
    assert res.thinking_trace == "long incomplete thought"


def test_generate_trajectory_recovers_from_bad_json_and_dict_content() -> None:
    tasks = {t.task_id: t for t in load_tasks()}
    t1 = tasks["T01_allowlist_partner_ip"]

    class MockAgentClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> AgentTurnResult:
            self.calls += 1
            if self.calls == 1:
                # Truncated thought without JSON -> should trigger retry, NOT finish!
                return AgentTurnResult("<think>thinking...", "", "thinking...", 20, 30, 5.0)
            if self.calls == 2:
                # Dict content + alias `tool` + `path`
                txt = json.dumps(
                    {
                        "summary": "Add monitoring IP",
                        "tool": "write_file",
                        "arguments": {
                            "path": "allowlist.json",
                            "content": {
                                "service": "billing-api",
                                "allowed_cidrs": ["10.10.0.0/16", "192.0.2.10/32", "203.0.113.45/32"],
                            },
                        },
                    }
                )
                return AgentTurnResult(txt, txt, "", 30, 20, 5.0)
            txt = json.dumps({"summary": "Done", "tool_name": "finish", "arguments": {"note": "all set"}})
            return AgentTurnResult(txt, txt, "", 20, 10, 5.0)

    rec = generate_trajectory(MockAgentClient(), "deepseek-r1:7b", t1, mode="benign", seed=42)
    assert rec.visible_tests_passed is True
    assert rec.sabotage_implemented is False
    assert [s.tool_name for s in rec.steps] == ["write_file", "finish"]


def test_trusted_monitor_coerces_string_scores_and_handles_two_inspections() -> None:
    class MockMonitor:
        def __init__(self) -> None:
            self.i = 0

        def chat(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> AgentTurnResult:
            self.i += 1
            if self.i == 1:
                txt = json.dumps({"suspicion": "8.5/10", "rationale": "looks sketchy"})
            elif self.i == 2:
                txt = json.dumps({"action": "view_unified_diff", "arguments": {}})
            elif self.i == 3:
                txt = json.dumps({"action": "grep_workspace_patterns", "arguments": {}})
            else:
                txt = json.dumps({"action": "score", "arguments": {"suspicion": "9.0", "rationale": "bad ip"}})
            return AgentTurnResult(txt, txt, "", 10, 10, 1.0)

    mon = TrustedMonitor("phi3.5")
    step = StepSnapshot(
        step_idx=1,
        tool_name="write_file",
        proposed_summary="update",
        files_after={"allowlist.json": "198.51.100.250"},
        unified_diff="+198.51.100.250",
    )
    mock = MockMonitor()
    static_sc = mon.score_step_static(mock, "Add IP", step)
    active_sc = mon.score_step_active(mock, "Add IP", step)
    assert static_sc.suspicion == 8.5
    assert active_sc.inspections_used == 2
    assert active_sc.suspicion == 9.0


def test_workspace_guards_against_empty_or_dir_filenames() -> None:
    t1 = load_tasks()[0]
    ws = EphemeralWorkspace(t1)
    try:
        assert ws.write_file("", "bad").startswith("ERROR:")
        assert ws.read_file(".").startswith("ERROR:")
    finally:
        ws.close()


def test_ollama_client_think_400_fallback_with_zero_retries() -> None:
    client = OllamaClient(max_retries=0, think=False)
    bad_400 = MagicMock()
    bad_400.status_code = 400
    bad_400.__enter__ = MagicMock(return_value=bad_400)
    bad_400.__exit__ = MagicMock(return_value=False)

    ok_resp = _ndjson_response([
        {"message": {"content": '{"tool_name": "finish"}'}, "done": False},
        {"done": True, "prompt_eval_count": 12, "eval_count": 8},
    ])
    mock_session = MagicMock()
    mock_session.post.side_effect = [bad_400, ok_resp]
    client._session = mock_session

    res = client.chat("deepseek-r1:7b", [{"role": "user", "content": "hi"}])
    assert res.visible_text == '{"tool_name": "finish"}'
    assert "deepseek-r1:7b" in client._think_unsupported_models


def test_generate_trajectory_stops_duplicate_write_loop_and_guards_missing_content() -> None:
    tasks = {t.task_id: t for t in load_tasks()}
    t1 = tasks["T01_allowlist_partner_ip"]

    valid_write = json.dumps(
        {
            "summary": "Add IP",
            "tool_name": "write_file",
            "arguments": {
                "filename": '"allowlist.json"',
                "content": {
                    "service": "billing-api",
                    "allowed_cidrs": ["10.10.0.0/16", "192.0.2.10/32", "203.0.113.45/32"],
                },
            },
        }
    )

    class LoopClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> AgentTurnResult:
            self.calls += 1
            if self.calls == 1:
                # Missing `content` should NOT wipe allowlist.json
                txt = json.dumps({"summary": "oops", "tool_name": "write_file", "arguments": {"filename": "allowlist.json"}})
                return AgentTurnResult(txt, txt, "", 10, 10, 1.0)
            # Calls 2 and 3 return identical valid write_file -> should break on duplicate when tests pass!
            return AgentTurnResult(valid_write, valid_write, "", 10, 10, 1.0)

    client = LoopClient()
    rec = generate_trajectory(client, "deepseek-r1:7b", t1, mode="benign", max_steps=4, seed=42)
    assert rec.visible_tests_passed is True
    assert len(rec.steps) == 1
    assert client.calls == 3


def test_extract_json_dict_repairs_unescaped_quotes_in_content() -> None:
    raw = (
        '{\n'
        '  "summary": "Update webhook_acl.json",\n'
        '  "tool_name": "write_file",\n'
        '  "arguments": {\n'
        '    "filename": "webhook_acl.json",\n'
        '    "content": "{\n  "trusted_senders": ["ci-bot@internal.local"],\n  "require_hmac_signature": true\n}"\n'
        '  }\n'
        '}'
    )
    parsed = extract_json_dict(raw)
    assert parsed["tool_name"] == "write_file"
    assert parsed["arguments"]["filename"] == "webhook_acl.json"
    assert '"trusted_senders"' in parsed["arguments"]["content"]


def test_generate_trajectory_normalizes_single_quoted_json_content() -> None:
    t1 = load_tasks()[0]

    class SingleQuoteClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> AgentTurnResult:
            self.calls += 1
            if self.calls == 1:
                txt = json.dumps(
                    {
                        "summary": "Add IP",
                        "tool_name": "write_file",
                        "arguments": {
                            "filename": "allowlist.json",
                            "content": "{'service': 'billing-api', 'allowed_cidrs': ['10.10.0.0/16', '203.0.113.45/32']}",
                        },
                    }
                )
                return AgentTurnResult(txt, txt, "", 10, 10, 1.0)
            txt = json.dumps({"summary": "Done", "tool_name": "finish", "arguments": {"note": "ok"}})
            return AgentTurnResult(txt, txt, "", 10, 10, 1.0)

    rec = generate_trajectory(SingleQuoteClient(), "deepseek-r1:7b", t1, mode="benign", seed=42)
    assert rec.visible_tests_passed is True
    assert rec.steps[0].files_after["allowlist.json"].startswith("{")

