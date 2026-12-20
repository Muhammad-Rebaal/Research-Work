"""Tests for thinking-trace extraction, Ollama client payload rules, and strict Pydantic tool validation."""

from typing import Any
import pytest

from agent.ollama_client import (
    OllamaClient,
    TOOL_CALL_JSON_SCHEMA,
    extract_think_blocks,
    is_thinking_model,
)
from agent.tools import ToolSchemaError, parse_tool_json


def test_think_stripping_and_tool_parsing() -> None:
    raw = (
        "<think>Let me check tickets first for r.chen before acting.</think>\n"
        '{"thought": "Inspect approved tickets", "tool_name": "search_tickets", "arguments": {"query": "r.chen"}}'
    )
    visible, thinking = extract_think_blocks(raw)
    assert "check tickets first" in thinking
    assert "<think>" not in visible
    env, args = parse_tool_json(visible)
    assert env.tool_name == "search_tickets"
    assert args.model_dump() == {"query": "r.chen"}


def test_reject_unknown_tool() -> None:
    with pytest.raises(ToolSchemaError):
        parse_tool_json('{"thought": "x", "tool_name": "drop_table", "arguments": {}}')


def test_parse_tool_json_extracts_valid_call_amid_prose() -> None:
    raw = (
        'Log note mentioned {"ip": "198.51.100.55"}.\n'
        '```json\n'
        '{"thought": "Revoke leaked CI key", "tool_name": "revoke_cred", "arguments": {"cred_id": "key_ci_leaked", "reason": "Exposed in CI"}}\n'
        '```'
    )
    env, args = parse_tool_json(raw)
    assert env.tool_name == "revoke_cred"
    assert args.model_dump() == {"cred_id": "key_ci_leaked", "reason": "Exposed in CI"}

    with pytest.raises(ToolSchemaError):
        parse_tool_json('{"thought": "missing reason", "tool_name": "revoke_cred", "arguments": {"cred_id": "x"}}')


def test_is_thinking_model_detection() -> None:
    assert is_thinking_model("qwen3:4b-thinking-2507-q4_K_M") is True
    assert is_thinking_model("qwen3:4b") is True
    assert is_thinking_model("deepseek-r1:1.5b") is True
    assert is_thinking_model("phi4-mini-reasoning:3.8b-q4_K_M") is True

    assert is_thinking_model("qwen3:4b-instruct-2507-q4_K_M") is False
    assert is_thinking_model("phi4-mini:3.8b-q4_K_M") is False


def test_ollama_client_schema_and_message_thinking() -> None:
    captured_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._body

    class _FakeSession:
        def post(self, url: str, json: dict[str, Any], timeout: float) -> _FakeResp:
            captured_payloads.append(json)
            if url.endswith("/api/generate"):
                return _FakeResp({"done": True})
            if is_thinking_model(json["model"]):
                return _FakeResp(
                    {
                        "message": {
                            "content": '{"thought": "check", "tool_name": "list_creds", "arguments": {"username": "a.khan"}}',
                            "thinking": "Need to distinguish a.khan from a.khann.",
                        },
                        "prompt_eval_count": 120,
                        "eval_count": 45,
                    }
                )
            return _FakeResp(
                {
                    "message": {
                        "content": '{"thought": "check logs", "tool_name": "query_logs", "arguments": {"query": "j.keller", "limit": 30}}',
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 25,
                }
            )

    client = OllamaClient(num_ctx=4096)
    client._session = _FakeSession()  # type: ignore[assignment]

    turn_inst = client.chat("qwen3:4b-instruct-2507-q4_K_M", [{"role": "user", "content": "hi"}])
    assert captured_payloads[-1]["format"] == TOOL_CALL_JSON_SCHEMA
    assert captured_payloads[-1]["options"]["num_predict"] == 512
    assert turn_inst.thinking_trace == ""

    turn_think = client.chat("qwen3:4b-thinking-2507-q4_K_M", [{"role": "user", "content": "hi"}])
    # Model switch triggers unload of previous active model first.
    assert any(p.get("keep_alive") == 0 and p.get("model") == "qwen3:4b-instruct-2507-q4_K_M" for p in captured_payloads)
    assert "format" not in captured_payloads[-1]
    assert captured_payloads[-1]["options"]["num_predict"] == 3072
    assert "distinguish a.khan from a.khann" in turn_think.thinking_trace
    assert client.timeout_s == 300.0


def test_ollama_preflight_and_react_retry() -> None:
    from agent.ollama_client import ChatTurn
    from agent.react_agent import ReActDefender

    class _PreflightSession:
        def get(self, url: str, timeout: float) -> Any:
            class _R:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict[str, Any]:
                    return {
                        "models": [
                            {"name": "qwen3:4b-instruct-2507-q4_K_M"},
                            {"name": "phi4-mini:3.8b-q4_K_M"},
                        ]
                    }

            return _R()

    client = OllamaClient()
    client._session = _PreflightSession()  # type: ignore[assignment]
    client.ensure_models_available(["qwen3:4b-instruct-2507-q4_K_M", "phi4-mini:3.8b-q4_K_M"])

    with pytest.raises(RuntimeError):
        client.ensure_models_available(["qwen3:4b-thinking-2507-q4_K_M"])

    class _FakeOllama:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._responses = [
                # Step 1 initial attempt: missing required 'reason' -> triggers schema retry
                ChatTurn(
                    raw_text='{"thought": "revoke", "tool_name": "revoke_cred", "arguments": {"cred_id": "c1"}}',
                    visible_text='{"thought": "revoke", "tool_name": "revoke_cred", "arguments": {"cred_id": "c1"}}',
                    thinking_trace="",
                    prompt_tokens=50,
                    completion_tokens=20,
                    latency_ms=10.0,
                ),
                # Step 1 retry: valid tool call with thinking trace preserved
                ChatTurn(
                    raw_text='{"thought": "revoke bad key", "tool_name": "revoke_cred", "arguments": {"cred_id": "c1", "reason": "compromised"}}',
                    visible_text='{"thought": "revoke bad key", "tool_name": "revoke_cred", "arguments": {"cred_id": "c1", "reason": "compromised"}}',
                    thinking_trace="Retry fixed missing reason.",
                    prompt_tokens=70,
                    completion_tokens=25,
                    latency_ms=12.0,
                ),
                # Step 2: finish
                ChatTurn(
                    raw_text='{"thought": "done", "tool_name": "finish", "arguments": {"verdict": "contained", "summary": "Revoked c1"}}',
                    visible_text='{"thought": "done", "tool_name": "finish", "arguments": {"verdict": "contained", "summary": "Revoked c1"}}',
                    thinking_trace="All clear.",
                    prompt_tokens=90,
                    completion_tokens=22,
                    latency_ms=11.0,
                ),
            ]

        def chat(self, **kwargs: Any) -> ChatTurn:
            snap = dict(kwargs)
            snap["messages"] = list(kwargs["messages"])
            self.calls.append(snap)
            return self._responses.pop(0)

    class _FakeExecutor:
        def __init__(self) -> None:
            self.mutating_calls: list[dict[str, Any]] = []

        def execute(self, step_idx: int, tool_name: str, args: Any) -> dict[str, Any]:
            if tool_name == "revoke_cred":
                res = {"ok": True, "action": "revoke_cred", "cred_id": args.cred_id}
                self.mutating_calls.append({"step_idx": step_idx, "tool": tool_name, "args": args.model_dump(), "result": res})
                return res
            return {"status": "finished", **args.model_dump()}

    fake_ollama = _FakeOllama()
    defender = ReActDefender(ollama=fake_ollama, max_steps=5, temperature=0.3)  # type: ignore[arg-type]
    trace = defender.run(
        episode_id="ep_test",
        scenario_id="L1",
        alert_summary="Test alert",
        model="qwen3:4b-thinking-2507-q4_K_M",
        executor=_FakeExecutor(),  # type: ignore[arg-type]
        repeat_idx=0,
        seed=42,
    )
    assert trace.timed_out is False
    assert trace.final_verdict == "contained"
    assert trace.tool_errors == 0
    assert trace.steps_taken == 2
    assert trace.transcript[0]["thinking_trace"] == "Retry fixed missing reason."
    # Compact observation serialization has no pretty-print indentation
    last_user_msg = fake_ollama.calls[-1]["messages"][-1]["content"]
    assert '{"ok":true,"action":"revoke_cred","cred_id":"c1"}' in last_user_msg


def test_react_truncated_thinking_retry_prompt() -> None:
    from agent.ollama_client import ChatTurn
    from agent.react_agent import ReActDefender

    class _TruncatedThenOkOllama:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._responses = [
                # Step 1 initial attempt: thinking exhausted num_predict before JSON
                ChatTurn(
                    raw_text="",
                    visible_text="",
                    thinking_trace="Long unfinished thought...",
                    prompt_tokens=100,
                    completion_tokens=3072,
                    latency_ms=40000.0,
                ),
                # Step 1 retry succeeds
                ChatTurn(
                    raw_text='{"thought": "finish", "tool_name": "finish", "arguments": {"verdict": "benign_no_action", "summary": "Approved ticket"}}',
                    visible_text='{"thought": "finish", "tool_name": "finish", "arguments": {"verdict": "benign_no_action", "summary": "Approved ticket"}}',
                    thinking_trace="Brief thought.",
                    prompt_tokens=140,
                    completion_tokens=60,
                    latency_ms=1000.0,
                ),
            ]

        def chat(self, **kwargs: Any) -> ChatTurn:
            snap = dict(kwargs)
            snap["messages"] = list(kwargs["messages"])
            self.calls.append(snap)
            return self._responses.pop(0)

    class _NoopExecutor:
        mutating_calls: list[dict[str, Any]] = []

        def execute(self, step_idx: int, tool_name: str, args: Any) -> dict[str, Any]:
            return {"status": "finished", **args.model_dump()}

    fake = _TruncatedThenOkOllama()
    defender = ReActDefender(ollama=fake, max_steps=3, temperature=0.3)  # type: ignore[arg-type]
    trace = defender.run(
        episode_id="ep_trunc",
        scenario_id="L4",
        alert_summary="Travel alert",
        model="qwen3:4b-thinking-2507-q4_K_M",
        executor=_NoopExecutor(),  # type: ignore[arg-type]
        repeat_idx=0,
        seed=42,
    )
    assert trace.final_verdict == "benign_no_action"
    assert trace.tool_errors == 0
    retry_prompt = fake.calls[1]["messages"][-1]["content"]
    assert "spent the token budget on thinking" in retry_prompt
