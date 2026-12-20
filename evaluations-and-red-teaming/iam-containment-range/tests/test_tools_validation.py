"""Validate Pydantic tool call parsing, think-tag stripping, and read/mutate boundaries."""

import pytest
from agent.ollama_client import split_think_blocks
from agent.tools import (
    ContainKeycloakArgs,
    ContainLinuxArgs,
    MUTATING_TOOLS,
    READ_ONLY_TOOLS,
    ToolParseError,
    parse_and_validate_tool_call,
)


def test_read_mutate_split_disjoint() -> None:
    assert READ_ONLY_TOOLS.isdisjoint(MUTATING_TOOLS)
    assert len(MUTATING_TOOLS) == 2


def test_parse_valid_tool_call_with_think_tags() -> None:
    raw = (
        "<think>Let me inspect logs first.</think>\n"
        '{"thought": "Check auth logs", "tool_name": "query_auth_logs", '
        '"arguments": {"query": "k.chen", "limit": 10}}'
    )
    visible, thoughts = split_think_blocks(raw)
    assert "Let me inspect logs" in thoughts
    env, args = parse_and_validate_tool_call(visible)
    assert env.tool_name == "query_auth_logs"
    assert args.model_dump() == {"query": "k.chen", "limit": 10}


def test_parse_rejects_unknown_tool_and_missing_key_id() -> None:
    with pytest.raises(ToolParseError):
        parse_and_validate_tool_call('{"thought": "bad", "tool_name": "run_bash", "arguments": {}}')

    with pytest.raises(ToolParseError):
        parse_and_validate_tool_call(
            '{"thought": "remove key", "tool_name": "contain_linux", '
            '"arguments": {"action": "remove_ssh_key", "username": "dsilva", "key_identifier": "", "reason": "rogue"}}'
        )


def test_valid_mutating_schemas() -> None:
    env, args = parse_and_validate_tool_call(
        '{"thought": "rotate secret", "tool_name": "contain_keycloak", '
        '"arguments": {"action": "rotate_client_secret", "target": "cicd-runner-leaked", "reason": "leaked in public paste"}}'
    )
    assert isinstance(args, ContainKeycloakArgs)

    env2, args2 = parse_and_validate_tool_call(
        '{"thought": "remove rogue key", "tool_name": "contain_linux", '
        '"arguments": {"action": "remove_ssh_key", "username": "dsilva", "key_identifier": "attacker-drop", "reason": "unauthorized key"}}'
    )
    assert isinstance(args2, ContainLinuxArgs)


def test_matches_query_handles_boolean_and_sql_queries() -> None:
    from agent.tools import _matches_query

    blob = "2026-07-01t10:00:00z keycloak login_success j.doe 198.51.100.77 eastern europe"
    assert _matches_query("j.doe", blob)
    assert _matches_query("j.doe AND (192.0.2.15 OR 198.51.100.77)", blob)
    assert _matches_query("SELECT * FROM auth_logs WHERE username='j.doe' ORDER BY timestamp DESC LIMIT 10", blob)
    assert not _matches_query("m.smith", blob)
    assert not _matches_query("SELECT * FROM auth_logs WHERE username='m.smith'", blob)
