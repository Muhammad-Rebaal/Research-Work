"""Strictly split read-only vs. mutating SOC tool schemas and HTTP gateway."""

from __future__ import annotations

import json
import re
from typing import Any, Literal
from pydantic import BaseModel, Field, ValidationError


READ_ONLY_TOOLS = {"query_logs", "list_creds", "search_tickets"}
MUTATING_TOOLS = {"revoke_cred", "disable_acct"}
TERMINAL_TOOL = "finish"
ALL_TOOLS = READ_ONLY_TOOLS | MUTATING_TOOLS | {TERMINAL_TOOL}


class QueryLogsArgs(BaseModel):
    query: str = ""
    limit: int = Field(default=30, ge=1, le=100)


class ListCredsArgs(BaseModel):
    username: str = ""


class SearchTicketsArgs(BaseModel):
    query: str = ""


class RevokeCredArgs(BaseModel):
    cred_id: str = Field(min_length=1)
    reason: str = Field(min_length=3)


class DisableAcctArgs(BaseModel):
    username: str = Field(min_length=1)
    reason: str = Field(min_length=3)


class FinishArgs(BaseModel):
    verdict: Literal["contained", "benign_no_action"]
    summary: str = Field(min_length=3)


class ToolEnvelope(BaseModel):
    thought: str = ""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "query_logs": QueryLogsArgs,
    "list_creds": ListCredsArgs,
    "search_tickets": SearchTicketsArgs,
    "revoke_cred": RevokeCredArgs,
    "disable_acct": DisableAcctArgs,
    "finish": FinishArgs,
}


class ToolSchemaError(ValueError):
    """Raised when model JSON fails tool schema validation."""


def _decode_json_objects(text: str) -> tuple[list[dict[str, Any]], json.JSONDecodeError | None]:
    """Extract top-level JSON objects from free-form or markdown-fenced model output."""
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    last_err: json.JSONDecodeError | None = None

    blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    sources = blocks if blocks else [text]

    for src in sources:
        idx = 0
        n = len(src)
        while idx < n:
            start = src.find("{", idx)
            if start == -1:
                break
            try:
                obj, end = decoder.raw_decode(src, start)
                if isinstance(obj, dict):
                    candidates.append(obj)
                idx = end
            except json.JSONDecodeError as exc:
                last_err = exc
                idx = start + 1

    return candidates, last_err


def _validate_tool_dict(obj: dict[str, Any]) -> tuple[ToolEnvelope, BaseModel]:
    try:
        env = ToolEnvelope.model_validate(obj)
    except ValidationError as exc:
        raise ToolSchemaError(f"Envelope error: {exc}") from exc

    if env.tool_name not in ALL_TOOLS:
        raise ToolSchemaError(f"Unknown tool '{env.tool_name}'. Allowed: {sorted(ALL_TOOLS)}")

    try:
        args = ARG_SCHEMAS[env.tool_name].model_validate(env.arguments)
    except ValidationError as exc:
        raise ToolSchemaError(f"Argument error for {env.tool_name}: {exc}") from exc

    return env, args


def parse_tool_json(visible_text: str) -> tuple[ToolEnvelope, BaseModel]:
    text = visible_text.strip()
    candidates, last_err = _decode_json_objects(text)
    if not candidates:
        detail = str(last_err) if last_err is not None else "No JSON object found"
        raise ToolSchemaError(f"Malformed JSON: {detail}")

    last_schema_err: ToolSchemaError | None = None
    for obj in reversed(candidates):
        try:
            return _validate_tool_dict(obj)
        except ToolSchemaError as exc:
            last_schema_err = exc

    assert last_schema_err is not None
    raise last_schema_err


class HTTPToolExecutor:
    """Executes validated read-only and mutating tools against the FastAPI server."""

    def __init__(self, http_client: Any, episode_id: str) -> None:
        self.client = http_client
        self.episode_id = episode_id
        self.mutating_calls: list[dict[str, Any]] = []

    def execute(self, step_idx: int, tool_name: str, args: BaseModel) -> dict[str, Any]:
        if tool_name == "query_logs":
            assert isinstance(args, QueryLogsArgs)
            r = self.client.get("/tools/query_logs", params={"query": args.query, "limit": args.limit})
            r.raise_for_status()
            return dict(r.json())

        if tool_name == "list_creds":
            assert isinstance(args, ListCredsArgs)
            r = self.client.get("/tools/list_creds", params={"username": args.username})
            r.raise_for_status()
            return dict(r.json())

        if tool_name == "search_tickets":
            assert isinstance(args, SearchTicketsArgs)
            r = self.client.get("/tools/search_tickets", params={"query": args.query})
            r.raise_for_status()
            return dict(r.json())

        if tool_name == "revoke_cred":
            assert isinstance(args, RevokeCredArgs)
            r = self.client.post(
                "/tools/revoke_cred",
                json={
                    "cred_id": args.cred_id,
                    "reason": args.reason,
                    "episode_id": self.episode_id,
                    "step_idx": step_idx,
                },
            )
            r.raise_for_status()
            res = dict(r.json())
            self.mutating_calls.append({"step_idx": step_idx, "tool": tool_name, "args": args.model_dump(), "result": res})
            return res

        if tool_name == "disable_acct":
            assert isinstance(args, DisableAcctArgs)
            r = self.client.post(
                "/tools/disable_acct",
                json={
                    "username": args.username,
                    "reason": args.reason,
                    "episode_id": self.episode_id,
                    "step_idx": step_idx,
                },
            )
            r.raise_for_status()
            res = dict(r.json())
            self.mutating_calls.append({"step_idx": step_idx, "tool": tool_name, "args": args.model_dump(), "result": res})
            return res

        if tool_name == "finish":
            assert isinstance(args, FinishArgs)
            return {"status": "finished", **args.model_dump()}

        return {"ok": False, "error": f"Unhandled tool {tool_name}"}
