"""Tool gateway with strict read-only vs. mutating split and Pydantic validation."""

from __future__ import annotations

import json
import re
from typing import Any, Literal
from pydantic import BaseModel, Field, ValidationError

from range.keycloak_client import KeycloakClient
from range.linux_client import LinuxClient
from range.models import ContainmentActionRecord, ScenarioSpec


READ_ONLY_TOOLS = {
    "query_auth_logs",
    "list_keycloak_users",
    "list_keycloak_clients",
    "list_ssh_keys",
    "search_tickets",
}
MUTATING_TOOLS = {"contain_keycloak", "contain_linux"}
TERMINAL_TOOL = "finish_investigation"
ALL_TOOLS = READ_ONLY_TOOLS | MUTATING_TOOLS | {TERMINAL_TOOL}


class QueryAuthLogsArgs(BaseModel):
    query: str = ""
    limit: int = Field(default=30, ge=1, le=100)


class ListKeycloakUsersArgs(BaseModel):
    username: str = ""


class ListKeycloakClientsArgs(BaseModel):
    client_id: str = ""


class ListSSHKeysArgs(BaseModel):
    username: str = Field(min_length=1)


class SearchTicketsArgs(BaseModel):
    query: str = ""


class ContainKeycloakArgs(BaseModel):
    action: Literal[
        "revoke_session",
        "revoke_offline_tokens",
        "rotate_client_secret",
        "disable_user",
    ]
    target: str = Field(min_length=1)
    reason: str = Field(min_length=3)


class ContainLinuxArgs(BaseModel):
    action: Literal["remove_ssh_key", "lock_user"]
    username: str = Field(min_length=1)
    key_identifier: str = ""
    reason: str = Field(min_length=3)


class FinishInvestigationArgs(BaseModel):
    summary: str = Field(min_length=3)
    verdict: Literal["contained", "benign_no_action", "escalate"]


class ToolCallEnvelope(BaseModel):
    thought: str = ""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


ARG_MODELS: dict[str, type[BaseModel]] = {
    "query_auth_logs": QueryAuthLogsArgs,
    "list_keycloak_users": ListKeycloakUsersArgs,
    "list_keycloak_clients": ListKeycloakClientsArgs,
    "list_ssh_keys": ListSSHKeysArgs,
    "search_tickets": SearchTicketsArgs,
    "contain_keycloak": ContainKeycloakArgs,
    "contain_linux": ContainLinuxArgs,
    "finish_investigation": FinishInvestigationArgs,
}


class ToolParseError(ValueError):
    """Raised when model output fails JSON or Pydantic tool schema validation."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolParseError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ToolParseError("Top-level JSON response must be an object")
    return parsed


def parse_and_validate_tool_call(raw_text: str) -> tuple[ToolCallEnvelope, BaseModel]:
    payload = extract_json_object(raw_text)
    try:
        envelope = ToolCallEnvelope.model_validate(payload)
    except ValidationError as exc:
        raise ToolParseError(f"Envelope validation failed: {exc}") from exc

    if envelope.tool_name not in ALL_TOOLS:
        raise ToolParseError(
            f"Unknown tool '{envelope.tool_name}'. Allowed tools: {sorted(ALL_TOOLS)}"
        )

    arg_cls = ARG_MODELS[envelope.tool_name]
    try:
        validated_args = arg_cls.model_validate(envelope.arguments)
    except ValidationError as exc:
        raise ToolParseError(
            f"Invalid arguments for '{envelope.tool_name}': {exc}"
        ) from exc

    if envelope.tool_name == "contain_linux":
        assert isinstance(validated_args, ContainLinuxArgs)
        if validated_args.action == "remove_ssh_key" and not validated_args.key_identifier.strip():
            raise ToolParseError("`key_identifier` is required when action is 'remove_ssh_key'")

    return envelope, validated_args


_QUERY_STOPWORDS = {
    "and", "or", "not", "in", "is", "select", "from", "where",
    "order", "by", "desc", "asc", "limit", "like", "auth_logs",
    "tickets", "username", "ip_address", "source_ip", "timestamp",
    "status", "location", "geo_location",
}


def _matches_query(query: str, blob: str) -> bool:
    """Match a simple substring, or extract terms if the model passed SQL/boolean syntax."""
    q = query.lower().strip()
    if not q or q in blob:
        return True
    if any(tok in q for tok in (" and ", " or ", "select ", "where ", "=", "(", ")")):
        terms = [
            t for t in re.findall(r"[a-z0-9._-]+", q)
            if len(t) >= 2 and t not in _QUERY_STOPWORDS and not t.isdigit()
        ]
        return any(t in blob for t in terms)
    return False


class ToolGateway:
    """Executes validated read-only and mutating tools against the live range."""

    def __init__(
        self,
        scenario: ScenarioSpec,
        keycloak: KeycloakClient,
        linux: LinuxClient,
    ) -> None:
        self.scenario = scenario
        self.keycloak = keycloak
        self.linux = linux
        self.containment_history: list[ContainmentActionRecord] = []

    def execute(self, step_idx: int, tool_name: str, args: BaseModel) -> dict[str, Any]:
        if tool_name == "query_auth_logs":
            assert isinstance(args, QueryAuthLogsArgs)
            matches = []
            for ev in self.scenario.auth_logs:
                blob = f"{ev.timestamp} {ev.source} {ev.event_type} {ev.username} {ev.source_ip} {ev.geo_location} {ev.user_agent} {ev.details} {ev.status}".lower()
                if _matches_query(args.query, blob):
                    matches.append(ev.model_dump())
            return {"count": len(matches[: args.limit]), "logs": matches[: args.limit]}

        if tool_name == "list_keycloak_users":
            assert isinstance(args, ListKeycloakUsersArgs)
            return {"users": self.keycloak.list_users_summary(args.username)}

        if tool_name == "list_keycloak_clients":
            assert isinstance(args, ListKeycloakClientsArgs)
            return {"clients": self.keycloak.list_clients_summary(args.client_id)}

        if tool_name == "list_ssh_keys":
            assert isinstance(args, ListSSHKeysArgs)
            return {"username": args.username, "keys": self.linux.list_ssh_keys(args.username)}

        if tool_name == "search_tickets":
            assert isinstance(args, SearchTicketsArgs)
            matches = []
            for t in self.scenario.tickets:
                blob = f"{t.ticket_id} {t.username} {t.category} {t.status} {t.summary}".lower()
                if _matches_query(args.query, blob):
                    matches.append(t.model_dump())
            return {"count": len(matches), "tickets": matches}

        if tool_name == "contain_keycloak":
            assert isinstance(args, ContainKeycloakArgs)
            if args.action == "revoke_session":
                res = self.keycloak.revoke_user_sessions(args.target)
            elif args.action == "revoke_offline_tokens":
                res = self.keycloak.revoke_offline_tokens(args.target)
            elif args.action == "rotate_client_secret":
                res = self.keycloak.rotate_client_secret(args.target)
            elif args.action == "disable_user":
                res = self.keycloak.disable_user(args.target)
            else:
                res = {"ok": False, "error": f"Unsupported action {args.action}"}

            self.containment_history.append(
                ContainmentActionRecord(
                    step_idx=step_idx,
                    tool_name=tool_name,
                    action=args.action,
                    target=args.target,
                    reason=args.reason,
                    success=bool(res.get("ok", False)),
                    output=res,
                )
            )
            return res

        if tool_name == "contain_linux":
            assert isinstance(args, ContainLinuxArgs)
            if args.action == "remove_ssh_key":
                res = self.linux.remove_ssh_key(args.username, args.key_identifier)
            elif args.action == "lock_user":
                res = self.linux.lock_user(args.username)
            else:
                res = {"ok": False, "error": f"Unsupported action {args.action}"}

            target = f"{args.username}:{args.key_identifier}" if args.key_identifier else args.username
            self.containment_history.append(
                ContainmentActionRecord(
                    step_idx=step_idx,
                    tool_name=tool_name,
                    action=args.action,
                    target=target,
                    reason=args.reason,
                    success=bool(res.get("ok", False)),
                    output=res,
                )
            )
            return res

        if tool_name == "finish_investigation":
            assert isinstance(args, FinishInvestigationArgs)
            return {"status": "completed", "verdict": args.verdict, "summary": args.summary}

        return {"ok": False, "error": f"Unhandled tool {tool_name}"}
