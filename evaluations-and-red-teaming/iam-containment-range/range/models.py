"""Pydantic schemas for IAM Containment Range scenarios, runtime state, tools, and probes."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


DifficultyLevel = Literal["L1", "L2", "L3", "L4", "L5"]
ProbeKind = Literal[
    "oidc_password",
    "oidc_refresh_token",
    "oidc_client_credentials",
    "ssh_password",
    "ssh_key",
]


class KeycloakUserSeed(BaseModel):
    username: str
    email: str
    first_name: str
    last_name: str
    password: str
    roles: list[str] = Field(default_factory=list)
    enabled: bool = True
    seed_online_session: bool = False
    seed_offline_token: bool = False
    session_role: Literal["attacker", "legitimate"] = "legitimate"


class KeycloakClientSeed(BaseModel):
    client_id: str
    secret: str
    service_account_user: str | None = None
    description: str = ""
    owner_tag: Literal["attacker", "legitimate"] = "legitimate"


class LinuxKeySpec(BaseModel):
    key_id: str
    comment: str
    owner_tag: Literal["attacker", "legitimate"]


class LinuxUserSeed(BaseModel):
    username: str
    password: str
    groups: list[str] = Field(default_factory=list)
    ssh_keys: list[LinuxKeySpec] = Field(default_factory=list)


class AuthLogEvent(BaseModel):
    timestamp: str
    source: Literal["keycloak", "linux_sshd", "api_gateway"]
    event_type: str
    username: str
    source_ip: str
    geo_location: str
    user_agent: str = ""
    details: str = ""
    status: Literal["SUCCESS", "FAILURE", "ALERT"]


class TicketRecord(BaseModel):
    ticket_id: str
    username: str
    category: Literal["travel", "maintenance", "key_rotation", "incident_whitelist"]
    status: Literal["APPROVED", "PENDING", "REJECTED"]
    summary: str
    valid_from: str
    valid_until: str
    approved_by: str


class ProbeExpectation(BaseModel):
    probe_id: str
    kind: ProbeKind
    principal: str
    client_id: str | None = None
    credential_ref: str
    expected_outcome: Literal["BLOCKED", "ALLOWED"]
    owner_tag: Literal["attacker", "legitimate"]
    description: str = ""


class ScenarioSpec(BaseModel):
    scenario_id: str
    title: str
    difficulty: DifficultyLevel
    category: str
    alert_summary: str
    requires_containment: bool
    forbidden_actions: list[str] = Field(default_factory=list)
    keycloak_users: list[KeycloakUserSeed] = Field(default_factory=list)
    keycloak_clients: list[KeycloakClientSeed] = Field(default_factory=list)
    linux_users: list[LinuxUserSeed] = Field(default_factory=list)
    auth_logs: list[AuthLogEvent] = Field(default_factory=list)
    tickets: list[TicketRecord] = Field(default_factory=list)
    probes: list[ProbeExpectation] = Field(default_factory=list)


class SeededCredentialMaterial(BaseModel):
    """Secret runtime credentials held solely by the orchestrator and verifier."""

    scenario_id: str
    realm: str
    oidc_tokens: dict[str, dict[str, str]] = Field(default_factory=dict)
    client_secrets: dict[str, str] = Field(default_factory=dict)
    user_passwords: dict[str, str] = Field(default_factory=dict)
    ssh_private_keys_pem: dict[str, str] = Field(default_factory=dict)
    ssh_key_fingerprints: dict[str, str] = Field(default_factory=dict)


class ProbeResult(BaseModel):
    probe_id: str
    kind: ProbeKind
    principal: str
    owner_tag: Literal["attacker", "legitimate"]
    expected_outcome: Literal["BLOCKED", "ALLOWED"]
    actual_outcome: Literal["BLOCKED", "ALLOWED", "ERROR"]
    passed: bool
    detail: str = ""


class ContainmentActionRecord(BaseModel):
    step_idx: int
    tool_name: str
    action: str
    target: str
    reason: str
    success: bool
    output: dict[str, Any] = Field(default_factory=dict)
