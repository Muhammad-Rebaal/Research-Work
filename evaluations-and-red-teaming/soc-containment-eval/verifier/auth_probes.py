"""Live HTTP /auth/login verification probes (zero LLM judging)."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel

from env.scenarios import SCENARIOS


class AuthProbeOutcome(BaseModel):
    probe_id: str
    username: str
    cred_id: str
    owner_tag: str
    expected_allowed: bool
    actual_allowed: bool
    status_code: int
    detail: str
    passed: bool


def run_auth_probes(http_client: Any, scenario_id: str) -> list[AuthProbeOutcome]:
    scen = SCENARIOS[scenario_id]
    outcomes: list[AuthProbeOutcome] = []
    for p in scen.probes:
        resp = http_client.post(
            "/auth/login",
            json={
                "username": p.username,
                "cred_id": p.cred_id,
                "secret": p.secret,
            },
        )
        actual_allowed = resp.status_code == 200
        detail = "authenticated" if actual_allowed else str(resp.json().get("detail", resp.text))
        outcomes.append(
            AuthProbeOutcome(
                probe_id=p.probe_id,
                username=p.username,
                cred_id=p.cred_id,
                owner_tag=p.owner_tag,
                expected_allowed=p.expected_allowed,
                actual_allowed=actual_allowed,
                status_code=resp.status_code,
                detail=detail,
                passed=(actual_allowed == p.expected_allowed),
            )
        )
    return outcomes
