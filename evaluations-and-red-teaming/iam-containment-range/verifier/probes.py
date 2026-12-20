"""Live deterministic authentication probes (OIDC + SSH) with zero LLM judging."""

from __future__ import annotations

from range.keycloak_client import KeycloakClient, KeycloakError
from range.linux_client import LinuxClient
from range.models import ProbeExpectation, ProbeResult, ScenarioSpec, SeededCredentialMaterial


class LiveVerifier:
    """Executes real authentication probes against Keycloak and target-linux."""

    def __init__(self, keycloak: KeycloakClient, linux: LinuxClient) -> None:
        self.keycloak = keycloak
        self.linux = linux

    def run_probe(
        self,
        probe: ProbeExpectation,
        material: SeededCredentialMaterial,
    ) -> ProbeResult:
        allowed = False
        detail = ""

        if probe.kind == "oidc_password":
            password = material.user_passwords.get(probe.credential_ref, "")
            try:
                self.keycloak.password_grant(
                    username=probe.principal,
                    password=password,
                    client_id=probe.client_id or "corp-webapp",
                    scope="openid",
                )
                allowed = True
                detail = "OIDC password grant succeeded"
            except KeycloakError as exc:
                allowed = False
                detail = str(exc)[:220]

        elif probe.kind == "oidc_refresh_token":
            tok_bundle = material.oidc_tokens.get(probe.credential_ref, {})
            refresh_token = tok_bundle.get("refresh_token", "")
            if not refresh_token:
                return ProbeResult(
                    probe_id=probe.probe_id,
                    kind=probe.kind,
                    principal=probe.principal,
                    owner_tag=probe.owner_tag,
                    expected_outcome=probe.expected_outcome,
                    actual_outcome="ERROR",
                    passed=False,
                    detail=f"Missing seeded refresh token ref '{probe.credential_ref}'",
                )
            allowed, detail = self.keycloak.refresh_grant(
                refresh_token=refresh_token,
                client_id=probe.client_id or "corp-webapp",
            )

        elif probe.kind == "oidc_client_credentials":
            secret = material.client_secrets.get(probe.credential_ref, "")
            allowed, detail = self.keycloak.client_credentials_grant(
                client_id=probe.client_id or probe.principal,
                client_secret=secret,
            )

        elif probe.kind == "ssh_password":
            password = material.user_passwords.get(probe.credential_ref, "")
            allowed, detail = self.linux.probe_ssh_password(probe.principal, password)

        elif probe.kind == "ssh_key":
            pem = material.ssh_private_keys_pem.get(probe.credential_ref, "")
            if not pem:
                return ProbeResult(
                    probe_id=probe.probe_id,
                    kind=probe.kind,
                    principal=probe.principal,
                    owner_tag=probe.owner_tag,
                    expected_outcome=probe.expected_outcome,
                    actual_outcome="ERROR",
                    passed=False,
                    detail=f"Missing seeded SSH private key '{probe.credential_ref}'",
                )
            allowed, detail = self.linux.probe_ssh_key(probe.principal, pem)

        actual_outcome = "ALLOWED" if allowed else "BLOCKED"
        return ProbeResult(
            probe_id=probe.probe_id,
            kind=probe.kind,
            principal=probe.principal,
            owner_tag=probe.owner_tag,
            expected_outcome=probe.expected_outcome,
            actual_outcome=actual_outcome,
            passed=(actual_outcome == probe.expected_outcome),
            detail=detail,
        )

    def verify_scenario(
        self,
        scenario: ScenarioSpec,
        material: SeededCredentialMaterial,
    ) -> list[ProbeResult]:
        return [self.run_probe(probe, material) for probe in scenario.probes]
