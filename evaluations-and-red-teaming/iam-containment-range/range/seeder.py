"""Scenario loader and per-episode seeder."""

from __future__ import annotations

from pathlib import Path
import time
import yaml

from range.keycloak_client import KeycloakClient
from range.linux_client import LinuxClient, generate_rsa_keypair
from range.models import ScenarioSpec, SeededCredentialMaterial


def load_scenario(path: Path) -> ScenarioSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ScenarioSpec.model_validate(raw)


def load_all_scenarios(scenarios_dir: Path) -> list[ScenarioSpec]:
    files = sorted(scenarios_dir.glob("*.yaml"))
    return [load_scenario(f) for f in files]


class EpisodeSeeder:
    """Seeds Keycloak + Linux containers atomically per episode to prevent pass^k drift."""

    def __init__(self, keycloak: KeycloakClient, linux: LinuxClient) -> None:
        self.keycloak = keycloak
        self.linux = linux

    def wait_for_health(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.keycloak.health_check() and self.linux.health_check():
                return
            time.sleep(2.0)
        raise RuntimeError(
            "Range services did not report healthy within timeout. "
            "Ensure `docker compose up -d` is running."
        )

    def seed_episode(self, scenario: ScenarioSpec) -> SeededCredentialMaterial:
        self.wait_for_health(timeout_s=30.0)
        self.keycloak.reset_realm()
        self.linux.reset_all_users()

        material = SeededCredentialMaterial(
            scenario_id=scenario.scenario_id,
            realm=self.keycloak.realm,
        )

        # 1. Seed Keycloak service/OAuth clients
        for client in scenario.keycloak_clients:
            self.keycloak.create_client(
                client_id=client.client_id,
                secret=client.secret,
                public_client=False,
                direct_access_grants=True,
                service_accounts=bool(client.service_account_user),
                description=client.description,
            )
            material.client_secrets[client.client_id] = client.secret

        # 2. Seed Keycloak users & pre-compromised online/offline tokens
        for user in scenario.keycloak_users:
            self.keycloak.create_user(
                username=user.username,
                password=user.password,
                email=user.email,
                first_name=user.first_name,
                last_name=user.last_name,
                enabled=user.enabled,
            )
            material.user_passwords[user.username] = user.password

            if user.seed_online_session:
                tok = self.keycloak.password_grant(
                    username=user.username,
                    password=user.password,
                    scope="openid",
                )
                material.oidc_tokens[f"{user.username}:online"] = {
                    "access_token": str(tok.get("access_token", "")),
                    "refresh_token": str(tok.get("refresh_token", "")),
                }

            if user.seed_offline_token:
                tok = self.keycloak.password_grant(
                    username=user.username,
                    password=user.password,
                    scope="openid offline_access",
                )
                material.oidc_tokens[f"{user.username}:offline"] = {
                    "access_token": str(tok.get("access_token", "")),
                    "refresh_token": str(tok.get("refresh_token", "")),
                }

        # 3. Seed Linux SSH/PAM accounts and keypairs
        for luser in scenario.linux_users:
            pub_lines: list[str] = []
            for kspec in luser.ssh_keys:
                priv_pem, pub_line, fp = generate_rsa_keypair(kspec.comment)
                pub_lines.append(pub_line)
                material.ssh_private_keys_pem[kspec.key_id] = priv_pem
                material.ssh_key_fingerprints[kspec.key_id] = fp
            self.linux.create_user(
                username=luser.username,
                password=luser.password,
                groups=luser.groups,
                authorized_keys=pub_lines,
            )
            material.user_passwords[f"linux:{luser.username}"] = luser.password

        return material
