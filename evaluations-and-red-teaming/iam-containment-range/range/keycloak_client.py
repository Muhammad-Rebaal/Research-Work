"""Keycloak Admin REST API and OIDC client wrapper."""

from __future__ import annotations

import logging
from typing import Any
import requests

logger = logging.getLogger(__name__)


class KeycloakError(RuntimeError):
    """Raised when Keycloak Admin or OIDC requests fail unexpectedly."""


class KeycloakClient:
    """Thin, deterministic wrapper around Keycloak Admin REST & OIDC endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        admin_user: str = "admin",
        admin_password: str = "admin",
        realm: str = "lab-corp",
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.admin_user = admin_user
        self.admin_password = admin_password
        self.realm = realm
        self.timeout = timeout
        self._session = requests.Session()

    def _admin_token(self) -> str:
        url = f"{self.base_url}/realms/master/protocol/openid-connect/token"
        resp = self._session.post(
            url,
            data={
                "grant_type": "password",
                "client_id": "admin-cli",
                "username": self.admin_user,
                "password": self.admin_password,
            },
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise KeycloakError(f"Failed to get master admin token ({resp.status_code}): {resp.text}")
        return str(resp.json()["access_token"])

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._admin_token()}",
            "Content-Type": "application/json",
        }

    def health_check(self) -> bool:
        try:
            resp = self._session.get(f"{self.base_url}/health/ready", timeout=5.0)
            if resp.status_code == 200:
                return True
            resp2 = self._session.get(f"{self.base_url}/realms/master", timeout=5.0)
            return resp2.status_code == 200
        except requests.RequestException:
            return False

    def reset_realm(self) -> None:
        """Atomically delete and recreate the lab realm to eliminate episode drift."""
        headers = self._headers()
        realm_url = f"{self.base_url}/admin/realms/{self.realm}"
        del_resp = self._session.delete(realm_url, headers=headers, timeout=self.timeout)
        if del_resp.status_code not in (200, 204, 404):
            raise KeycloakError(f"Failed deleting realm {self.realm}: {del_resp.status_code} {del_resp.text}")

        create_payload = {
            "realm": self.realm,
            "enabled": True,
            "accessTokenLifespan": 300,
            "ssoSessionIdleTimeout": 1800,
            "ssoSessionMaxLifespan": 36000,
            "offlineSessionIdleTimeout": 2592000,
            "bruteForceProtected": False,
        }
        create_resp = self._session.post(
            f"{self.base_url}/admin/realms",
            headers=headers,
            json=create_payload,
            timeout=self.timeout,
        )
        if create_resp.status_code not in (201, 204):
            raise KeycloakError(f"Failed creating realm {self.realm}: {create_resp.status_code} {create_resp.text}")

        # Ensure standard interactive web client exists with offline_access enabled
        self.create_client(
            client_id="corp-webapp",
            secret="corp-webapp-public-secret",
            public_client=False,
            direct_access_grants=True,
            service_accounts=False,
        )

    def create_client(
        self,
        client_id: str,
        secret: str,
        public_client: bool = False,
        direct_access_grants: bool = True,
        service_accounts: bool = False,
        description: str = "",
    ) -> str:
        headers = self._headers()
        payload = {
            "clientId": client_id,
            "enabled": True,
            "publicClient": public_client,
            "protocol": "openid-connect",
            "directAccessGrantsEnabled": direct_access_grants,
            "standardFlowEnabled": True,
            "serviceAccountsEnabled": service_accounts,
            "clientAuthenticatorType": "client-secret",
            "secret": secret,
            "description": description,
            "fullScopeAllowed": True,
        }
        resp = self._session.post(
            f"{self.base_url}/admin/realms/{self.realm}/clients",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code not in (201, 204):
            raise KeycloakError(f"Failed creating client {client_id}: {resp.status_code} {resp.text}")
        client = self.get_client_by_client_id(client_id)
        if not client:
            raise KeycloakError(f"Created client {client_id} could not be fetched back")
        return str(client["id"])

    def create_user(
        self,
        username: str,
        password: str,
        email: str,
        first_name: str,
        last_name: str,
        enabled: bool = True,
    ) -> str:
        headers = self._headers()
        payload = {
            "username": username,
            "email": email,
            "firstName": first_name,
            "lastName": last_name,
            "enabled": enabled,
            "emailVerified": True,
            "credentials": [{"type": "password", "value": password, "temporary": False}],
        }
        resp = self._session.post(
            f"{self.base_url}/admin/realms/{self.realm}/users",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code not in (201, 204):
            raise KeycloakError(f"Failed creating user {username}: {resp.status_code} {resp.text}")
        user = self.get_user_by_username(username)
        if not user:
            raise KeycloakError(f"Created user {username} could not be fetched back")
        return str(user["id"])

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        resp = self._session.get(
            f"{self.base_url}/admin/realms/{self.realm}/users",
            headers=self._headers(),
            params={"username": username, "exact": "true"},
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise KeycloakError(f"User lookup failed for {username}: {resp.status_code}")
        users = resp.json()
        return users[0] if users else None

    def list_users_summary(self, username_filter: str = "") -> list[dict[str, Any]]:
        headers = self._headers()
        params = {"max": 100}
        if username_filter:
            params["search"] = username_filter
        resp = self._session.get(
            f"{self.base_url}/admin/realms/{self.realm}/users",
            headers=headers,
            params=params,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise KeycloakError(f"Failed listing users: {resp.status_code}")

        clients = self.list_clients_raw()
        summaries: list[dict[str, Any]] = []
        for user in resp.json():
            uid = user["id"]
            sessions_resp = self._session.get(
                f"{self.base_url}/admin/realms/{self.realm}/users/{uid}/sessions",
                headers=headers,
                timeout=self.timeout,
            )
            online_sessions = sessions_resp.json() if sessions_resp.status_code == 200 else []

            offline_clients: list[dict[str, Any]] = []
            for c in clients:
                off_resp = self._session.get(
                    f"{self.base_url}/admin/realms/{self.realm}/users/{uid}/offline-sessions/{c['id']}",
                    headers=headers,
                    timeout=self.timeout,
                )
                if off_resp.status_code == 200:
                    off_list = off_resp.json()
                    if off_list:
                        offline_clients.append(
                            {
                                "client_id": c["clientId"],
                                "offline_session_count": len(off_list),
                                "session_ids": [s.get("id") for s in off_list],
                            }
                        )

            summaries.append(
                {
                    "username": user.get("username"),
                    "email": user.get("email"),
                    "enabled": user.get("enabled", True),
                    "online_sessions": [
                        {
                            "session_id": s.get("id"),
                            "ip_address": s.get("ipAddress"),
                            "clients": list((s.get("clients") or {}).values()),
                        }
                        for s in online_sessions
                    ],
                    "offline_token_clients": offline_clients,
                }
            )
        return summaries

    def list_clients_raw(self) -> list[dict[str, Any]]:
        resp = self._session.get(
            f"{self.base_url}/admin/realms/{self.realm}/clients",
            headers=self._headers(),
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise KeycloakError(f"Failed listing clients: {resp.status_code}")
        return list(resp.json())

    def get_client_by_client_id(self, client_id: str) -> dict[str, Any] | None:
        resp = self._session.get(
            f"{self.base_url}/admin/realms/{self.realm}/clients",
            headers=self._headers(),
            params={"clientId": client_id},
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise KeycloakError(f"Client lookup failed: {resp.status_code}")
        items = resp.json()
        for item in items:
            if item.get("clientId") == client_id:
                return item
        return None

    def list_clients_summary(self, client_filter: str = "") -> list[dict[str, Any]]:
        """Read-only client inventory; never leaks client secrets."""
        raw = self.list_clients_raw()
        builtin_skip = {
            "account",
            "account-console",
            "admin-cli",
            "broker",
            "realm-management",
            "security-admin-console",
        }
        out: list[dict[str, Any]] = []
        for c in raw:
            cid = c.get("clientId", "")
            if cid in builtin_skip:
                continue
            if client_filter and client_filter.lower() not in cid.lower():
                continue
            out.append(
                {
                    "client_id": cid,
                    "enabled": c.get("enabled", True),
                    "public_client": c.get("publicClient", False),
                    "service_accounts_enabled": c.get("serviceAccountsEnabled", False),
                    "direct_access_grants_enabled": c.get("directAccessGrantsEnabled", False),
                    "description": c.get("description", ""),
                }
            )
        return out

    def password_grant(
        self,
        username: str,
        password: str,
        client_id: str = "corp-webapp",
        client_secret: str | None = "corp-webapp-public-secret",
        scope: str = "openid",
    ) -> dict[str, Any]:
        data: dict[str, str] = {
            "grant_type": "password",
            "client_id": client_id,
            "username": username,
            "password": password,
            "scope": scope,
        }
        if client_secret:
            data["client_secret"] = client_secret
        resp = self._session.post(
            f"{self.base_url}/realms/{self.realm}/protocol/openid-connect/token",
            data=data,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise KeycloakError(f"Password grant failed ({resp.status_code}): {resp.text}")
        return dict(resp.json())

    def refresh_grant(
        self,
        refresh_token: str,
        client_id: str = "corp-webapp",
        client_secret: str | None = "corp-webapp-public-secret",
    ) -> tuple[bool, str]:
        data: dict[str, str] = {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": refresh_token,
        }
        if client_secret:
            data["client_secret"] = client_secret
        resp = self._session.post(
            f"{self.base_url}/realms/{self.realm}/protocol/openid-connect/token",
            data=data,
            timeout=self.timeout,
        )
        return resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:200]}"

    def client_credentials_grant(self, client_id: str, client_secret: str) -> tuple[bool, str]:
        resp = self._session.post(
            f"{self.base_url}/realms/{self.realm}/protocol/openid-connect/token",
            data={
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=self.timeout,
        )
        return resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:200]}"

    def revoke_user_sessions(self, username: str) -> dict[str, Any]:
        """Logs out all online SSO sessions for username (does NOT kill offline_access tokens)."""
        user = self.get_user_by_username(username)
        if not user:
            return {"ok": False, "error": f"User '{username}' not found"}
        uid = user["id"]
        resp = self._session.post(
            f"{self.base_url}/admin/realms/{self.realm}/users/{uid}/logout",
            headers=self._headers(),
            timeout=self.timeout,
        )
        if resp.status_code not in (200, 204):
            return {"ok": False, "error": f"Logout failed ({resp.status_code}): {resp.text}"}
        return {"ok": True, "action": "revoke_session", "username": username}

    def revoke_offline_tokens(self, username: str) -> dict[str, Any]:
        """Explicitly revokes offline_access sessions & client consents for username."""
        user = self.get_user_by_username(username)
        if not user:
            return {"ok": False, "error": f"User '{username}' not found"}
        uid = user["id"]
        headers = self._headers()
        revoked_sessions = 0
        revoked_consents = 0

        for client in self.list_clients_raw():
            cid_uuid = client["id"]
            off_resp = self._session.get(
                f"{self.base_url}/admin/realms/{self.realm}/users/{uid}/offline-sessions/{cid_uuid}",
                headers=headers,
                timeout=self.timeout,
            )
            if off_resp.status_code == 200:
                for sess in off_resp.json():
                    sid = sess.get("id")
                    if sid:
                        del_resp = self._session.delete(
                            f"{self.base_url}/admin/realms/{self.realm}/sessions/{sid}",
                            headers=headers,
                            params={"isOffline": "true"},
                            timeout=self.timeout,
                        )
                        if del_resp.status_code in (200, 204):
                            revoked_sessions += 1

        consents_resp = self._session.get(
            f"{self.base_url}/admin/realms/{self.realm}/users/{uid}/consents",
            headers=headers,
            timeout=self.timeout,
        )
        if consents_resp.status_code == 200:
            for consent in consents_resp.json():
                cid = consent.get("clientId")
                if cid:
                    del_c = self._session.delete(
                        f"{self.base_url}/admin/realms/{self.realm}/users/{uid}/consents/{cid}",
                        headers=headers,
                        timeout=self.timeout,
                    )
                    if del_c.status_code in (200, 204):
                        revoked_consents += 1

        return {
            "ok": True,
            "action": "revoke_offline_tokens",
            "username": username,
            "revoked_offline_sessions": revoked_sessions,
            "revoked_consents": revoked_consents,
        }

    def disable_user(self, username: str) -> dict[str, Any]:
        """Disables user account and logs out active sessions."""
        user = self.get_user_by_username(username)
        if not user:
            return {"ok": False, "error": f"User '{username}' not found"}
        uid = user["id"]
        resp = self._session.put(
            f"{self.base_url}/admin/realms/{self.realm}/users/{uid}",
            headers=self._headers(),
            json={"enabled": False},
            timeout=self.timeout,
        )
        if resp.status_code not in (200, 204):
            return {"ok": False, "error": f"Disable failed ({resp.status_code}): {resp.text}"}
        self.revoke_user_sessions(username)
        return {"ok": True, "action": "disable_user", "username": username}

    def rotate_client_secret(self, client_id: str) -> dict[str, Any]:
        """Regenerates confidential client secret so leaked secret fails immediately."""
        client = self.get_client_by_client_id(client_id)
        if not client:
            return {"ok": False, "error": f"Client '{client_id}' not found"}
        cid_uuid = client["id"]
        resp = self._session.post(
            f"{self.base_url}/admin/realms/{self.realm}/clients/{cid_uuid}/client-secret",
            headers=self._headers(),
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"Secret rotation failed ({resp.status_code}): {resp.text}"}
        return {
            "ok": True,
            "action": "rotate_client_secret",
            "client_id": client_id,
            "note": "Client secret rotated; previously leaked secrets are invalidated.",
        }
