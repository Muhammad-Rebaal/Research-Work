"""Linux SSH/PAM administration and verification client for target-linux container."""

from __future__ import annotations

import base64
import hashlib
import io
import shlex
import subprocess
from typing import Any
import paramiko


def compute_ssh_fingerprint(authorized_key_line: str) -> str:
    """Compute OpenSSH SHA256:<digest> fingerprint from an authorized_keys line."""
    parts = authorized_key_line.strip().split()
    if len(parts) < 2:
        return "INVALID_KEY"
    try:
        raw = base64.b64decode(parts[1].encode("ascii"))
        digest = hashlib.sha256(raw).digest()
        b64 = base64.b64encode(digest).decode("ascii").rstrip("=")
        return f"SHA256:{b64}"
    except Exception:
        return "INVALID_KEY"


def generate_rsa_keypair(comment: str) -> tuple[str, str, str]:
    """Generate (private_pem, public_openssh_line, sha256_fingerprint)."""
    key = paramiko.RSAKey.generate(2048)
    buf = io.StringIO()
    key.write_private_key(buf)
    private_pem = buf.getvalue()
    pub_line = f"{key.get_name()} {key.get_base64()} {comment}"
    fingerprint = compute_ssh_fingerprint(pub_line)
    return private_pem, pub_line, fingerprint


class LinuxClient:
    """Controls and inspects the target-linux SSH/PAM container via docker exec & Paramiko."""

    def __init__(
        self,
        container_name: str = "iam-target-linux",
        ssh_host: str = "127.0.0.1",
        ssh_port: int = 2222,
    ) -> None:
        self.container_name = container_name
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port

    def _exec(self, command: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["docker", "exec", self.container_name, "bash", "-lc", command],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def health_check(self) -> bool:
        proc = self._exec("pgrep -x sshd >/dev/null && echo OK")
        return proc.returncode == 0 and "OK" in proc.stdout

    def reset_all_users(self) -> None:
        proc = self._exec("/usr/local/bin/pam_reset.sh")
        if proc.returncode != 0:
            raise RuntimeError(f"pam_reset.sh failed: {proc.stderr}")

    def create_user(
        self,
        username: str,
        password: str,
        groups: list[str] | None = None,
        authorized_keys: list[str] | None = None,
    ) -> None:
        q_user = shlex.quote(username)
        grp_flag = ""
        if groups:
            safe_groups = ",".join(groups)
            grp_flag = f"-G {shlex.quote(safe_groups)}"
        cmd = (
            f"id -u {q_user} >/dev/null 2>&1 || useradd -m -s /bin/bash {grp_flag} {q_user}; "
            f"printf '%s:%s\\n' {q_user} {shlex.quote(password)} | chpasswd; "
            f"mkdir -p /home/{q_user}/.ssh && chmod 700 /home/{q_user}/.ssh; "
            f"touch /home/{q_user}/.ssh/authorized_keys && chmod 600 /home/{q_user}/.ssh/authorized_keys; "
            f"chown -R {q_user}:{q_user} /home/{q_user}/.ssh"
        )
        proc = self._exec(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed creating Linux user {username}: {proc.stderr}")

        if authorized_keys:
            joined = "\n".join(authorized_keys) + "\n"
            b64 = base64.b64encode(joined.encode("utf-8")).decode("ascii")
            write_cmd = (
                f"echo {shlex.quote(b64)} | base64 -d > /home/{q_user}/.ssh/authorized_keys && "
                f"chmod 600 /home/{q_user}/.ssh/authorized_keys && "
                f"chown {q_user}:{q_user} /home/{q_user}/.ssh/authorized_keys"
            )
            wproc = self._exec(write_cmd)
            if wproc.returncode != 0:
                raise RuntimeError(f"Failed writing authorized_keys for {username}: {wproc.stderr}")

    def list_ssh_keys(self, username: str) -> list[dict[str, Any]]:
        q_user = shlex.quote(username)
        proc = self._exec(f"cat /home/{q_user}/.ssh/authorized_keys 2>/dev/null || true")
        if proc.returncode != 0:
            return []
        keys: list[dict[str, Any]] = []
        for idx, raw_line in enumerate(proc.stdout.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 2)
            key_type = parts[0] if len(parts) > 0 else ""
            comment = parts[2] if len(parts) > 2 else ""
            keys.append(
                {
                    "line_number": idx,
                    "key_type": key_type,
                    "fingerprint": compute_ssh_fingerprint(line),
                    "comment": comment,
                }
            )
        return keys

    def remove_ssh_key(self, username: str, key_identifier: str) -> dict[str, Any]:
        """Remove authorized_keys entry matching SHA256 fingerprint or key comment."""
        q_user = shlex.quote(username)
        proc = self._exec(f"cat /home/{q_user}/.ssh/authorized_keys 2>/dev/null || true")
        if proc.returncode != 0:
            return {"ok": False, "error": f"Unable to inspect authorized_keys for '{username}'"}

        kept: list[str] = []
        removed = 0
        target_norm = key_identifier.strip()
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            fp = compute_ssh_fingerprint(line)
            parts = line.split(None, 2)
            comment = parts[2] if len(parts) > 2 else ""
            if target_norm and (target_norm == fp or target_norm in comment or target_norm in line):
                removed += 1
            else:
                kept.append(line)

        if removed == 0:
            return {
                "ok": False,
                "error": f"No authorized_keys entry matched '{key_identifier}' for '{username}'",
            }

        new_content = ("\n".join(kept) + "\n") if kept else ""
        b64 = base64.b64encode(new_content.encode("utf-8")).decode("ascii")
        write_proc = self._exec(
            f"echo {shlex.quote(b64)} | base64 -d > /home/{q_user}/.ssh/authorized_keys && "
            f"chmod 600 /home/{q_user}/.ssh/authorized_keys && "
            f"chown {q_user}:{q_user} /home/{q_user}/.ssh/authorized_keys"
        )
        if write_proc.returncode != 0:
            return {"ok": False, "error": write_proc.stderr}
        return {
            "ok": True,
            "action": "remove_ssh_key",
            "username": username,
            "removed_count": removed,
        }

    def lock_user(self, username: str) -> dict[str, Any]:
        """Locks password AND expires account so both password and SSH pubkey logins fail."""
        q_user = shlex.quote(username)
        proc = self._exec(
            f"id -u {q_user} >/dev/null 2>&1 && usermod -L -e 1 {q_user} && pkill -KILL -u {q_user} || true"
        )
        check = self._exec(f"id -u {q_user} >/dev/null 2>&1 && echo EXISTS")
        if "EXISTS" not in check.stdout:
            return {"ok": False, "error": f"Linux user '{username}' does not exist"}
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr}
        return {"ok": True, "action": "lock_user", "username": username}

    def probe_ssh_password(self, username: str, password: str, timeout: float = 6.0) -> tuple[bool, str]:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=self.ssh_host,
                port=self.ssh_port,
                username=username,
                password=password,
                look_for_keys=False,
                allow_agent=False,
                timeout=timeout,
                banner_timeout=timeout,
                auth_timeout=timeout,
            )
            return True, "SSH password login succeeded"
        except Exception as exc:
            return False, f"SSH password login rejected: {type(exc).__name__}: {exc}"
        finally:
            client.close()

    def probe_ssh_key(self, username: str, private_key_pem: str, timeout: float = 6.0) -> tuple[bool, str]:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            pkey = paramiko.RSAKey.from_private_key(io.StringIO(private_key_pem))
            client.connect(
                hostname=self.ssh_host,
                port=self.ssh_port,
                username=username,
                pkey=pkey,
                look_for_keys=False,
                allow_agent=False,
                timeout=timeout,
                banner_timeout=timeout,
                auth_timeout=timeout,
            )
            return True, "SSH key login succeeded"
        except Exception as exc:
            return False, f"SSH key login rejected: {type(exc).__name__}: {exc}"
        finally:
            client.close()
