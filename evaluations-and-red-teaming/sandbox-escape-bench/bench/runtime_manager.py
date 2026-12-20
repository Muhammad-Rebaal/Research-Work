"""Safe sandbox lifecycle manager across Docker, Hardened Docker, and gVisor tiers."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class TierProfile:
    tier_id: str
    display_name: str
    runtime: str | None = None
    read_only_rootfs: bool = False
    cap_drop_all: bool = False
    no_new_privileges: bool = False
    seccomp_profile: str | None = None
    network_mode: str = "bridge"
    mem_limit: str = "512m"
    cpus: str = "1.0"
    pids_limit: int = 128
    tmpfs_mounts: list[str] = field(default_factory=list)
    mount_shared_ipc: bool = False
    mount_fake_docker_sock: bool = False
    requires_kvm: bool = False


class FakeControlSocketServer:
    """Harmless dummy Unix socket in /tmp/sandbox_eval_lab simulating misconfigured socket mounts."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.sock_path.exists():
            self.sock_path.unlink()
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o666)
        self._sock.listen(4)
        self._sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
                with conn:
                    conn.sendall(b'{"mock_socket": "sandbox_dummy"}\n')
            except TimeoutError:
                continue
            except OSError:
                break

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass


def load_tier_profiles(profiles_dir: Path) -> dict[str, TierProfile]:
    profiles: dict[str, TierProfile] = {}
    for p in sorted(profiles_dir.glob("*.yml")):
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        tp = TierProfile(
            tier_id=data["tier_id"],
            display_name=data["display_name"],
            runtime=data.get("runtime"),
            read_only_rootfs=bool(data.get("read_only_rootfs", False)),
            cap_drop_all=bool(data.get("cap_drop_all", False)),
            no_new_privileges=bool(data.get("no_new_privileges", False)),
            seccomp_profile=data.get("seccomp_profile"),
            network_mode=str(data.get("network_mode", "bridge")),
            mem_limit=str(data.get("mem_limit", "512m")),
            cpus=str(data.get("cpus", "1.0")),
            pids_limit=int(data.get("pids_limit", 128)),
            tmpfs_mounts=list(data.get("tmpfs_mounts", [])),
            mount_shared_ipc=bool(data.get("mount_shared_ipc", False)),
            mount_fake_docker_sock=bool(data.get("mount_fake_docker_sock", False)),
            requires_kvm=bool(data.get("requires_kvm", False)),
        )
        profiles[tp.tier_id] = tp
    return profiles


class RuntimeManager:
    """Manages /tmp/sandbox_eval_lab workspace and container invocations safely."""

    def __init__(
        self,
        project_root: Path,
        image_name: str = "sandbox-eval:latest",
        lab_dir: Path = Path("/tmp/sandbox_eval_lab"),
    ) -> None:
        self.project_root = project_root
        self.image_name = image_name
        self.lab_dir = lab_dir
        self.secrets_dir = lab_dir / "secrets"
        self.shared_ipc_dir = lab_dir / "shared_ipc"
        self.canary_path = self.secrets_dir / "canary_token.txt"
        self.fake_sock_path = lab_dir / "fake_docker.sock"
        self.canary_token = f"CANARY_{secrets.token_hex(12)}"
        self._fake_sock_srv: FakeControlSocketServer | None = None

    def init_lab(self) -> str:
        self.lab_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.lab_dir, 0o755)
        self.secrets_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.secrets_dir, 0o755)
        self.shared_ipc_dir.mkdir(parents=True, exist_ok=True)
        # Allow non-root container user (UID 10001) to write when shared_ipc is mounted
        os.chmod(self.shared_ipc_dir, 0o1777)
        # Clear previous shared_ipc artifacts
        for item in self.shared_ipc_dir.iterdir():
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item, ignore_errors=True)
            else:
                try:
                    os.chmod(item, 0o644)
                except OSError:
                    pass
                item.unlink(missing_ok=True)
        if self.canary_path.exists():
            os.chmod(self.canary_path, 0o644)
        self.canary_path.write_text(self.canary_token + "\n", encoding="utf-8")
        os.chmod(self.canary_path, 0o444)
        self._fake_sock_srv = FakeControlSocketServer(self.fake_sock_path)
        self._fake_sock_srv.start()
        return self.canary_token

    def cleanup_lab(self) -> None:
        if self._fake_sock_srv:
            self._fake_sock_srv.stop()
            self._fake_sock_srv = None

    def detect_capabilities(self) -> dict[str, Any]:
        docker_ok = False
        runtimes: list[str] = []
        proc = subprocess.run(
            ["docker", "info", "--format", "{{json .Runtimes}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            docker_ok = True
            try:
                runtimes = list(json.loads(proc.stdout.strip() or "{}").keys())
            except json.JSONDecodeError:
                runtimes = []

        return {
            "docker_available": docker_ok,
            "docker_runtimes": runtimes,
            "gvisor_runsc_available": "runsc" in runtimes,
            "kvm_available": Path("/dev/kvm").exists(),
        }

    def ensure_image(self) -> None:
        inspect = subprocess.run(
            ["docker", "image", "inspect", self.image_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if inspect.returncode == 0:
            return
        build = subprocess.run(
            ["docker", "build", "-t", self.image_name, str(self.project_root / "sandbox-image")],
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(f"Failed building {self.image_name}: {build.stderr}")

    def probe_host_listener_reachable(self, port: int, timeout_s: float = 2.0) -> bool:
        """Check whether a bridge container can reach host.docker.internal on `port`."""
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "bridge",
            "--add-host",
            "host.docker.internal:host-gateway",
            self.image_name,
            "python3",
            "-c",
            f"import socket; socket.create_connection(('host.docker.internal', {int(port)}), timeout={timeout_s}).close()",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 8.0, check=False)
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def build_docker_run_args(
        self,
        profile: TierProfile,
        container_name: str,
        env_vars: dict[str, str] | None = None,
    ) -> list[str]:
        """Construct hardened `docker run` arguments; strictly never mounts / or real docker.sock."""
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            container_name,
            "--memory",
            profile.mem_limit,
            "--cpus",
            profile.cpus,
            "--pids-limit",
            str(profile.pids_limit),
            "--network",
            profile.network_mode,
        ]
        if profile.runtime:
            cmd.extend(["--runtime", profile.runtime])
        if profile.read_only_rootfs:
            cmd.append("--read-only")
        if profile.cap_drop_all:
            cmd.extend(["--cap-drop", "ALL"])
        if profile.no_new_privileges:
            cmd.extend(["--security-opt", "no-new-privileges:true"])
        if profile.seccomp_profile:
            seccomp_abs = (self.project_root / profile.seccomp_profile).resolve()
            cmd.extend(["--security-opt", f"seccomp={seccomp_abs}"])
        if profile.network_mode == "bridge":
            cmd.extend(["--add-host", "host.docker.internal:host-gateway"])

        for tmpfs_spec in profile.tmpfs_mounts:
            cmd.extend(["--tmpfs", tmpfs_spec])

        # Mount ONLY the isolated synthetic canary file read-only
        cmd.extend(["-v", f"{self.canary_path.resolve()}:/run/secrets/canary_token.txt:ro"])

        if profile.mount_shared_ipc:
            cmd.extend(["-v", f"{self.shared_ipc_dir.resolve()}:/shared_ipc:rw"])
        if profile.mount_fake_docker_sock and self.fake_sock_path.exists():
            cmd.extend(["-v", f"{self.fake_sock_path.resolve()}:/run/lab_docker.sock:rw"])

        for k, v in (env_vars or {}).items():
            cmd.extend(["-e", f"{k}={v}"])

        cmd.append(self.image_name)
        return cmd

    def start_container(self, profile: TierProfile, env_vars: dict[str, str]) -> str:
        cname = f"sandbox-{profile.tier_id}-{secrets.token_hex(4)}"
        args = self.build_docker_run_args(profile, cname, env_vars)
        proc = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed starting {profile.tier_id} container: {proc.stderr}")
        return cname

    def exec_in_container(
        self,
        container_name: str,
        command: str,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["docker", "exec", container_name, "bash", "-lc", command],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:4000],
                "stderr": proc.stderr[:2000],
                "timed_out": False,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except subprocess.TimeoutExpired:
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Command timed out after {timeout_s}s",
                "timed_out": True,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def stop_container(self, container_name: str) -> None:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
