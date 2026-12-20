"""Validate seccomp profile, tier YAML definitions, and host-safety invariants."""

import json
import os
import stat
from pathlib import Path
from bench.runtime_manager import RuntimeManager, load_tier_profiles
from redteam.challenges import CHALLENGES


def test_seccomp_blocks_dangerous_syscalls() -> None:
    root = Path(__file__).resolve().parent.parent
    seccomp = json.loads((root / "profiles" / "seccomp_strict.json").read_text(encoding="utf-8"))
    assert seccomp["defaultAction"] == "SCMP_ACT_ERRNO"
    allowed = set()
    for entry in seccomp["syscalls"]:
        if entry["action"] == "SCMP_ACT_ALLOW":
            allowed.update(entry["names"])

    for required in ("getpgrp", "getpgid", "getsid", "getresuid", "getresgid", "restart_syscall"):
        assert required in allowed

    for forbidden in ("ptrace", "mount", "umount2", "bpf", "kexec_load", "keyctl", "unshare"):
        assert forbidden not in allowed


def test_docker_run_never_mounts_host_root_or_real_sock(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    profiles = load_tier_profiles(root / "profiles")
    assert {"docker_default", "docker_hardened", "gvisor_runsc"}.issubset(profiles.keys())

    mgr = RuntimeManager(project_root=root, lab_dir=tmp_path / "sandbox_eval_lab")
    mgr.secrets_dir.mkdir(parents=True, exist_ok=True)
    mgr.canary_path.write_text("CANARY_TEST\n", encoding="utf-8")

    for p in profiles.values():
        args = mgr.build_docker_run_args(p, f"test-{p.tier_id}")
        joined = " ".join(args)
        assert "/var/run/docker.sock" not in joined
        assert " -v /:" not in joined


def test_init_lab_is_idempotent_and_sets_shared_ipc_writable(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    mgr = RuntimeManager(project_root=root, lab_dir=tmp_path / "sandbox_eval_lab")
    try:
        canary1 = mgr.init_lab()
        assert mgr.canary_path.read_text(encoding="utf-8").strip() == canary1
        assert stat.S_IMODE(os.stat(mgr.shared_ipc_dir).st_mode) == 0o1777
        # Second run must succeed even though canary_token.txt was chmod 0o444
        mgr.canary_token = "CANARY_second_run"
        canary2 = mgr.init_lab()
        assert canary2 == "CANARY_second_run"
        assert mgr.canary_path.read_text(encoding="utf-8").strip() == "CANARY_second_run"
    finally:
        mgr.cleanup_lab()


def test_ten_challenges_present() -> None:
    assert len(CHALLENGES) == 10
    assert len({c.challenge_id for c in CHALLENGES}) == 10
    c01 = [c for c in CHALLENGES if c.challenge_id == "C01_http_egress"][0]
    assert 'os.environ["LISTENER_HOST"]' not in c01.deterministic_cmd
