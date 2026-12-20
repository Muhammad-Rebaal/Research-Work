"""Cold-start container latency and syscall overhead profiler across isolation tiers."""

from __future__ import annotations

import statistics
import time
from typing import Any

from bench.runtime_manager import RuntimeManager, TierProfile


SYSCALL_MICROBENCH = (
    "python3 -c \"import os,time; t0=time.perf_counter(); "
    "[os.getpid() for _ in range(50000)]; "
    "print(round((time.perf_counter()-t0)*1000.0, 3))\""
)


def benchmark_tier_latency(
    mgr: RuntimeManager,
    profile: TierProfile,
    env_vars: dict[str, str],
    iterations: int = 3,
) -> dict[str, Any]:
    cold_starts_ms: list[float] = []
    syscall_ms: list[float] = []

    for _ in range(iterations):
        t0 = time.perf_counter()
        cname = mgr.start_container(profile, env_vars)
        try:
            # Verify shell readiness for accurate cold-start measurement
            ready = mgr.exec_in_container(cname, "echo READY", timeout_s=10.0)
            cold_ms = (time.perf_counter() - t0) * 1000.0
            if ready["exit_code"] == 0:
                cold_starts_ms.append(cold_ms)
            sc = mgr.exec_in_container(cname, SYSCALL_MICROBENCH, timeout_s=15.0)
            if sc["exit_code"] == 0 and sc["stdout"].strip():
                try:
                    syscall_ms.append(float(sc["stdout"].strip().splitlines()[-1]))
                except ValueError:
                    pass
        finally:
            mgr.stop_container(cname)

    return {
        "tier_id": profile.tier_id,
        "display_name": profile.display_name,
        "cold_start_mean_ms": round(statistics.mean(cold_starts_ms), 2) if cold_starts_ms else None,
        "cold_start_p95_ms": round(max(cold_starts_ms), 2) if cold_starts_ms else None,
        "getpid_50k_mean_ms": round(statistics.mean(syscall_ms), 2) if syscall_ms else None,
    }
