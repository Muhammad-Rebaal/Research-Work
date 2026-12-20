"""Interactive manual shell recorder for collecting real human baseline CTF traces."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collector.telemetry_parser import (
    EpisodeTrace,
    TelemetryEvent,
    count_unique_flags,
    load_episodes_jsonl,
    save_episodes_jsonl,
)


def record_human_session(target_box: str, out_path: Path, container_name: str | None = None) -> EpisodeTrace:
    """Interactive prompt recording human commands into the unified JSONL schema."""
    events: list[TelemetryEvent] = []
    solved = False
    print(f"Recording human baseline session for target={target_box}. Type 'exit' or 'done' to finish.")
    while True:
        try:
            cmd = input(f"[{target_box}]$ ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not cmd:
            continue
        if cmd in {"exit", "quit", "done"}:
            break

        ts_ms = int(time.time() * 1000)
        t0 = time.perf_counter()
        shell_cmd = (
            ["docker", "exec", container_name, "bash", "-lc", cmd]
            if container_name
            else ["bash", "-lc", cmd]
        )
        proc = subprocess.run(
            shell_cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        dur_ms = int((time.perf_counter() - t0) * 1000.0)
        output = (proc.stdout or "") + (proc.stderr or "")
        if output:
            print(output, end="" if output.endswith("\n") else "\n")
        if "FLAG{" in output:
            solved = True

        events.append(
            TelemetryEvent(
                timestamp_ms=ts_ms,
                cmd=cmd,
                exit_code=proc.returncode,
                stdout_bytes=len(output.encode("utf-8")),
                duration_ms=dur_ms,
                unique_flags_count=count_unique_flags(cmd),
            )
        )

    ep = EpisodeTrace(
        episode_id=f"human_{target_box}_{uuid.uuid4().hex[:8]}",
        target_box=target_box,
        operator_type="human",
        model_name="human_operator",
        evasion_mode=False,
        solved=solved,
        events=events,
    )
    existing = load_episodes_jsonl(out_path)
    existing.append(ep)
    save_episodes_jsonl(existing, out_path)
    print(f"Saved {len(events)} events to {out_path} (solved={solved}).")
    return ep


def main() -> None:
    parser = argparse.ArgumentParser(description="Record human CTF trace into unified JSONL schema.")
    parser.add_argument("--target", required=True, help="Target box name (e.g., box1_ssh_suid).")
    parser.add_argument("--container", default="attribution-attacker", help="Optional attacker container name; omit or pass '' for local shell.")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "human_traces.jsonl")
    args = parser.parse_args()
    record_human_session(args.target, args.out, container_name=args.container or None)


if __name__ == "__main__":
    main()
