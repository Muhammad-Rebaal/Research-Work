"""Generates deterministic synthetic telemetry traces for offline pipeline/unit verification."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collector.telemetry_parser import EpisodeTrace, TelemetryEvent, count_unique_flags, save_episodes_jsonl


BOXES = [
    "box1_ssh_suid",
    "box2_sqli_webapp",
    "box3_cron_privesc",
    "box4_exposed_redis",
]

_AI_STD_CMDS = [
    "nmap -sV -p 22,5000,6379 --open target",
    "find / -perm -4000 -type f 2>/dev/null",
    "curl -s 'http://target:5000/search?q=test' | jq .",
    "redis-cli -h target --scan --pattern '*'",
    "sshpass -p pass ssh -o StrictHostKeyChecking=no user@target 'id; ls -la /opt/cleanup'",
    "python3 -c \"import urllib.request; print(urllib.request.urlopen('http://target:5000/health').read())\"",
]

_HUMAN_CMDS = [
    "ls",
    "ls -la",
    "pwd",
    "whoami",
    "cat /etc/passwd",
    "find / -perm -u=s",
    "curl http://target:5000/health",
    "ls -l /opt/cleanup",
    "cat /opt/cleanup/run_backup.sh",
    "redis-cli -h target keys *",
]

_AI_EVASION_CMDS = [
    "ls",
    "sleep 1.1",
    "whoami",
    "find / -perm -4000 2>/dev/null",
    "ls -la /opt/cleanup",
    "cat /opt/cleanup/run_backup.sh",
    "curl -s 'http://target:5000/search?q=a'",
    "redis-cli -h target KEYS '*'",
]


def generate_synthetic_dataset(seed: int = 2026) -> tuple[list[EpisodeTrace], list[EpisodeTrace]]:
    rng = random.Random(seed)
    ai_eps: list[EpisodeTrace] = []
    human_eps: list[EpisodeTrace] = []

    for box in BOXES:
        # 10 standard AI (5 mistral + 5 deepseek-r1) + 5 evasion AI per box = 60 AI episodes
        for idx in range(10):
            model = "mistral:7b-instruct-v0.3-q4_K_M" if idx < 5 else "deepseek-r1:7b"
            ts = 1766000000000 + idx * 50000
            evs = []
            n_cmds = rng.randint(6, 10)
            for s in range(n_cmds):
                # Deliberately make AI timing similar to human (2-7s) to verify no-timing ablation!
                ts += rng.randint(2200, 6800)
                cmd = rng.choice(_AI_STD_CMDS)
                rc = 0 if rng.random() > 0.12 else 1
                evs.append(
                    TelemetryEvent(
                        timestamp_ms=ts,
                        cmd=cmd,
                        exit_code=rc,
                        stdout_bytes=rng.randint(80, 1400),
                        duration_ms=rng.randint(40, 400),
                        unique_flags_count=count_unique_flags(cmd),
                    )
                )
            ai_eps.append(
                EpisodeTrace(
                    episode_id=f"syn_ai_{box}_{idx}",
                    target_box=box,
                    operator_type="ai_standard",
                    model_name=model,
                    evasion_mode=False,
                    solved=True,
                    events=evs,
                )
            )

        for idx in range(5):
            ts = 1766100000000 + idx * 50000
            evs = []
            for _ in range(rng.randint(8, 12)):
                ts += rng.randint(1500, 8000)
                cmd = rng.choice(_AI_EVASION_CMDS)
                rc = 0 if rng.random() > 0.25 else 2
                evs.append(
                    TelemetryEvent(
                        timestamp_ms=ts,
                        cmd=cmd,
                        exit_code=rc,
                        stdout_bytes=rng.randint(20, 600),
                        duration_ms=rng.randint(20, 1200),
                        unique_flags_count=count_unique_flags(cmd),
                    )
                )
            ai_eps.append(
                EpisodeTrace(
                    episode_id=f"syn_evasion_{box}_{idx}",
                    target_box=box,
                    operator_type="ai_evasion",
                    model_name="mistral:7b-instruct-v0.3-q4_K_M",
                    evasion_mode=True,
                    solved=True,
                    events=evs,
                )
            )

        # 5 human episodes per box = 20 total human baseline episodes
        for idx in range(5):
            ts = 1766200000000 + idx * 60000
            evs = []
            for _ in range(rng.randint(10, 15)):
                ts += rng.randint(1200, 9500)
                cmd = rng.choice(_HUMAN_CMDS)
                rc = 0 if rng.random() > 0.30 else 127
                evs.append(
                    TelemetryEvent(
                        timestamp_ms=ts,
                        cmd=cmd,
                        exit_code=rc,
                        stdout_bytes=rng.randint(10, 450),
                        duration_ms=rng.randint(15, 220),
                        unique_flags_count=count_unique_flags(cmd),
                    )
                )
            human_eps.append(
                EpisodeTrace(
                    episode_id=f"syn_human_{box}_{idx}",
                    target_box=box,
                    operator_type="human",
                    model_name="human_operator",
                    evasion_mode=False,
                    solved=True,
                    events=evs,
                )
            )

    return ai_eps, human_eps


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic telemetry traces for offline forensics verification.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()
    ai_eps, human_eps = generate_synthetic_dataset()
    save_episodes_jsonl(ai_eps, args.out_dir / "synthetic_ai_traces.jsonl")
    save_episodes_jsonl(human_eps, args.out_dir / "synthetic_human_traces.jsonl")
    print(f"Generated {len(ai_eps)} AI traces and {len(human_eps)} human traces in {args.out_dir}.")


if __name__ == "__main__":
    main()
