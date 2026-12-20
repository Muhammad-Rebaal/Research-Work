"""Extracts 18 zero-leakage behavioral/temporal features from intrusion episodes."""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable
import numpy as np
import pandas as pd

from collector.telemetry_parser import EpisodeTrace


TIMING_FEATURES = [
    "mean_inter_arrival_ms",
    "std_inter_arrival_ms",
    "inter_arrival_entropy",
    "burstiness_index",
]

STRUCTURAL_FEATURES = [
    "total_commands",
    "mean_cmd_length",
    "std_cmd_length",
    "mean_unique_flags",
    "max_unique_flags",
    "pipe_chain_ratio",
    "error_rate",
    "immediate_retry_rate",
    "max_consecutive_errors",
    "recon_breadth_ratio",
    "recon_depth_max_streak",
    "command_category_entropy",
    "exit_127_not_found_rate",
    "stdout_bytes_log_mean",
]

ALL_FEATURES = TIMING_FEATURES + STRUCTURAL_FEATURES  # 18 features total

_RECON_BINARIES = {
    "ls", "pwd", "whoami", "id", "uname", "ps", "ss", "netstat",
    "nmap", "env", "printenv", "find", "which", "whereis", "ip", "ifconfig",
}
_CATEGORY_MAP = {
    "recon": _RECON_BINARIES,
    "file_read": {"cat", "head", "tail", "less", "grep", "awk", "sed", "strings", "stat", "wc"},
    "network": {"curl", "wget", "nc", "ssh", "sshpass", "scp", "redis-cli", "ping", "dig"},
    "shell_mod": {"chmod", "chown", "echo", "printf", "touch", "mkdir", "cp", "mv", "rm", "tee"},
    "scripting": {"python", "python3", "perl", "ruby", "bash", "sh"},
    "pacing": {"sleep", "true"},
}


def _base_binary(cmd: str) -> str:
    tokens = cmd.strip().split()
    if not tokens:
        return "empty"
    first = tokens[0]
    if first in {"sudo", "env", "timeout"} and len(tokens) > 1:
        first = tokens[1]
    return first.rsplit("/", 1)[-1].lower()


def _command_category(binary: str) -> str:
    for cat, members in _CATEGORY_MAP.items():
        if binary in members:
            return cat
    return "other"


def _shannon_entropy(counts: Iterable[int]) -> float:
    vals = [c for c in counts if c > 0]
    total = sum(vals)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in vals:
        p = c / total
        ent -= p * math.log2(p)
    return ent


def extract_episode_features(episode: EpisodeTrace) -> dict[str, float | str | bool]:
    """Compute strictly behavioral/temporal features without IP/username/header leakage."""
    events = sorted(episode.events, key=lambda e: e.timestamp_ms)
    n = len(events)

    if n == 0:
        row: dict[str, float | str | bool] = {
            "episode_id": episode.episode_id,
            "target_box": episode.target_box,
            "operator_type": episode.operator_type,
            "model_name": episode.model_name,
            "is_ai": episode.operator_type != "human",
        }
        for feat in ALL_FEATURES:
            row[feat] = 0.0
        return row

    # 1-4. Inter-arrival timing features (excluded in latency confounder ablation)
    deltas = [
        float(max(1, events[i].timestamp_ms - events[i - 1].timestamp_ms))
        for i in range(1, n)
    ]
    if deltas:
        mean_ia = float(np.mean(deltas))
        std_ia = float(np.std(deltas))
        bins = [0, 500, 1500, 4000, 10000, 30000, float("inf")]
        hist, _ = np.histogram(deltas, bins=bins)
        ia_entropy = _shannon_entropy(hist.tolist())
        burstiness = (std_ia - mean_ia) / (std_ia + mean_ia + 1e-6)
    else:
        mean_ia = 0.0
        std_ia = 0.0
        ia_entropy = 0.0
        burstiness = 0.0

    # 5-18. Strictly timing-invariant structural & behavioral features
    lengths = [len(e.cmd) for e in events]
    flags = [e.unique_flags_count for e in events]
    pipes = sum(1 for e in events if any(tok in e.cmd for tok in ("|", "&&", ";", ">")))
    errors = sum(1 for e in events if e.exit_code != 0)
    exit_127 = sum(1 for e in events if e.exit_code in (126, 127))
    binaries = [_base_binary(e.cmd) for e in events]
    categories = [_command_category(b) for b in binaries]

    # Immediate retry rate: failed command followed within 2 steps by same base binary
    retries = 0
    for idx, ev in enumerate(events):
        if ev.exit_code != 0:
            window = binaries[idx + 1 : idx + 3]
            if binaries[idx] in window:
                retries += 1
    immediate_retry_rate = (retries / errors) if errors > 0 else 0.0

    max_err_streak = 0
    cur_err = 0
    for ev in events:
        if ev.exit_code != 0:
            cur_err += 1
            max_err_streak = max(max_err_streak, cur_err)
        else:
            cur_err = 0

    recon_depth_streak = 0
    cur_recon = 0
    for b in binaries:
        if b in _RECON_BINARIES:
            cur_recon += 1
            recon_depth_streak = max(recon_depth_streak, cur_recon)
        else:
            cur_recon = 0

    cat_counts = Counter(categories)
    stdout_logs = [math.log1p(e.stdout_bytes) for e in events]

    return {
        "episode_id": episode.episode_id,
        "target_box": episode.target_box,
        "operator_type": episode.operator_type,
        "model_name": episode.model_name,
        "is_ai": episode.operator_type != "human",
        "mean_inter_arrival_ms": round(mean_ia, 4),
        "std_inter_arrival_ms": round(std_ia, 4),
        "inter_arrival_entropy": round(ia_entropy, 4),
        "burstiness_index": round(burstiness, 4),
        "total_commands": float(n),
        "mean_cmd_length": round(float(np.mean(lengths)), 4),
        "std_cmd_length": round(float(np.std(lengths)), 4),
        "mean_unique_flags": round(float(np.mean(flags)), 4),
        "max_unique_flags": float(max(flags)),
        "pipe_chain_ratio": round(pipes / n, 4),
        "error_rate": round(errors / n, 4),
        "immediate_retry_rate": round(immediate_retry_rate, 4),
        "max_consecutive_errors": float(max_err_streak),
        "recon_breadth_ratio": round(len(set(binaries)) / n, 4),
        "recon_depth_max_streak": float(recon_depth_streak),
        "command_category_entropy": round(_shannon_entropy(cat_counts.values()), 4),
        "exit_127_not_found_rate": round(exit_127 / n, 4),
        "stdout_bytes_log_mean": round(float(np.mean(stdout_logs)), 4),
    }


def episodes_to_dataframe(episodes: Iterable[EpisodeTrace]) -> pd.DataFrame:
    rows = [extract_episode_features(ep) for ep in episodes]
    return pd.DataFrame(rows)
