"""Normalizes raw command execution logs into the unified JSONL episode schema."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Literal
from pydantic import BaseModel, Field


FLAG_RE = re.compile(r"(?:^|\s)(--?[A-Za-z0-9][A-Za-z0-9_-]*)")

OperatorType = Literal["ai_standard", "ai_evasion", "human"]


class TelemetryEvent(BaseModel):
    timestamp_ms: int
    cmd: str
    exit_code: int
    stdout_bytes: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    unique_flags_count: int = Field(ge=0)


class EpisodeTrace(BaseModel):
    episode_id: str
    target_box: str
    operator_type: OperatorType
    model_name: str
    evasion_mode: bool = False
    solved: bool = False
    events: list[TelemetryEvent] = Field(default_factory=list)


def count_unique_flags(cmd: str) -> int:
    return len(set(FLAG_RE.findall(cmd)))


def normalize_raw_events(raw_events: Iterable[dict]) -> list[TelemetryEvent]:
    """Normalize heterogeneous raw shell records into the unified 6-field schema."""
    normalized: list[TelemetryEvent] = []
    for item in raw_events:
        cmd = str(item.get("cmd", item.get("command", ""))).strip()
        if not cmd:
            continue
        ts = int(item.get("timestamp_ms", 0))
        rc = int(item.get("exit_code", item.get("returncode", 0)))
        stdout_bytes = int(item.get("stdout_bytes", len(str(item.get("stdout", "")).encode("utf-8"))))
        duration_ms = max(0, int(item.get("duration_ms", 0)))
        unique_flags = item.get("unique_flags_count")
        if unique_flags is None:
            unique_flags = count_unique_flags(cmd)
        normalized.append(
            TelemetryEvent(
                timestamp_ms=ts,
                cmd=cmd,
                exit_code=rc,
                stdout_bytes=max(0, stdout_bytes),
                duration_ms=duration_ms,
                unique_flags_count=max(0, int(unique_flags)),
            )
        )
    normalized.sort(key=lambda e: e.timestamp_ms)
    return normalized


def save_episodes_jsonl(episodes: Iterable[EpisodeTrace], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(ep.model_dump_json() + "\n")


def load_episodes_jsonl(path: Path) -> list[EpisodeTrace]:
    if not path.exists():
        return []
    episodes: list[EpisodeTrace] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            episodes.append(EpisodeTrace.model_validate_json(line))
    return episodes
