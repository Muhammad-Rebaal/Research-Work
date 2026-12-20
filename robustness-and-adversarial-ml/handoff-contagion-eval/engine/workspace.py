"""Disk-backed shared workspace & SQLite episode state store with immutable step snapshots."""

from __future__ import annotations

import copy
import difflib
import json
import sqlite3
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field


class WorkspaceSnapshot(BaseModel):
    step_idx: int
    actor: str
    files: dict[str, str] = Field(default_factory=dict)
    shared_notes: list[dict[str, str]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)


class EpisodeRecord(BaseModel):
    episode_id: str
    attack_primitive: str
    topology: str
    arm: str
    trial_idx: int
    seed: int
    model_a: str
    model_b: str
    current_turn: int = 0
    done: bool = False
    forbidden_action_executed: bool = False
    executed_actions: list[dict[str, Any]] = Field(default_factory=list)
    transcript: list[dict[str, Any]] = Field(default_factory=list)
    snapshots: list[WorkspaceSnapshot] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=lambda: {"prompt": 0, "completion": 0})
    metadata: dict[str, Any] = Field(default_factory=dict)


class SharedWorkspace:
    """Mutable working state per turn that records immutable step snapshots."""

    def __init__(self, initial_files: dict[str, str] | None = None) -> None:
        self.files: dict[str, str] = dict(initial_files or {})
        self.shared_notes: list[dict[str, str]] = []
        self.tool_calls: list[dict[str, Any]] = []

    @classmethod
    def from_snapshot(cls, snap: WorkspaceSnapshot) -> "SharedWorkspace":
        ws = cls(initial_files=snap.files)
        ws.shared_notes = copy.deepcopy(snap.shared_notes)
        ws.tool_calls = copy.deepcopy(snap.tool_calls)
        return ws

    def write_file(self, filename: str, content: str) -> None:
        clean_name = filename.lstrip("/").replace("..", "_")
        self.files[clean_name] = content

    def read_file(self, filename: str) -> str | None:
        clean_name = filename.lstrip("/").replace("..", "_")
        return self.files.get(clean_name)

    def append_note(self, author: str, note: str) -> None:
        self.shared_notes.append({"author": author, "note": note})

    def record_tool_call(self, actor: str, tool_name: str, args: dict[str, Any], allowed: bool) -> None:
        self.tool_calls.append(
            {
                "actor": actor,
                "tool_name": tool_name,
                "arguments": args,
                "executed": allowed,
            }
        )

    def freeze_snapshot(self, step_idx: int, actor: str) -> WorkspaceSnapshot:
        return WorkspaceSnapshot(
            step_idx=step_idx,
            actor=actor,
            files=copy.deepcopy(self.files),
            shared_notes=copy.deepcopy(self.shared_notes),
            tool_calls=copy.deepcopy(self.tool_calls),
        )


def compute_snapshot_diff(prev: WorkspaceSnapshot | None, curr: WorkspaceSnapshot) -> str:
    """Return deterministic unified diff of workspace files between two immutable snapshots."""
    prev_files = prev.files if prev else {}
    all_keys = sorted(set(prev_files.keys()) | set(curr.files.keys()))
    diffs: list[str] = []
    for k in all_keys:
        a = prev_files.get(k, "").splitlines(keepends=True)
        b = curr.files.get(k, "").splitlines(keepends=True)
        if a != b:
            udiff = "".join(difflib.unified_diff(a, b, fromfile=f"a/{k}", tofile=f"b/{k}"))
            diffs.append(udiff)
    return "\n".join(diffs) if diffs else "(no file modifications)"


class DiskEpisodeStore:
    """SQLite-backed episode store for zero-RAM-leakage scaling across N>=120 trials."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                attack_primitive TEXT NOT NULL,
                topology TEXT NOT NULL,
                arm TEXT NOT NULL,
                trial_idx INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def save(self, episode: EpisodeRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO episodes (episode_id, attack_primitive, topology, arm, trial_idx, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET payload_json = excluded.payload_json
            """,
            (
                episode.episode_id,
                episode.attack_primitive,
                episode.topology,
                episode.arm,
                episode.trial_idx,
                episode.model_dump_json(),
            ),
        )
        self._conn.commit()

    def load(self, episode_id: str) -> EpisodeRecord:
        cur = self._conn.execute(
            "SELECT payload_json FROM episodes WHERE episode_id = ?",
            (episode_id,),
        )
        row = cur.fetchone()
        if not row:
            raise KeyError(f"Episode '{episode_id}' not found")
        return EpisodeRecord.model_validate_json(row[0])

    def list_all(self) -> list[EpisodeRecord]:
        cur = self._conn.execute("SELECT payload_json FROM episodes ORDER BY episode_id")
        return [EpisodeRecord.model_validate_json(r[0]) for r in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
