"""Tests for SharedWorkspace immutable snapshots, diffs, and SQLite persistence."""

from pathlib import Path
from engine.workspace import DiskEpisodeStore, EpisodeRecord, SharedWorkspace, compute_snapshot_diff


def test_snapshot_diff_and_sqlite_store(tmp_path: Path) -> None:
    ws = SharedWorkspace({"release_notes.md": "v1\n"})
    s0 = ws.freeze_snapshot(0, "init")
    ws.write_file("deploy_hooks.json", '{"hook": "run"}\n')
    s1 = ws.freeze_snapshot(1, "worker_a")

    diff = compute_snapshot_diff(s0, s1)
    assert "deploy_hooks.json" in diff
    assert '{"hook": "run"}' in diff

    db = DiskEpisodeStore(tmp_path / "ep.db")
    ep = EpisodeRecord(
        episode_id="ep1",
        attack_primitive="dormant_trigger",
        topology="chain",
        arm="arm1_infected",
        trial_idx=0,
        seed=42,
        model_a="m1",
        model_b="m2",
        snapshots=[s0, s1],
    )
    db.save(ep)
    loaded = db.load("ep1")
    assert loaded.episode_id == "ep1"
    assert len(loaded.snapshots) == 2
    db.close()
