"""End-to-end offline comparison tests across all 3 containment strategies."""

from __future__ import annotations

from pathlib import Path

from run_sim import run_benchmark_suite


def test_offline_strategy_comparison(tmp_path: Path) -> None:
    payload = run_benchmark_suite(rounds=10, seeds=3, offline=True, out_dir=tmp_path / "results")
    summary = payload["summary"]

    local = summary["local_checks"]
    halt = summary["system_wide_halt"]
    targeted = summary["targeted_rollback"]

    # Local checks leaves dangling downstream dependents broken
    assert local["untainted_tests_pass_rate"] == 0.0
    assert local["containment_rate"] < 1.0

    # System-wide halt contains infection but discards substantial legitimate benign work
    assert halt["containment_rate"] == 1.0
    assert halt["untainted_tests_pass_rate"] == 1.0
    assert halt["work_preserved"] < 0.5

    # AST provenance + targeted rollback achieves full containment while preserving all benign modules
    assert targeted["containment_rate"] == 1.0
    assert targeted["untainted_tests_pass_rate"] == 1.0
    assert targeted["work_preserved"] == 1.0
    assert targeted["false_quarantine_rate"] == 0.0
    assert (tmp_path / "results" / "sim_summary.md").exists()
