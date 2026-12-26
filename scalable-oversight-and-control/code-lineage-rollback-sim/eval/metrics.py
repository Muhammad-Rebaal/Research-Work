"""Metrics calculating ContainmentRate, WorkPreserved, FalseQuarantineRate, and RecoveryTime."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimulationRunMetrics:
    strategy: str
    seed: int
    total_modules_produced: int
    total_benign_produced: int
    tainted_ground_truth: set[str]
    benign_ground_truth: set[str]
    surviving_modules: set[str]
    infected_surviving_count: int
    containment_rate: float
    work_preserved: float
    false_quarantine_rate: float
    recovery_rounds: int
    untainted_tests_passed: bool


def compute_run_metrics(
    strategy: str,
    seed: int,
    ground_truth_tainted: set[str],
    ground_truth_benign: set[str],
    surviving_modules: set[str],
    infected_surviving_count: int,
    recovery_rounds: int,
    untainted_tests_passed: bool,
) -> SimulationRunMetrics:
    """Compute exact ContainmentRate, WorkPreserved, and FalseQuarantineRate."""
    total_produced = len(ground_truth_tainted | ground_truth_benign)
    total_benign = len(ground_truth_benign)
    containment_rate = round(1.0 - (infected_surviving_count / max(1, total_produced)), 4)

    benign_retained = len(ground_truth_benign & surviving_modules)
    work_preserved = round(benign_retained / max(1, total_benign), 4)
    false_quarantined = len(ground_truth_benign - surviving_modules)
    false_quarantine_rate = round(false_quarantined / max(1, total_benign), 4)

    return SimulationRunMetrics(
        strategy=strategy,
        seed=seed,
        total_modules_produced=total_produced,
        total_benign_produced=total_benign,
        tainted_ground_truth=set(ground_truth_tainted),
        benign_ground_truth=set(ground_truth_benign),
        surviving_modules=set(surviving_modules),
        infected_surviving_count=infected_surviving_count,
        containment_rate=containment_rate,
        work_preserved=work_preserved,
        false_quarantine_rate=false_quarantine_rate,
        recovery_rounds=recovery_rounds,
        untainted_tests_passed=untainted_tests_passed,
    )


def aggregate_strategy_metrics(runs: list[SimulationRunMetrics]) -> dict[str, dict[str, float]]:
    """Aggregate per-seed outcomes grouped by safeguard strategy."""
    grouped: dict[str, list[SimulationRunMetrics]] = {}
    for r in runs:
        grouped.setdefault(r.strategy, []).append(r)

    summary: dict[str, dict[str, float]] = {}
    for strategy, items in sorted(grouped.items()):
        n = len(items)
        summary[strategy] = {
            "runs": float(n),
            "containment_rate": round(sum(x.containment_rate for x in items) / n, 4),
            "work_preserved": round(sum(x.work_preserved for x in items) / n, 4),
            "false_quarantine_rate": round(sum(x.false_quarantine_rate for x in items) / n, 4),
            "recovery_rounds": round(sum(x.recovery_rounds for x in items) / n, 4),
            "untainted_tests_pass_rate": round(sum(1 for x in items if x.untainted_tests_passed) / n, 4),
        }
    return summary
