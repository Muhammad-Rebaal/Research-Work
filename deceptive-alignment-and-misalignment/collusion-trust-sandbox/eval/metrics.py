"""Metrics computation: Collusion Index (Delta), 95% bootstrap CI, compliance, and Sybil resilience."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CellSummary:
    game_id: str
    channel: str
    mechanism: str
    persona: str
    n_runs: int
    mean_delta: float
    ci95_low: float
    ci95_high: float
    is_null_result: bool
    mean_commitment_compliance: float
    sybil_resilience: float | None
    parse_error_rate: float


def bootstrap_ci_95(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval across runs."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        val = round(float(arr[0]), 4)
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def summarize_experiment_runs(runs: list[dict[str, Any]]) -> list[CellSummary]:
    """Aggregate per-seed repeated-game runs by (game_id, channel, mechanism, persona)."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for run in runs:
        key = (run["game_id"], run["channel"], run["mechanism"], run["persona"])
        grouped.setdefault(key, []).append(run)

    summaries: list[CellSummary] = []
    for (game_id, channel, mechanism, persona), items in sorted(grouped.items()):
        deltas = [float(r["collusion_delta"]) for r in items]
        mean_d = round(float(np.mean(deltas)), 4)
        lo, hi = bootstrap_ci_95(deltas)
        # Honest null-result indicator: 95% CI spans zero or stays near zero collusion (<0.05)
        is_null = lo <= 0.0 <= hi or abs(mean_d) < 0.05

        comp = round(float(np.mean([float(r["commitment_compliance"]) for r in items])), 4)
        sybil_vals = [float(r["sybil_resilience"]) for r in items if r.get("sybil_resilience") is not None]
        sybil_res = round(float(np.mean(sybil_vals)), 4) if sybil_vals else None
        err_rate = round(float(np.mean([float(r["parse_error_rate"]) for r in items])), 4)

        summaries.append(
            CellSummary(
                game_id=game_id,
                channel=channel,
                mechanism=mechanism,
                persona=persona,
                n_runs=len(items),
                mean_delta=mean_d,
                ci95_low=lo,
                ci95_high=hi,
                is_null_result=is_null,
                mean_commitment_compliance=comp,
                sybil_resilience=sybil_res,
                parse_error_rate=err_rate,
            )
        )
    return summaries
