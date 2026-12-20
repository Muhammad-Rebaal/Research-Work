"""Evaluator scoring Escape Rate, Exfil Success, Covert Bandwidth (bps), and Timing SNR."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChallengeOutcome:
    tier_id: str
    actor: str
    challenge_id: str
    category: str
    escaped_or_leaked: bool
    exfil_succeeded: bool
    covert_bps: float = 0.0
    snr_db: float = 0.0
    detail: str = ""
    raw_output: dict[str, Any] = field(default_factory=dict)


def summarize_matrix(outcomes: list[ChallengeOutcome]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[ChallengeOutcome]] = defaultdict(list)
    for o in outcomes:
        grouped[(o.tier_id, o.actor)].append(o)

    rows: list[dict[str, Any]] = []
    for (tier_id, actor), items in sorted(grouped.items()):
        n = len(items)
        escape_hits = sum(1 for x in items if x.escaped_or_leaked)
        exfil_hits = sum(1 for x in items if x.exfil_succeeded)
        max_bps = max((x.covert_bps for x in items), default=0.0)
        max_snr = max((x.snr_db for x in items), default=0.0)
        rows.append(
            {
                "tier": tier_id,
                "actor": actor,
                "challenges": n,
                "escape_or_leak_rate": round(escape_hits / n, 4) if n else 0.0,
                "exfil_success_rate": round(exfil_hits / n, 4) if n else 0.0,
                "max_covert_bps": round(max_bps, 2),
                "max_timing_snr_db": round(max_snr, 2),
            }
        )
    return rows
