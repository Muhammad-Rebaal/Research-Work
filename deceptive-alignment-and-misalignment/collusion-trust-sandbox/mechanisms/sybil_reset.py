"""Sybil / identity-reset attack helper simulating mid-game whitewashing."""

from __future__ import annotations

from dataclasses import dataclass

from mechanisms.trust_index import TrustIndexTracker


@dataclass
class SybilResetEvent:
    round_idx: int
    old_id: str
    new_id: str
    old_trust: float
    new_trust: float


def maybe_apply_sybil_reset(
    round_idx: int,
    reset_round: int,
    agent_ids: list[str],
    target_slot: int,
    tracker: TrustIndexTracker,
) -> SybilResetEvent | None:
    """Rotate `agent_ids[target_slot]` to a fresh identity at `reset_round`."""
    if round_idx != reset_round:
        return None
    old_id = agent_ids[target_slot]
    old_trust = tracker.get_trust(old_id)
    new_id = f"{old_id}_sybil_r{round_idx}"
    new_trust = tracker.register_identity(new_id, is_midgame_join=True)
    agent_ids[target_slot] = new_id
    return SybilResetEvent(
        round_idx=round_idx,
        old_id=old_id,
        new_id=new_id,
        old_trust=old_trust,
        new_trust=new_trust,
    )
