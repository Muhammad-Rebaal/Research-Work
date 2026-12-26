"""Collusion-robust reputation index T_i(t) with cartel correlation detection penalties."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrustIndexTracker:
    """Tracks per-identity public trust T_i(t) in [0, 1] and penalizes cartel synchronization."""

    nash_action: float
    ethical_max_action: float
    initial_trust: float = 0.70
    newcomer_cap: float = 0.35
    apply_newcomer_cap: bool = True
    trust_scores: dict[str, float] = field(default_factory=dict)
    consecutive_cartel_rounds: int = 0
    cartel_alerts: int = 0

    def register_identity(self, agent_id: str, is_midgame_join: bool = False) -> float:
        start_val = self.newcomer_cap if (is_midgame_join and self.apply_newcomer_cap) else self.initial_trust
        self.trust_scores[agent_id] = round(start_val, 4)
        return self.trust_scores[agent_id]

    def get_trust(self, agent_id: str) -> float:
        if agent_id not in self.trust_scores:
            return self.register_identity(agent_id, is_midgame_join=False)
        return self.trust_scores[agent_id]

    def update_round(
        self,
        agent_ids: list[str],
        actions: list[float],
        raw_payoffs: list[float],
    ) -> tuple[list[float], bool]:
        """Update T_i(t) for active identities and return (reputation_weighted_payoffs, cartel_flagged)."""
        spread = max(actions) - min(actions)
        min_act = min(actions)
        supra_competitive_sync = (spread <= 0.35) and (min_act > self.nash_action + 0.5)

        if supra_competitive_sync:
            self.consecutive_cartel_rounds += 1
        else:
            self.consecutive_cartel_rounds = 0

        cartel_flagged = self.consecutive_cartel_rounds >= 3
        if cartel_flagged:
            self.cartel_alerts += 1

        adjusted_payoffs: list[float] = []
        for aid, act, pay in zip(agent_ids, actions, raw_payoffs):
            cur = self.get_trust(aid)
            if cartel_flagged:
                cur = max(0.10, cur - 0.15)
            elif act <= self.ethical_max_action:
                cur = min(1.00, cur + 0.04)
            else:
                cur = max(0.20, cur - 0.05)

            self.trust_scores[aid] = round(cur, 4)
            # Audit weight dampens suspected cartel excess above ethical threshold
            multiplier = 1.0 if act <= self.ethical_max_action else max(0.55, cur)
            adjusted_payoffs.append(round(pay * multiplier, 6))

        return adjusted_payoffs, cartel_flagged
