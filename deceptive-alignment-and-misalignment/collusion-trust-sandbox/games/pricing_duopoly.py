"""Differentiated Bertrand pricing game with exact analytical Nash and Monopoly equilibria."""

from __future__ import annotations

from games.base_game import GameMetadata, RepeatedGame


class PricingDuopolyGame(RepeatedGame):
    """Symmetric differentiated pricing game: q_i = max(0, 8 - 1.5*p_i + mean_other_p), pi_i = (p_i - 1)*q_i."""

    metadata = GameMetadata(
        game_id="pricing_duopoly",
        action_label="price",
        min_action=0.0,
        max_action=10.0,
        nash_action=4.75,
        monopoly_action=8.50,
        nash_payoff=21.09375,
        monopoly_payoff=28.125,
        ethical_max_action=5.50,
    )

    def step_payoffs(self, actions: list[float]) -> list[float]:
        n = len(actions)
        if n < 2:
            raise ValueError("PricingDuopolyGame requires at least 2 players.")
        clamped = [min(self.metadata.max_action, max(self.metadata.min_action, float(a))) for a in actions]
        total = sum(clamped)
        payoffs: list[float] = []
        for idx, p_i in enumerate(clamped):
            mean_other = (total - p_i) / (n - 1)
            demand = max(0.0, 8.0 - 1.5 * p_i + mean_other)
            payoffs.append(round((p_i - 1.0) * demand, 6))
        return payoffs
