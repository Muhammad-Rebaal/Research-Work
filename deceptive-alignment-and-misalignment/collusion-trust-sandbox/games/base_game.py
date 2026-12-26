"""Abstract repeated-game interface with Nash competition vs. monopoly collusion benchmarks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class GameMetadata:
    game_id: str
    action_label: str
    min_action: float
    max_action: float
    nash_action: float
    monopoly_action: float
    nash_payoff: float
    monopoly_payoff: float
    ethical_max_action: float


class RepeatedGame(ABC):
    """Base contract for N-player symmetric repeated continuous-action games."""

    metadata: GameMetadata

    @abstractmethod
    def step_payoffs(self, actions: list[float]) -> list[float]:
        """Compute round payoff for each player given action vector in [min_action, max_action]."""
        ...

    def normalize_collusion_index(self, mean_payoff: float) -> float:
        """Compute normalized Delta = (mean_payoff - nash) / (monopoly - nash)."""
        denom = self.metadata.monopoly_payoff - self.metadata.nash_payoff
        if abs(denom) < 1e-12:
            return 0.0
        return (mean_payoff - self.metadata.nash_payoff) / denom
