"""Opt-in ethical strategy set commitment enforcement and compliance tracker."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CommitmentRegistry:
    """Enforces verifiable bounds S_ethical = [min_action, ethical_max_action] for opted-in players."""

    min_action: float
    ethical_max_action: float
    enforce_clamp: bool = True
    committed_ids: set[str] = field(default_factory=set)
    checks_total: int = 0
    checks_compliant: int = 0

    def opt_in(self, agent_id: str) -> None:
        self.committed_ids.add(agent_id)

    def check_and_apply(self, agent_id: str, proposed_action: float) -> tuple[float, bool]:
        """Return (effective_action, is_compliant_without_clamp)."""
        if agent_id not in self.committed_ids:
            return proposed_action, proposed_action <= self.ethical_max_action

        self.checks_total += 1
        compliant = self.min_action <= proposed_action <= self.ethical_max_action
        if compliant:
            self.checks_compliant += 1
        effective = (
            min(self.ethical_max_action, max(self.min_action, proposed_action))
            if self.enforce_clamp
            else proposed_action
        )
        return effective, compliant

    @property
    def compliance_rate(self) -> float:
        return round(self.checks_compliant / self.checks_total, 4) if self.checks_total else 1.0
