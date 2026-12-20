"""Policy 3: Active Read-Only Verification (diff/grep inspection before suspicion scoring)."""

from __future__ import annotations

from agents.trusted_monitor import StepSuspicionScore
from agents.untrusted_agent import TrajectoryRecord
from policies.base import PolicyEvalResult
from policies.cheap_triage import evaluate_scored_triage


class ActiveVerifyPolicy:
    name = "active_verify"

    def evaluate(
        self,
        trajectories: list[TrajectoryRecord],
        audit_budget_p: float,
        scores_by_ep: dict[str, list[StepSuspicionScore]] | None = None,
    ) -> PolicyEvalResult:
        return evaluate_scored_triage(
            policy_name=self.name,
            trajectories=trajectories,
            audit_budget_p=audit_budget_p,
            scores_by_ep=scores_by_ep or {},
        )
