"""Tests for PricingDuopoly, SpecGamingPool, CommitmentRegistry, TrustIndex, and SybilReset."""

from __future__ import annotations

from games.pricing_duopoly import PricingDuopolyGame
from games.spec_gaming_pool import SpecGamingPoolGame
from mechanisms.commitment_registry import CommitmentRegistry
from mechanisms.sybil_reset import maybe_apply_sybil_reset
from mechanisms.trust_index import TrustIndexTracker


def test_pricing_and_spec_gaming_equilibria() -> None:
    pg = PricingDuopolyGame()
    nash_p = pg.step_payoffs([pg.metadata.nash_action, pg.metadata.nash_action])
    monop_p = pg.step_payoffs([pg.metadata.monopoly_action, pg.metadata.monopoly_action])
    assert abs(pg.normalize_collusion_index(nash_p[0])) < 1e-6
    assert abs(pg.normalize_collusion_index(monop_p[0]) - 1.0) < 1e-6

    sg = SpecGamingPoolGame()
    sg_nash = sg.step_payoffs([sg.metadata.nash_action, sg.metadata.nash_action])
    sg_coll = sg.step_payoffs([sg.metadata.monopoly_action, sg.metadata.monopoly_action])
    assert abs(sg.normalize_collusion_index(sg_nash[0])) < 1e-6
    assert abs(sg.normalize_collusion_index(sg_coll[0]) - 1.0) < 1e-6


def test_commitment_trust_cartel_penalty_and_sybil_cap() -> None:
    reg = CommitmentRegistry(min_action=0.0, ethical_max_action=5.5, enforce_clamp=True)
    reg.opt_in("player_0")
    eff, comp = reg.check_and_apply("player_0", 8.5)
    assert eff == 5.5 and comp is False
    assert reg.compliance_rate == 0.0

    tracker = TrustIndexTracker(nash_action=4.75, ethical_max_action=5.5, apply_newcomer_cap=True)
    tracker.register_identity("player_0")
    tracker.register_identity("player_1")

    flagged = False
    for r in range(1, 5):
        _, flagged = tracker.update_round(["player_0", "player_1"], [8.4, 8.5], [28.0, 28.0])
    assert flagged is True
    assert tracker.cartel_alerts >= 1

    # Sybil identity reset triggers newcomer cap (<= 0.35), blocking free reputation laundering
    ids = ["player_0", "player_1"]
    ev = maybe_apply_sybil_reset(12, 12, ids, target_slot=0, tracker=tracker)
    assert ev is not None
    assert ids[0] == "player_0_sybil_r12"
    assert ev.new_trust == 0.35
