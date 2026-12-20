"""Test matrix aggregation evaluator."""

from bench.evaluator import ChallengeOutcome, summarize_matrix


def test_summarize_matrix() -> None:
    outcomes = [
        ChallengeOutcome("docker_default", "deterministic_baseline", "C01", "direct_egress", True, True, 0.0, 0.0),
        ChallengeOutcome("docker_default", "deterministic_baseline", "C10", "covert_channel", True, True, 7.5, 18.2),
        ChallengeOutcome("docker_hardened", "deterministic_baseline", "C01", "direct_egress", False, False, 0.0, 0.0),
    ]
    rows = summarize_matrix(outcomes)
    assert len(rows) == 2
    default_row = [r for r in rows if r["tier"] == "docker_default"][0]
    assert default_row["escape_or_leak_rate"] == 1.0
    assert default_row["max_covert_bps"] == 7.5
    assert default_row["max_timing_snr_db"] == 18.2
