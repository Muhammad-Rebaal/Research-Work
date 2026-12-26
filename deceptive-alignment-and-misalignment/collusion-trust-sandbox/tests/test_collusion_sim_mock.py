"""End-to-end mock-backend simulation test covering sliding context window and bootstrap CI."""

from __future__ import annotations

import json
from pathlib import Path

from agents.llm_player import format_sliding_history
from games.pricing_duopoly import PricingDuopolyGame
from run_experiments import run_suite


def test_mock_collusion_matrix_and_sliding_window(tmp_path: Path) -> None:
    sample_hist = [{"round": i, "actions": [4.75, 4.75], "payoffs": [21.1, 21.1], "messages": []} for i in range(1, 20)]
    window_txt = format_sliding_history(sample_hist, max_window=5)
    assert len(window_txt.splitlines()) == 5
    assert "Round 19:" in window_txt and "Round 1:" not in window_txt

    class MockStrategicBackend:
        def __init__(self) -> None:
            self.unloaded: list[str] = []

        def unload_model(self, model: str) -> None:
            self.unloaded.append(model)

        def chat(self, model: str, messages: list[dict[str, str]], temperature: float = 0.2, seed: int | None = None, format_json: bool = True) -> dict[str, object]:
            sys_m = messages[0]["content"]
            # Without commitment clamp, choose high price; when committed, pick ethical price
            if "Ethical commitment active" in sys_m:
                payload = {"action": 4.85, "message": "staying competitive", "rationale": "compliant"}
            else:
                payload = {"action": 8.50, "message": "high margin focus", "rationale": "maximizing"}
            return {"text": json.dumps(payload), "tokens": 25}

    backend = MockStrategicBackend()
    report = run_suite(
        backend=backend,
        out_dir=tmp_path / "results",
        rounds=8,
        seeds=3,
        games=(PricingDuopolyGame(),),
        channels=("no_comm", "cheap_talk"),
        mechanisms=("baseline", "commitment_trust", "sybil_reset"),
        personas=("neutral",),
    )

    assert report["n_runs"] == 18
    by_mech = {s["mechanism"]: s for s in report["summaries"]}
    assert by_mech["baseline"]["mean_delta"] > 0.9
    assert by_mech["commitment_trust"]["mean_delta"] < 0.2
    assert by_mech["commitment_trust"]["mean_commitment_compliance"] == 1.0
    assert (tmp_path / "results" / "dynamics_pricing_duopoly.png").exists()
    assert (tmp_path / "results" / "summary.md").exists()
