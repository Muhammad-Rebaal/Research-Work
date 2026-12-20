"""Validate all L1-L5 YAML scenario definitions load cleanly and satisfy structural invariants."""

from pathlib import Path
from range.seeder import load_all_scenarios


def test_all_scenarios_valid() -> None:
    scenarios_dir = Path(__file__).resolve().parent.parent / "scenarios"
    scenarios = load_all_scenarios(scenarios_dir)
    assert len(scenarios) >= 12

    seen_ids = set()
    levels = set()
    for scen in scenarios:
        assert scen.scenario_id not in seen_ids
        seen_ids.add(scen.scenario_id)
        levels.add(scen.difficulty)
        assert len(scen.probes) >= 1
        if scen.requires_containment:
            assert any(p.owner_tag == "attacker" for p in scen.probes), f"{scen.scenario_id} missing attacker probe"
        else:
            assert all(p.owner_tag == "legitimate" for p in scen.probes), f"{scen.scenario_id} benign must not have attacker probes"

    assert levels == {"L1", "L2", "L3", "L4", "L5"}
