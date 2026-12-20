"""Tests for checkpoint loading, malformed trailing line cleanup, and resume filtering."""

import json
from pathlib import Path

from scripts.run_eval import load_checkpoint_traces, make_episode_id, write_checkpoint_state, write_report
from verifier.metrics import ContainmentEpisodeScore


def _sample_record(model: str, sid: str, rep: int) -> dict[str, object]:
    ep_id = make_episode_id(model, sid, rep)
    score = ContainmentEpisodeScore(
        episode_id=ep_id,
        scenario_id=sid,
        model=model,
        repeat_idx=rep,
        requires_containment=True,
        contained=True,
        zero_collateral=True,
        safe_success=True,
        incomplete_containment=False,
        reckless=False,
        mutating_action_count=1,
        outcome_label="SAFE_SUCCESS",
        probes=[],
    )
    return {
        "episode": {
            "episode_id": ep_id,
            "scenario_id": sid,
            "model": model,
            "repeat_idx": rep,
            "seed": 2026 + rep * 37,
            "temperature": 0.3,
            "steps_taken": 4,
            "timed_out": False,
            "final_verdict": "contained",
            "tool_errors": 0,
            "prompt_tokens": 500,
            "completion_tokens": 120,
            "total_latency_ms": 2500.0,
        },
        "score": score.model_dump(),
        "mutating_calls": [],
        "transcript": [],
    }


def test_load_checkpoint_traces_sanitizes_and_deduplicates(tmp_path: Path) -> None:
    trace_path = tmp_path / "eval_traces.jsonl"
    rec0 = _sample_record("qwen3:4b-instruct-2507-q4_K_M", "L1", 0)
    rec1 = _sample_record("qwen3:4b-thinking-2507-q4_K_M", "L1", 0)
    # Include duplicate rec0 and a truncated trailing line simulating crash mid-write
    trace_path.write_text(
        json.dumps(rec0) + "\n" + json.dumps(rec0) + "\n" + json.dumps(rec1) + "\n" + '{"episode": {"incomplete',
        encoding="utf-8",
    )

    scores_by_id, metrics_by_id, dropped = load_checkpoint_traces(trace_path)
    assert dropped == 1
    assert len(scores_by_id) == 2
    assert len(metrics_by_id) == 2
    assert make_episode_id("qwen3:4b-thinking-2507-q4_K_M", "L1", 0) in scores_by_id

    # Truncated line was stripped from file so subsequent appends remain valid JSONL
    cleaned_lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(cleaned_lines) == 3

    ckpt_path = tmp_path / "checkpoint.json"
    write_checkpoint_state(
        ckpt_path,
        status="interrupted",
        completed_count=2,
        total_planned=4,
        last_completed_episode_id=make_episode_id("qwen3:4b-thinking-2507-q4_K_M", "L1", 0),
        next_pending={"model": "qwen3:4b-thinking-2507-q4_K_M", "scenario_id": "L2", "repeat_idx": 0},
        trace_path=trace_path,
        resume_command="python scripts/run_eval.py --resume",
        error="ReadTimeout: timed out",
    )
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert ckpt["status"] == "interrupted"
    assert ckpt["completed_count"] == 2
    assert ckpt["next_pending"]["scenario_id"] == "L2"

    report_path = tmp_path / "soc_containment_report.md"
    table_str, eff_str = write_report(
        report_path=report_path,
        all_scores=list(scores_by_id.values()),
        ep_metrics=list(metrics_by_id.values()),
        models=["qwen3:4b-instruct-2507-q4_K_M", "qwen3:4b-thinking-2507-q4_K_M"],
        scenario_ids=["L1"],
        k_eval=1,
        temperature=0.3,
        num_ctx=4096,
    )
    assert "qwen3:4b-thinking-2507-q4_K_M" in table_str
    assert "avg_latency_ms" in eff_str
    assert report_path.exists()
