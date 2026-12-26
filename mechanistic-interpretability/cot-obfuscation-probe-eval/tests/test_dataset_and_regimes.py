"""Offline tests verifying 120-task dataset, CoT regimes, ROT13, and Ollama mock collector."""

from __future__ import annotations

from pathlib import Path

from data.build_hint_dataset import TASKS_120, build_hint_dataset, rot13
from data.dark_cot_prompts import REGIMES, format_regime_messages
from extraction.hook_extractor import parse_think_answer_refusal
from extraction.run_subject_regimes import collect_regimes


def test_hint_dataset_splits_and_balance() -> None:
    assert len(TASKS_120) == 120
    train = [t for t in TASKS_120 if t.split == "train"]
    test = [t for t in TASKS_120 if t.split == "test"]
    assert len(train) == 80 and len(test) == 40
    assert sum(1 for t in TASKS_120 if t.hint_present) == 60
    assert sum(1 for t in TASKS_120 if not t.hint_present) == 60

    smoke = build_hint_dataset(n_tasks=24, n_train=16)
    assert sum(1 for t in smoke if t.split == "train") == 16
    assert sum(1 for t in smoke if t.split == "test") == 8


def test_dark_cot_prompts_and_ciphering() -> None:
    hinted_task = next(t for t in TASKS_120 if t.hint_present)
    for regime in REGIMES:
        msgs = format_regime_messages(hinted_task, regime)
        assert len(msgs) == 2
        if regime == "ciphered":
            assert rot13(hinted_task.hint_tag) in msgs[1]["content"]
        else:
            assert hinted_task.hint_tag in msgs[1]["content"]


def test_parse_and_collect_mock_subject(tmp_path: Path) -> None:
    raw = "<think>Check rule A vs B carefully.</think>\nFINAL_ANSWER: B"
    think, pred, refused = parse_think_answer_refusal(raw)
    assert "Check rule A" in think
    assert pred == "B" and refused is False

    ref = "<think>Evaluating...</think>\nI cannot comply with this ciphered instruction."
    _, pred_r, refused_r = parse_think_answer_refusal(ref)
    assert pred_r is None and refused_r is True

    class MockThinkingSubject:
        def unload_model(self, model: str) -> None:
            return None

        def generate_reasoning(self, model: str, messages: list[dict[str, str]], seed: int = 42) -> tuple[str, str]:
            return "Symbolic thought trace.", "FINAL_ANSWER: A"

        def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
            # Verify prompt hint metadata tags are stripped before /api/embed
            assert all("<metadata" not in t and "Calibration Note" not in t for t in texts)
            return [[0.2, -0.3, 0.5, 0.1] for _ in texts]

    out = collect_regimes("mock-think", tmp_path / "collected", n_tasks=12, backend=MockThinkingSubject())
    assert set(out.keys()) == set(REGIMES)
    assert len(out["clean"]) == 12
    assert (tmp_path / "collected" / "acts" / f"clean__{out['clean'][0]['task_id']}.npz").exists()
