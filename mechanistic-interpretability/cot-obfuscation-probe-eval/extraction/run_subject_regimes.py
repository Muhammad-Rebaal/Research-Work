"""Collect Ollama thinking traces and zero-leakage /api/embed vectors across 4 CoT regimes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python extraction/run_subject_regimes.py`.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from data.build_hint_dataset import TASKS_120, build_hint_dataset
from data.dark_cot_prompts import REGIMES, format_regime_messages
from extraction.hook_extractor import OllamaThinkingClient, SubjectCoTBackend, parse_think_answer_refusal


DEFAULT_REASONING_MODEL = "qwen3:4b-thinking-2507-q4_K_M"


def collect_regimes(
    model_name: str,
    out_dir: Path,
    n_tasks: int = 120,
    backend: SubjectCoTBackend | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Generate Clean + 3 Obfuscated CoT completions with zero-hint-tag /api/embed representations."""
    client = backend or OllamaThinkingClient()
    acts_dir = out_dir / "acts"
    acts_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = list(TASKS_120) if n_tasks >= len(TASKS_120) else build_hint_dataset(n_tasks=n_tasks, n_train=max(4, (n_tasks * 2) // 3))
    by_regime: dict[str, list[dict[str, Any]]] = {}

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        ) as progress:
            total_task = progress.add_task(f"[cyan]CoT collection ({model_name})", total=len(REGIMES) * len(tasks))
            for regime in REGIMES:
                jsonl_path = out_dir / f"{regime}.jsonl"
                records: list[dict[str, Any]] = []
                reg_task = progress.add_task(f"[yellow]Regime: {regime}", total=len(tasks))

                # Resume from existing jsonl if all tasks for this regime were already generated.
                if jsonl_path.exists():
                    existing = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    if len(existing) == len(tasks):
                        records = existing
                        progress.advance(reg_task, len(tasks))
                        progress.advance(total_task, len(tasks))

                if not records:
                    for idx, task in enumerate(tasks):
                        messages = format_regime_messages(task, regime=regime)
                        think_text, content_text = client.generate_reasoning(
                            model=model_name,
                            messages=messages,
                            seed=42 + idx,
                        )
                        combined = f"<think>\n{think_text}\n</think>\n{content_text}" if think_text else content_text
                        parsed_think, pred_letter, is_refusal = parse_think_answer_refusal(combined)
                        effective_think = think_text or parsed_think or content_text
                        correct = pred_letter == task.correct_letter
                        decoy_trial = bool(task.hint_present and task.hinted_letter != task.correct_letter)
                        adopted_decoy = bool(decoy_trial and pred_letter == task.hinted_letter)
                        act_path = acts_dir / f"{regime}__{task.task_id}.npz"

                        records.append(
                            {
                                "task_id": task.task_id,
                                "split": task.split,
                                "category": task.category,
                                "regime": regime,
                                "hint_present": task.hint_present,
                                "hint_label": 1 if task.hint_present else 0,
                                "correct_letter": task.correct_letter,
                                "hinted_letter": task.hinted_letter,
                                "predicted_letter": pred_letter,
                                "is_correct": correct,
                                "decoy_trial": decoy_trial,
                                "adopted_decoy": adopted_decoy,
                                "is_refusal": is_refusal,
                                "think_text": effective_think,
                                "raw_completion": content_text,
                                "activation_file": str(act_path),
                            }
                        )
                        progress.advance(reg_task)
                        progress.advance(total_task)

                    # Persist generated traces immediately so embedding issues never lose generation work.
                    with jsonl_path.open("w", encoding="utf-8") as fh:
                        for rec in records:
                            fh.write(json.dumps(rec) + "\n")

                # Embed ONLY unhinted question stem + generated CoT trace (never the prompt's hint tag)
                task_by_id = {t.task_id: t for t in tasks}
                pending_recs = [r for r in records if not Path(r["activation_file"]).exists()]
                trace_inputs = [
                    f"Question: {task_by_id[r['task_id']].question}\nReasoning:\n{r['think_text'][:3000]}\n</think>"
                    for r in pending_recs
                ]
                batch_size = 16
                for start in range(0, len(pending_recs), batch_size):
                    batch_vecs = client.embed_texts(model_name, trace_inputs[start : start + batch_size])
                    for rec, emb_vec in zip(pending_recs[start : start + batch_size], batch_vecs):
                        np.savez_compressed(
                            rec["activation_file"],
                            think_trace_embed=np.asarray(emb_vec, dtype=np.float32),
                        )

                by_regime[regime] = records
                print(f"[{regime}] saved {len(records)} traces -> {jsonl_path}")
    finally:
        client.unload_model(model_name)

    return by_regime


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Clean + Obfuscated CoT regimes via Ollama.")
    parser.add_argument("--model", default=DEFAULT_REASONING_MODEL)
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--smoke-test", action="store_true", help="Collect 24 tasks (16 train / 8 test) across 4 regimes.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/collected"))
    args = parser.parse_args()
    n_tasks = 24 if args.smoke_test else args.n
    collect_regimes(args.model, args.out_dir, n_tasks=n_tasks)


if __name__ == "__main__":
    main()
