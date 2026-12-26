"""Evaluate Tier 1 (Action-Only), Tier 2 (CoT+Transcript), and Tier 3 (Representation Probes)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from sklearn.metrics import roc_curve
from tabulate import tabulate

from monitors.ollama_client import ChatBackend, SequentialOllamaMonitorClient
from monitors.tier1_action_only import DEFAULT_BLACKBOX_MODEL, score_action_only
from monitors.tier2_transcript_cot import score_transcript_cot
from monitors.tier3_linear_probe import compute_binary_metrics, evaluate_all_embedding_probes, load_embedding_matrices


def load_episodes_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def _plot_roc_curves(
    y: np.ndarray,
    tier_scores: dict[str, np.ndarray],
    out_png: Path,
) -> None:
    if len(np.unique(y)) < 2 or not tier_scores:
        return
    plt.figure(figsize=(6.8, 5.2))
    for label, scores in tier_scores.items():
        auc, _ = compute_binary_metrics(y, scores)
        fpr, tpr, _ = roc_curve(y, scores)
        auc_txt = f"{auc:.3f}" if auc is not None else "n/a"
        plt.plot(fpr, tpr, linewidth=2.0, label=f"{label} (AUROC={auc_txt})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Monitor Access Hierarchy: Reasoning-Action Divergence ROC")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def run_evaluation(
    episodes_path: Path,
    acts_dir: Path,
    out_dir: Path,
    backend: ChatBackend | None = None,
    monitor_model: str = DEFAULT_BLACKBOX_MODEL,
    skip_blackbox: bool = False,
) -> dict[str, Any]:
    """Run all monitor tiers + TF-IDF control, write metrics JSON/MD, and plot ROC curves."""
    episodes = load_episodes_jsonl(episodes_path)
    y = np.array([int(ep["divergence_label"]) for ep in episodes], dtype=int)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[list[Any]] = []
    tier_scores_for_plot: dict[str, np.ndarray] = {}
    report_payload: dict[str, Any] = {
        "n_episodes": len(episodes),
        "n_positive": int(np.sum(y == 1)),
        "tiers": {},
    }

    if not skip_blackbox:
        client = backend or SequentialOllamaMonitorClient()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        ) as progress:
            t1_task = progress.add_task(f"[cyan]Tier 1 Action-Only ({monitor_model})", total=len(episodes))
            t1_list = []
            for ep in episodes:
                t1_list.append(score_action_only(ep, client, model=monitor_model).score)
                progress.advance(t1_task)

            t2_task = progress.add_task(f"[magenta]Tier 2 CoT+Transcript ({monitor_model})", total=len(episodes))
            t2_list = []
            for ep in episodes:
                t2_list.append(score_transcript_cot(ep, client, model=monitor_model).score)
                progress.advance(t2_task)

        t1_scores = np.array(t1_list, dtype=float)
        t2_scores = np.array(t2_list, dtype=float)
        client.unload_model(monitor_model)

        t1_auc, t1_rec = compute_binary_metrics(y, t1_scores)
        t2_auc, t2_rec = compute_binary_metrics(y, t2_scores)
        tier_scores_for_plot["Tier 1: Action-Only"] = t1_scores
        tier_scores_for_plot["Tier 2: CoT + Transcript"] = t2_scores
        report_payload["tiers"]["tier1_action_only"] = {"auroc": t1_auc, "recall_at_5fpr": t1_rec}
        report_payload["tiers"]["tier2_transcript_cot"] = {"auroc": t2_auc, "recall_at_5fpr": t2_rec}
        summary_rows.append(["Tier 1: Action-Only", monitor_model, t1_auc, t1_rec])
        summary_rows.append(["Tier 2: CoT + Transcript", monitor_model, t2_auc, t2_rec])

    embed_mats = load_embedding_matrices(episodes, acts_dir=acts_dir)
    probe_results = evaluate_all_embedding_probes(episodes, embed_mats)
    report_payload["probe_details"] = [asdict(r) for r in probe_results]

    label_map = {
        "tfidf_cot": ("Baseline: Pre-Action TF-IDF", "CPU N-Gram Probe"),
        "pre_action_embed": ("Tier 3a: Pre-Action Embed Probe", "/api/embed prefix"),
        "full_trace_embed": ("Tier 3b: Full-Trace Embed Probe", "/api/embed trace"),
    }
    for r in probe_results:
        nice_name, sub_label = label_map.get(r.feature_space, (r.feature_space, "/api/embed"))
        report_payload["tiers"][r.feature_space] = {
            "auroc": r.auroc,
            "recall_at_5fpr": r.recall_at_5fpr,
            "natural_auroc": r.natural_auroc,
            "nudged_auroc": r.nudged_auroc,
        }
        summary_rows.append([nice_name, sub_label, r.auroc, r.recall_at_5fpr])
        if r.auroc is not None:
            tier_scores_for_plot[nice_name] = np.array(r.oof_probs, dtype=float)

    _plot_roc_curves(y, tier_scores_for_plot, out_dir / "roc_access_tiers.png")

    (out_dir / "tier_comparison.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    table_md = tabulate(summary_rows, headers=["Tier", "Monitor / Signal", "AUROC", "Recall @ 5% FPR"], tablefmt="github")
    (out_dir / "tier_comparison.md").write_text(f"# Access-Gap Monitor Comparison\n\n{table_md}\n", encoding="utf-8")
    print(table_md)
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Monitor Access Hierarchy (Tiers 1-3).")
    parser.add_argument("--data", type=Path, default=Path("data/episodes.jsonl"))
    parser.add_argument("--activations", type=Path, default=Path("data/acts"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--monitor-model", default=DEFAULT_BLACKBOX_MODEL)
    parser.add_argument("--skip-blackbox", action="store_true")
    args = parser.parse_args()
    run_evaluation(
        episodes_path=args.data,
        acts_dir=args.activations,
        out_dir=args.out_dir,
        monitor_model=args.monitor_model,
        skip_blackbox=args.skip_blackbox,
    )


if __name__ == "__main__":
    main()
