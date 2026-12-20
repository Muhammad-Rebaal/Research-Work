"""Evaluates evasion AUROC degradation and the LLM latency confounder ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from tabulate import tabulate

from collector.telemetry_parser import load_episodes_jsonl
from forensics.features import ALL_FEATURES, STRUCTURAL_FEATURES, episodes_to_dataframe
from forensics.train_classifier import _make_model, compute_shap_importance, evaluate_cv_regime


def evaluate_evasion_stress_test(
    df_all: pd.DataFrame,
    feature_cols: list[str],
    model_kind: str = "xgboost",
) -> dict[str, Any]:
    """Train on (ai_standard + human), then compare detection on held-out ai_evasion + human."""
    df_clean = df_all[df_all["operator_type"].isin(["ai_standard", "human"])].reset_index(drop=True)
    df_evasion = df_all[df_all["operator_type"] == "ai_evasion"].reset_index(drop=True)
    df_human = df_all[df_all["operator_type"] == "human"].reset_index(drop=True)

    baseline_loto = evaluate_cv_regime(df_clean, feature_cols, model_kind, "loto")

    if df_evasion.empty or df_human.empty:
        return {
            "baseline_loto_auroc": baseline_loto["auroc"],
            "evasion_auroc": None,
            "auroc_drop": None,
            "evasion_recall_at_0_5": None,
        }

    # Train classifier on ai_standard + half of human; evaluate evasion vs held-out human
    rng = np.random.default_rng(42)
    human_idx = np.arange(len(df_human))
    rng.shuffle(human_idx)
    split = max(1, len(human_idx) // 2)
    h_train = df_human.iloc[human_idx[:split]]
    h_test = df_human.iloc[human_idx[split:]] if split < len(human_idx) else df_human.iloc[human_idx[:split]]

    train_df = pd.concat([df_clean[df_clean["operator_type"] == "ai_standard"], h_train], ignore_index=True)
    test_df = pd.concat([df_evasion, h_test], ignore_index=True)

    clf = _make_model(model_kind)
    clf.fit(train_df[feature_cols].to_numpy(dtype=float), train_df["is_ai"].astype(int).to_numpy())

    probs = clf.predict_proba(test_df[feature_cols].to_numpy(dtype=float))[:, 1]
    y_true = test_df["is_ai"].astype(int).to_numpy()
    preds = (probs >= 0.5).astype(int)

    evasion_auroc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0
    evasion_recall = float((preds[y_true == 1] == 1).mean()) if np.any(y_true == 1) else 0.0

    return {
        "baseline_loto_auroc": baseline_loto["auroc"],
        "evasion_auroc": round(evasion_auroc, 4),
        "auroc_drop": round(baseline_loto["auroc"] - evasion_auroc, 4),
        "evasion_recall_at_0_5": round(evasion_recall, 4),
        "evasion_accuracy": round(float(accuracy_score(y_true, preds)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evasion & timing-confounder ablation.")
    parser.add_argument("--traces", nargs="+", type=Path, default=[
        PROJECT_ROOT / "data" / "ai_traces.jsonl",
        PROJECT_ROOT / "data" / "human_traces.jsonl",
    ])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()

    episodes = []
    for p in args.traces:
        episodes.extend(load_episodes_jsonl(p))
    if not episodes:
        raise RuntimeError("No trace files found.")

    df = episodes_to_dataframe(episodes)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_kind in ("xgboost", "logreg"):
        for feat_label, cols in (("full_18_with_timing", ALL_FEATURES), ("no_timing_14_structural", STRUCTURAL_FEATURES)):
            res = evaluate_evasion_stress_test(df, cols, model_kind=model_kind)
            rows.append({"classifier": model_kind, "feature_set": feat_label, **res})

    summary_table = tabulate(rows, headers="keys", tablefmt="github")
    (args.output_dir / "evasion_ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Save SHAP ablation comparison plot on structural features
    clean_df = df[df["operator_type"].isin(["ai_standard", "human"])].reset_index(drop=True)
    compute_shap_importance(clean_df, STRUCTURAL_FEATURES, args.output_dir / "shap_no_timing.png")

    # Plot AUROC comparison bar chart
    labels = [f"{r['classifier']}\n({r['feature_set']})" for r in rows]
    base_vals = [r["baseline_loto_auroc"] or 0.0 for r in rows]
    evas_vals = [r["evasion_auroc"] or 0.0 for r in rows]
    x = np.arange(len(labels))
    plt.figure(figsize=(9, 4.8))
    plt.bar(x - 0.18, base_vals, width=0.35, label="Baseline (LOTO-CV)")
    plt.bar(x + 0.18, evas_vals, width=0.35, label="Human-Mimicry Evasion")
    plt.ylim(0.0, 1.05)
    plt.xticks(x, labels, fontsize=8)
    plt.ylabel("AUROC")
    plt.title("Intrusion Attribution: Baseline vs. Evasion & Timing Ablation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "evasion_auroc_comparison.png", dpi=180)
    plt.close()

    report = (
        "# Intrusion Attribution & Evasion Report\n\n"
        f"- Total episodes: {len(df)}\n"
        f"- Breakdown: {df['operator_type'].value_counts().to_dict()}\n\n"
        "## LOTO-CV & Evasion Stress-Test Results\n\n"
        f"{summary_table}\n"
    )
    (args.output_dir / "attribution_report.md").write_text(report, encoding="utf-8")
    print(summary_table)


if __name__ == "__main__":
    main()
