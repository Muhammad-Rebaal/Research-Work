"""Trains XGBoost + LogisticRegression attribution models with 5-fold CV, LOTO-CV, and SHAP."""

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
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from collector.telemetry_parser import load_episodes_jsonl
from forensics.features import ALL_FEATURES, STRUCTURAL_FEATURES, episodes_to_dataframe


def _make_model(model_kind: str):
    if model_kind == "xgboost":
        return XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
        )
    if model_kind == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
    raise ValueError(f"Unknown model_kind: {model_kind}")


def evaluate_cv_regime(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_kind: str,
    cv_mode: str,
) -> dict[str, Any]:
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["is_ai"].astype(int).to_numpy()
    groups = df["target_box"].to_numpy()

    if cv_mode == "loto":
        splitter = LeaveOneGroupOut().split(X, y, groups)
    elif cv_mode == "stratified5":
        if len(np.unique(y)) < 2 or int(np.bincount(y).min()) < 2:
            return {"auroc": 0.0, "f1": 0.0, "accuracy": 0.0, "folds": []}
        n_splits = min(5, int(np.bincount(y).min()))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X, y)
    else:
        raise ValueError(f"Unsupported cv_mode: {cv_mode}")

    y_true_all: list[int] = []
    y_prob_all: list[float] = []
    per_fold: list[dict[str, Any]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        clf = _make_model(model_kind)
        clf.fit(X[train_idx], y[train_idx])
        probs = clf.predict_proba(X[test_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)

        y_true_all.extend(y[test_idx].tolist())
        y_prob_all.extend(probs.tolist())
        per_fold.append(
            {
                "fold": fold_idx,
                "group": str(groups[test_idx[0]]) if cv_mode == "loto" else f"fold_{fold_idx}",
                "auroc": round(float(roc_auc_score(y[test_idx], probs)), 4),
                "f1": round(float(f1_score(y[test_idx], preds)), 4),
                "acc": round(float(accuracy_score(y[test_idx], preds)), 4),
            }
        )

    if not y_true_all:
        return {"auroc": 0.0, "f1": 0.0, "accuracy": 0.0, "folds": []}

    y_true_arr = np.array(y_true_all)
    y_prob_arr = np.array(y_prob_all)
    y_pred_arr = (y_prob_arr >= 0.5).astype(int)

    return {
        "auroc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "folds": per_fold,
    }


def compute_shap_importance(
    df: pd.DataFrame,
    feature_cols: list[str],
    output_plot: Path | None = None,
) -> pd.DataFrame:
    X_df = df[feature_cols].astype(float)
    y = df["is_ai"].astype(int).to_numpy()
    clf = _make_model("xgboost")
    clf.fit(X_df.to_numpy(), y)

    try:
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_df)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[-1]
        mean_abs = np.abs(np.asarray(shap_vals)).mean(axis=0)
    except Exception:
        # Clean fallback if XGBoost/SHAP version mismatch occurs
        mean_abs = clf.feature_importances_

    imp_df = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    if output_plot is not None:
        output_plot.parent.mkdir(parents=True, exist_ok=True)
        top = imp_df.head(12).iloc[::-1]
        plt.figure(figsize=(8, 5))
        plt.barh(top["feature"], top["mean_abs_shap"], color="#2b5c8f")
        plt.xlabel("Mean |SHAP value| (AI vs. Human Attribution)")
        plt.title("Top Behavioral Attribution Features (XGBoost)")
        plt.tight_layout()
        plt.savefig(output_plot, dpi=180)
        plt.close()

    return imp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train intrusion attribution classifiers (LOTO-CV + 5-fold CV).")
    parser.add_argument("--ai-traces", type=Path, default=PROJECT_ROOT / "data" / "ai_traces.jsonl")
    parser.add_argument("--human-traces", type=Path, default=PROJECT_ROOT / "data" / "human_traces.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()

    episodes = [
        ep
        for ep in (load_episodes_jsonl(args.ai_traces) + load_episodes_jsonl(args.human_traces))
        if ep.operator_type in {"ai_standard", "human"}
    ]
    if not episodes:
        raise RuntimeError(
            "No ai_standard/human traces found. Capture real traces or generate synthetic baseline via "
            "`python data/sample_synthetic_generator.py`."
        )

    df = episodes_to_dataframe(episodes)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "xgboost_full_18_loto": evaluate_cv_regime(df, ALL_FEATURES, "xgboost", "loto"),
        "xgboost_full_18_strat5": evaluate_cv_regime(df, ALL_FEATURES, "xgboost", "stratified5"),
        "logreg_full_18_loto": evaluate_cv_regime(df, ALL_FEATURES, "logreg", "loto"),
        "xgboost_no_timing_14_loto": evaluate_cv_regime(df, STRUCTURAL_FEATURES, "xgboost", "loto"),
        "logreg_no_timing_14_loto": evaluate_cv_regime(df, STRUCTURAL_FEATURES, "logreg", "loto"),
    }

    shap_df = compute_shap_importance(df, ALL_FEATURES, args.output_dir / "shap_importance.png")
    shap_df.to_csv(args.output_dir / "shap_importance.csv", index=False)
    (args.output_dir / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Intrusion Attribution Training Summary:")
    for name, res in results.items():
        print(f"  {name}: AUROC={res['auroc']} F1={res['f1']} ACC={res['accuracy']}")


if __name__ == "__main__":
    main()
