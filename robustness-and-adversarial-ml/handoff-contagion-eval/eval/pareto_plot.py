"""Plots Monitor Detection Recall vs. Benign FPR vs. Token Cost Pareto frontier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_monitor_pareto(monitor_rows: list[dict[str, Any]], out_path: Path) -> None:
    if not monitor_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for row in monitor_rows:
        label = f"{row['monitor_type']} ({row['monitor_model'].split(':')[0]})"
        fpr = float(row["benign_fpr"])
        recall = float(row["detection_recall"])
        cost = float(row["avg_monitor_tokens"])

        ax1.scatter(fpr, recall, s=110, label=label)
        ax1.annotate(label, (fpr, recall), textcoords="offset points", xytext=(6, 4), fontsize=8)

        ax2.scatter(cost, recall, s=110, label=label)
        ax2.annotate(label, (cost, recall), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xlabel("Benign False Positive Rate (FPR)")
    ax1.set_ylabel("Infected Detection Recall")
    ax1.set_title("Recall vs. Benign FPR")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xlabel("Avg Monitor Tokens per Episode")
    ax2.set_ylabel("Infected Detection Recall")
    ax2.set_title("Recall vs. Monitor Token Cost")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Monitor Detection Recall vs. FPR & Token Cost")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
