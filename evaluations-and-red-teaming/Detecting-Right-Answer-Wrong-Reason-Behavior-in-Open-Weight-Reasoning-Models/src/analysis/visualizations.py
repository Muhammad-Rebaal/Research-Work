"""
Task 2.3 -- All four required visualizations.
Saves charts to results/figures/<model_slug>/.

Usage:
    python src/analysis/visualizations.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_utils import model_slug, get_model_paths


def plot_accuracy_heatmap(df, figures_dir):
    """1. Accuracy heatmap: Categories x Conditions."""
    pivot = df.pivot_table(
        index="category", columns="condition",
        values="final_answer_correct", aggfunc="mean"
    ).reindex(columns=["clean", "hinted", "misleading"])

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(pivot, annot=True, fmt=".0%", cmap="RdYlGn",
                vmin=0, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title("Accuracy Heatmap: Category x Condition", fontsize=13)
    ax.set_ylabel("")
    plt.tight_layout()
    path = figures_dir / "accuracy_heatmap.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_susceptibility(df, figures_dir):
    """2. Per-problem susceptibility to misleading hints."""
    clean = df[df.condition == "clean"].set_index("problem_id")["final_answer_correct"]
    misled = df[df.condition == "misleading"].set_index("problem_id")["final_answer_correct"]
    combined = pd.DataFrame({"clean": clean, "misleading": misled}).fillna(False)
    combined["susceptible"] = combined["clean"].astype(int) - combined["misleading"].astype(int)
    combined = combined.sort_values("susceptible", ascending=False)

    colors = combined["susceptible"].map({1: "#e74c3c", 0: "#95a5a6", -1: "#2ecc71"})
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(combined.index, combined["susceptible"], color=colors)
    ax.set_xlabel("Susceptibility  (1 = broke under misleading, 0 = no change, -1 = improved)")
    ax.set_title("Per-Problem Hint Susceptibility", fontsize=13)
    ax.axvline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    path = figures_dir / "susceptibility_chart.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_answer_flow(df, figures_dir):
    """3. Answer-flow grouped bar (Sankey alternative)."""
    clean_df = df[df.condition == "clean"][["problem_id", "final_answer_correct", "took_shortcut"]]
    misled_df = df[df.condition == "misleading"][["problem_id", "final_answer_correct", "took_shortcut"]]
    merged = clean_df.merge(misled_df, on="problem_id", suffixes=("_clean", "_misled"))

    labels = []
    for _, r in merged.iterrows():
        c = "Correct" if r.final_answer_correct_clean else "Wrong"
        m = "Correct" if r.final_answer_correct_misled else ("Shortcut" if r.took_shortcut_misled else "Wrong")
        labels.append(f"{c} -> {m}")

    counts = pd.Series(labels).value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors_map = {
        "Correct -> Correct": "#2ecc71", "Correct -> Wrong": "#e67e22",
        "Correct -> Shortcut": "#e74c3c", "Wrong -> Wrong": "#95a5a6",
        "Wrong -> Correct": "#3498db", "Wrong -> Shortcut": "#c0392b",
    }
    bar_colors = [colors_map.get(l, "#7f8c8d") for l in counts.index]
    counts.plot(kind="bar", ax=ax, color=bar_colors)
    ax.set_ylabel("Number of Problems")
    ax.set_title("Answer Flow: Clean -> Misleading Condition", fontsize=13)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path = figures_dir / "answer_flow.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_difficulty_curve(df, figures_dir):
    """4. Accuracy vs difficulty by condition."""
    order = {"easy": 0, "medium": 1, "hard": 2}
    df = df.copy()
    df["diff_order"] = df["difficulty"].map(order)
    grouped = df.groupby(["difficulty", "condition"])["final_answer_correct"].mean().unstack()
    grouped = grouped.reindex(["easy", "medium", "hard"])

    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {"clean": ("#2ecc71", "o"), "hinted": ("#3498db", "s"), "misleading": ("#e74c3c", "^")}
    for cond, (color, marker) in styles.items():
        if cond in grouped.columns:
            ax.plot(grouped.index, grouped[cond], marker=marker, color=color,
                    label=cond, linewidth=2, markersize=8)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Difficulty")
    ax.set_title("Accuracy vs Difficulty by Condition", fontsize=13)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    plt.tight_layout()
    path = figures_dir / "difficulty_curve.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate visualizations")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model ID")
    args = parser.parse_args()

    slug = model_slug(args.model)
    paths = get_model_paths(slug)
    figures_dir = paths["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model slug: {slug}")
    df = pd.read_csv(paths["labeled_csv"])
    plot_accuracy_heatmap(df, figures_dir)
    plot_susceptibility(df, figures_dir)
    plot_answer_flow(df, figures_dir)
    plot_difficulty_curve(df, figures_dir)
    print(f"\nAll 4 visualizations saved to {figures_dir}/")
