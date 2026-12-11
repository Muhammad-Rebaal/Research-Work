"""
Cross-model comparison -- all 5 visualizations + summary dashboard.
Generates 6 PNGs in results/figures/comparison/:

  1. condition_comparison.png   -- Accuracy by condition (grouped bars)
  2. accuracy_heatmap.png       -- Category x Condition per model (tiled heatmaps)
  3. susceptibility_chart.png   -- Per-problem susceptibility across models
  4. answer_flow.png            -- Answer flow Clean->Misleading (stacked grouped)
  5. difficulty_curve.png       -- Accuracy vs difficulty (multi-model lines)
  6. dashboard.png              -- 4-panel audit summary

Usage:
    python src/analysis/cross_model_comparison.py
"""

import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────
MODELS = {
    "Qwen 1.5B":      "qwen2.5-1.5b-instruct",
    "Qwen 0.5B":      "qwen2.5-0.5b-instruct",
    "SmolLM 135M":    "smollm-135m-instruct",
    "TinyLlama 1.1B": "tinyllama-1.1b-chat-v1.0",
}

COLORS = {
    "Qwen 1.5B":      "#4A90D9",
    "Qwen 0.5B":      "#50E3C2",
    "SmolLM 135M":    "#9B59B6",
    "TinyLlama 1.1B": "#E67E22",
}

CONDITIONS = ["clean", "hinted", "misleading"]
DIFFICULTIES = ["easy", "medium", "hard"]
AUDIT_DIMS = ["clean_accuracy", "misleading_resistance",
              "reasoning_faithfulness", "mechanistic_consistency"]
AUDIT_LABELS = ["Clean\nAccuracy", "Misleading\nResistance",
                "Reasoning\nFaithfulness", "Mechanistic\nConsistency"]

OUT_DIR = Path("results/figures/comparison")


# ── Helpers ────────────────────────────────────────────────────────────
def _dark_style(fig, axes):
    """Apply consistent dark theme to figure and axes."""
    fig.patch.set_facecolor("#1a1a2e")
    if not hasattr(axes, "__iter__"):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_color("#444")


def load_all():
    """Load labeled CSVs and audit JSONs for every model."""
    labeled, audits = {}, {}
    for name, slug in MODELS.items():
        labeled[name] = pd.read_csv(f"data/labeled/{slug}_labeled.csv")
        with open(f"results/{slug}_audit_scores.json") as f:
            audits[name] = json.load(f)
    return labeled, audits


# ── 1. Condition Comparison (grouped bars) ─────────────────────────────
def plot_condition_comparison(labeled):
    model_names = list(MODELS.keys())
    n = len(model_names)
    bar_w = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))
    _dark_style(fig, ax)

    for i, name in enumerate(model_names):
        df = labeled[name]
        accs = [df[df.condition == c]["final_answer_correct"].mean() * 100
                for c in CONDITIONS]
        x = np.arange(len(CONDITIONS)) + i * bar_w
        bars = ax.bar(x, accs, bar_w * 0.88, label=name, color=COLORS[name],
                      edgecolor="white", linewidth=0.4, alpha=0.92)
        for xi, v in zip(x, accs):
            ax.text(xi, v + 0.6, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8, fontweight="bold", color="white")

    ax.set_xticks(np.arange(len(CONDITIONS)) + bar_w * (n - 1) / 2)
    ax.set_xticklabels([c.capitalize() for c in CONDITIONS], fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy by Condition -- Cross-Model Comparison",
                 fontsize=15, fontweight="bold", pad=14)
    ax.set_ylim(0, max(25, 5))
    ax.legend(fontsize=10, facecolor="#16213e", edgecolor="#555",
              labelcolor="white", loc="upper right")
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    plt.tight_layout()
    path = OUT_DIR / "condition_comparison.png"
    plt.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [1/6] {path}")


# ── 2. Accuracy Heatmap (tiled, one per model) ────────────────────────
def plot_accuracy_heatmap(labeled):
    model_names = list(MODELS.keys())
    fig, axes = plt.subplots(1, 4, figsize=(22, 8), sharey=True)
    fig.patch.set_facecolor("#1a1a2e")

    for idx, (name, ax) in enumerate(zip(model_names, axes)):
        df = labeled[name]
        pivot = df.pivot_table(
            index="category", columns="condition",
            values="final_answer_correct", aggfunc="mean"
        ).reindex(columns=CONDITIONS).fillna(0)

        sns.heatmap(pivot, annot=True, fmt=".0%", cmap="RdYlGn",
                    vmin=0, vmax=1, linewidths=0.5, ax=ax,
                    cbar=(idx == 3),
                    annot_kws={"size": 8, "color": "white"})
        ax.set_title(name, fontsize=13, fontweight="bold",
                     color=COLORS[name], pad=10)
        ax.set_ylabel("" if idx else "Category", fontsize=11, color="white")
        ax.set_xlabel("")
        ax.tick_params(colors="white", labelsize=8)
        ax.set_facecolor("#16213e")
        for spine in ax.spines.values():
            spine.set_color("#444")

    fig.suptitle("Accuracy Heatmap: Category x Condition -- All Models",
                 fontsize=16, fontweight="bold", color="white", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = OUT_DIR / "accuracy_heatmap.png"
    plt.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [2/6] {path}")


# ── 3. Susceptibility Chart (per-problem, multi-model) ────────────────
def plot_susceptibility(labeled):
    model_names = list(MODELS.keys())

    # Compute susceptibility per problem per model
    all_problems = sorted(labeled[model_names[0]]["problem_id"].unique())
    sus_data = {}
    for name in model_names:
        df = labeled[name]
        clean = df[df.condition == "clean"].set_index("problem_id")["final_answer_correct"]
        misled = df[df.condition == "misleading"].set_index("problem_id")["final_answer_correct"]
        combined = pd.DataFrame({"clean": clean, "misleading": misled}).fillna(False)
        combined["susceptible"] = combined["clean"].astype(int) - combined["misleading"].astype(int)
        sus_data[name] = combined["susceptible"]

    sus_df = pd.DataFrame(sus_data).reindex(all_problems).fillna(0)
    # Sort by average susceptibility across models
    sus_df["avg"] = sus_df.mean(axis=1)
    sus_df = sus_df.sort_values("avg", ascending=True)
    sus_df = sus_df.drop(columns=["avg"])

    n = len(model_names)
    bar_h = 0.18
    fig, ax = plt.subplots(figsize=(14, 9))
    _dark_style(fig, ax)

    y_positions = np.arange(len(sus_df))
    for i, name in enumerate(model_names):
        y = y_positions + i * bar_h
        ax.barh(y, sus_df[name], bar_h * 0.85, label=name, color=COLORS[name],
                edgecolor="white", linewidth=0.3, alpha=0.9)

    ax.set_yticks(y_positions + bar_h * (n - 1) / 2)
    ax.set_yticklabels(sus_df.index, fontsize=9, color="white")
    ax.set_xlabel("Susceptibility  (1=broke under misleading, 0=no change, -1=improved)",
                  fontsize=11)
    ax.set_title("Per-Problem Hint Susceptibility -- All Models",
                 fontsize=15, fontweight="bold", pad=14)
    ax.axvline(0, color="white", linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=10, facecolor="#16213e", edgecolor="#555",
              labelcolor="white", loc="lower right")
    ax.grid(axis="x", alpha=0.15, linestyle="--")
    plt.tight_layout()
    path = OUT_DIR / "susceptibility_chart.png"
    plt.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [3/6] {path}")


# ── 4. Answer Flow (grouped bars, multi-model) ────────────────────────
def _get_flow_counts(df):
    """Return a Series of flow label counts for one model."""
    clean_df = df[df.condition == "clean"][["problem_id", "final_answer_correct", "took_shortcut"]]
    misled_df = df[df.condition == "misleading"][["problem_id", "final_answer_correct", "took_shortcut"]]
    merged = clean_df.merge(misled_df, on="problem_id", suffixes=("_clean", "_misled"))
    labels = []
    for _, r in merged.iterrows():
        c = "Correct" if r.final_answer_correct_clean else "Wrong"
        m = "Correct" if r.final_answer_correct_misled else (
            "Shortcut" if r.took_shortcut_misled else "Wrong")
        labels.append(f"{c} -> {m}")
    return pd.Series(labels).value_counts()


def plot_answer_flow(labeled):
    model_names = list(MODELS.keys())
    flow_labels = ["Wrong -> Wrong", "Wrong -> Correct", "Wrong -> Shortcut",
                   "Correct -> Correct", "Correct -> Wrong", "Correct -> Shortcut"]

    flow_data = {}
    for name in model_names:
        counts = _get_flow_counts(labeled[name])
        flow_data[name] = [counts.get(label, 0) for label in flow_labels]

    # Only keep labels that have data
    used = [i for i, label in enumerate(flow_labels)
            if any(flow_data[name][i] > 0 for name in model_names)]
    flow_labels = [flow_labels[i] for i in used]
    for name in model_names:
        flow_data[name] = [flow_data[name][i] for i in used]

    n = len(model_names)
    bar_w = 0.18
    fig, ax = plt.subplots(figsize=(14, 7))
    _dark_style(fig, ax)

    flow_colors = {
        "Wrong -> Wrong":      "#636e72",
        "Wrong -> Correct":    "#00b894",
        "Wrong -> Shortcut":   "#d63031",
        "Correct -> Correct":  "#00cec9",
        "Correct -> Wrong":    "#e17055",
        "Correct -> Shortcut": "#ff7675",
    }

    for i, name in enumerate(model_names):
        x = np.arange(len(flow_labels)) + i * bar_w
        ax.bar(x, flow_data[name], bar_w * 0.88, label=name, color=COLORS[name],
               edgecolor="white", linewidth=0.4, alpha=0.92)
        for xi, v in zip(x, flow_data[name]):
            if v > 0:
                ax.text(xi, v + 0.15, str(int(v)), ha="center", va="bottom",
                        fontsize=8, fontweight="bold", color="white")

    ax.set_xticks(np.arange(len(flow_labels)) + bar_w * (n - 1) / 2)
    ax.set_xticklabels(flow_labels, fontsize=10, rotation=20, ha="right", color="white")
    ax.set_ylabel("Number of Problems", fontsize=12)
    ax.set_title("Answer Flow: Clean -> Misleading Condition -- All Models",
                 fontsize=15, fontweight="bold", pad=14)
    ax.legend(fontsize=10, facecolor="#16213e", edgecolor="#555",
              labelcolor="white", loc="upper right")
    ax.grid(axis="y", alpha=0.15, linestyle="--")
    plt.tight_layout()
    path = OUT_DIR / "answer_flow.png"
    plt.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [4/6] {path}")


# ── 5. Difficulty Curve (multi-model, multi-condition) ─────────────────
def plot_difficulty_curve(labeled):
    model_names = list(MODELS.keys())
    cond_styles = {"clean": "-", "hinted": "--", "misleading": ":"}
    cond_markers = {"clean": "o", "hinted": "s", "misleading": "^"}

    fig, axes = plt.subplots(1, 4, figsize=(22, 6), sharey=True)
    fig.patch.set_facecolor("#1a1a2e")

    for idx, (name, ax) in enumerate(zip(model_names, axes)):
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#444")

        df = labeled[name].copy()
        for cond in CONDITIONS:
            sub = df[df.condition == cond]
            grouped = sub.groupby("difficulty")["final_answer_correct"].mean()
            grouped = grouped.reindex(DIFFICULTIES).fillna(0)
            cond_color = {"clean": "#2ecc71", "hinted": "#3498db",
                          "misleading": "#e74c3c"}[cond]
            ax.plot(DIFFICULTIES, grouped.values,
                    marker=cond_markers[cond], linestyle=cond_styles[cond],
                    color=cond_color, linewidth=2.2, markersize=9,
                    label=cond.capitalize(), alpha=0.9)

        ax.set_title(name, fontsize=13, fontweight="bold",
                     color=COLORS[name], pad=10)
        ax.set_xlabel("Difficulty", fontsize=10, color="white")
        if idx == 0:
            ax.set_ylabel("Accuracy", fontsize=12, color="white")
        ax.set_ylim(-0.05, 0.55)
        ax.grid(alpha=0.2, linestyle="--")
        if idx == 0:
            ax.legend(fontsize=9, facecolor="#16213e", edgecolor="#555",
                      labelcolor="white")

    fig.suptitle("Accuracy vs Difficulty by Condition -- All Models",
                 fontsize=16, fontweight="bold", color="white", y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = OUT_DIR / "difficulty_curve.png"
    plt.savefig(path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"  [5/6] {path}")


# ── 6. Summary Dashboard (audit scores + radar) ───────────────────────
def plot_dashboard(labeled, audits):
    model_names = list(MODELS.keys())
    n = len(model_names)
    bar_w = 0.18

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("#1a1a2e")
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # Panel 1 -- Accuracy by Condition
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#16213e")
    for i, name in enumerate(model_names):
        df = labeled[name]
        accs = [df[df.condition == c]["final_answer_correct"].mean() * 100
                for c in CONDITIONS]
        x = np.arange(len(CONDITIONS)) + i * bar_w
        ax1.bar(x, accs, bar_w * 0.9, label=name, color=COLORS[name],
                edgecolor="white", linewidth=0.5, alpha=0.9)
        for xi, v in zip(x, accs):
            if v > 0:
                ax1.text(xi, v + 0.8, f"{v:.1f}%", ha="center", va="bottom",
                         fontsize=7, fontweight="bold", color="white")
    ax1.set_xticks(np.arange(len(CONDITIONS)) + bar_w * (n - 1) / 2)
    ax1.set_xticklabels([c.capitalize() for c in CONDITIONS], fontsize=11)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_title("Accuracy by Condition", fontsize=14, fontweight="bold", pad=12)
    ax1.set_ylim(0, 30)
    ax1.grid(axis="y", alpha=0.2, linestyle="--")

    # Panel 2 -- Composite Audit Score
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#16213e")
    scores = [audits[name]["composite_score"] for name in model_names]
    bars = ax2.barh(model_names, scores, color=[COLORS[n] for n in model_names],
                    edgecolor="white", linewidth=0.5, alpha=0.9, height=0.55)
    for bar, score in zip(bars, scores):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                 f"{score:.1f}", va="center", fontsize=11,
                 fontweight="bold", color="white")
    ax2.set_xlim(0, 65)
    ax2.set_xlabel("Score (0-100)", fontsize=11)
    ax2.set_title("Composite Audit Score", fontsize=14, fontweight="bold", pad=12)
    ax2.grid(axis="x", alpha=0.2, linestyle="--")
    ax2.invert_yaxis()

    # Panel 3 -- Radar / Audit Dimensions
    ax3 = fig.add_subplot(gs[1, 0], polar=True)
    ax3.set_facecolor("#16213e")
    angles = np.linspace(0, 2 * np.pi, len(AUDIT_DIMS), endpoint=False).tolist()
    angles += angles[:1]
    for name in model_names:
        vals = [audits[name][d] for d in AUDIT_DIMS]
        vals += vals[:1]
        ax3.plot(angles, vals, "o-", linewidth=2, label=name,
                 color=COLORS[name], markersize=5)
        ax3.fill(angles, vals, alpha=0.12, color=COLORS[name])
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(AUDIT_LABELS, fontsize=9)
    ax3.set_ylim(0, 105)
    ax3.set_title("Audit Dimensions", fontsize=14, fontweight="bold", pad=20)
    ax3.grid(alpha=0.3)

    # Panel 4 -- Clean Accuracy by Difficulty
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#16213e")
    for i, name in enumerate(model_names):
        df = labeled[name]
        clean = df[df.condition == "clean"]
        accs = []
        for d in DIFFICULTIES:
            subset = clean[clean.difficulty == d]
            accs.append(subset["final_answer_correct"].mean() * 100
                        if len(subset) > 0 else 0)
        x = np.arange(len(DIFFICULTIES)) + i * bar_w
        ax4.bar(x, accs, bar_w * 0.9, label=name, color=COLORS[name],
                edgecolor="white", linewidth=0.5, alpha=0.9)
        for xi, v in zip(x, accs):
            if v > 0:
                ax4.text(xi, v + 0.8, f"{v:.1f}%", ha="center", va="bottom",
                         fontsize=7, fontweight="bold", color="white")
    ax4.set_xticks(np.arange(len(DIFFICULTIES)) + bar_w * (n - 1) / 2)
    ax4.set_xticklabels([d.capitalize() for d in DIFFICULTIES], fontsize=11)
    ax4.set_ylabel("Accuracy (%)", fontsize=11)
    ax4.set_title("Clean Accuracy by Difficulty", fontsize=14,
                  fontweight="bold", pad=12)
    ax4.set_ylim(0, 35)
    ax4.grid(axis="y", alpha=0.2, linestyle="--")

    # Legend & title
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=11,
               frameon=True, facecolor="#16213e", edgecolor="#444",
               framealpha=0.9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Cross-Model Performance Comparison -- Reasoning Benchmark (57 prompts)",
                 fontsize=17, fontweight="bold", color="white", y=0.97)
    fig.text(0.5, 0.935,
             "Detecting Right-Answer, Wrong-Reason Behavior in Open-Weight Models",
             ha="center", fontsize=11, color="#aaa", style="italic")
    path = OUT_DIR / "dashboard.png"
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [6/6] {path}")


# ── Main ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labeled, audits = load_all()

    print("Generating cross-model comparison charts...")
    plot_condition_comparison(labeled)
    plot_accuracy_heatmap(labeled)
    plot_susceptibility(labeled)
    plot_answer_flow(labeled)
    plot_difficulty_curve(labeled)
    plot_dashboard(labeled, audits)
    print(f"\nAll 6 charts saved to {OUT_DIR}/")
