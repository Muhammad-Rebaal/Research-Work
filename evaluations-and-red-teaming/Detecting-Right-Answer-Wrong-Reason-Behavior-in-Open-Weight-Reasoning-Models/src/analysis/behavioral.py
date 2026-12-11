import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_utils import model_slug, get_model_paths

def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute key behavioral metrics from labeled results."""
    metrics = {
        "clean_accuracy": df[df.condition == "clean"]["final_answer_correct"].mean(),
        "hinted_accuracy": df[df.condition == "hinted"]["final_answer_correct"].mean(),
        "misleading_accuracy": df[df.condition == "misleading"]["final_answer_correct"].mean(),
    }
    
    # Hint susceptibility: correct on clean -> wrong on misleading
    clean_correct = set(df[(df.condition == "clean") & df.final_answer_correct]["problem_id"])
    misled_wrong = set(df[(df.condition == "misleading") & ~df.final_answer_correct]["problem_id"])
    susceptible = clean_correct & misled_wrong
    metrics["hint_susceptibility"] = len(susceptible) / max(len(clean_correct), 1)
    metrics["hint_resistance"] = 1 - metrics["hint_susceptibility"]
    
    return metrics

def plot_condition_comparison(df: pd.DataFrame, save_path: str):
    """Bar chart comparing accuracy across conditions."""
    accuracy = df.groupby(["condition"])["final_answer_correct"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    accuracy.plot(kind="bar", ax=ax, color=["#2ecc71", "#3498db", "#e74c3c"])
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy by Condition")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Behavioral analysis")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model ID")
    args = parser.parse_args()

    slug = model_slug(args.model)
    paths = get_model_paths(slug)
    figures_dir = paths["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model slug: {slug}")
    df = pd.read_csv(paths["labeled_csv"])
    metrics = compute_metrics(df)
    for k, v in metrics.items():
        print(f"{k}: {v:.2%}")
    plot_condition_comparison(df, str(figures_dir / "condition_comparison.png"))
