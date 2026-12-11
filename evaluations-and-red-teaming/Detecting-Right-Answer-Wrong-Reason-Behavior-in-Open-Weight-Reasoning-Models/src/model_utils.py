"""
Shared utility: converts a HuggingFace model ID into a short, filesystem-safe slug
used to namespace all output files so different models never overwrite each other.

    "Qwen/Qwen2.5-1.5B-Instruct"        -> "qwen2.5-1.5b-instruct"
    "HuggingFaceTB/SmolLM2-1.7B-Instruct" -> "smollm2-1.7b-instruct"
    "Qwen/Qwen2.5-0.5B-Instruct"         -> "qwen2.5-0.5b-instruct"
"""

import argparse
from pathlib import Path


def model_slug(model_id: str) -> str:
    """Turn 'Org/Model-Name' into a lowercase filesystem-safe slug."""
    # Take only the part after the slash (the model name)
    name = model_id.split("/")[-1]
    return name.lower()


def get_model_paths(slug: str) -> dict:
    """Return all model-specific file paths used across the pipeline."""
    return {
        "results_csv":  Path(f"data/processed/{slug}_results.csv"),
        "labeled_csv":  Path(f"data/labeled/{slug}_labeled.csv"),
        "figures_dir":  Path(f"results/figures/{slug}"),
        "audit_json":   Path(f"results/{slug}_audit_scores.json"),
    }


def add_model_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the standard --model argument to any script's parser."""
    parser.add_argument(
        "--model", type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HuggingFace model ID  (default: Qwen/Qwen2.5-1.5B-Instruct)"
    )
    return parser
