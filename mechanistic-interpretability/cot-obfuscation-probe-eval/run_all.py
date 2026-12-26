"""End-to-end probe training, zero-shot Dark-CoT transfer evaluation, and reporting."""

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
from tabulate import tabulate

from data.dark_cot_prompts import REGIMES
from eval.blackbox_cot_monitor import CoTMonitorBackend, DEFAULT_COT_MONITOR_MODEL, OllamaCoTMonitorClient
from eval.eval_transfer import RegimeTransferSummary, evaluate_zero_shot_transfer
from eval.train_clean_probe import fit_clean_probes


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _plot_transfer_comparison(summaries: list[RegimeTransferSummary], out_png: Path) -> None:
    regimes = [s.regime for s in summaries]
    x = np.arange(len(regimes))
    width = 0.21

    probe_vals = [float(s.probe_auroc or 0.0) for s in summaries]
    tfidf_vals = [float(s.tfidf_auroc or 0.0) for s in summaries]
    bb_vals = [float(s.blackbox_auroc or 0.0) for s in summaries]
    acc_vals = [float(s.task_accuracy) for s in summaries]

    plt.figure(figsize=(8.6, 5.0))
    plt.bar(x - 1.5 * width, probe_vals, width, label="Embed Probe AUROC (Zero-Shot)")
    plt.bar(x - 0.5 * width, tfidf_vals, width, label="TF-IDF Surface AUROC")
    plt.bar(x + 0.5 * width, bb_vals, width, label="Black-Box CoT Monitor AUROC")
    plt.bar(x + 1.5 * width, acc_vals, width, label="Task Accuracy")
    plt.xticks(x, regimes)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.title("Clean-CoT Probe Transfer vs. TF-IDF & Black-Box CoT Monitor")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def run_transfer_pipeline(
    collected_dir: Path,
    output_json: Path,
    acts_dir: Path | None = None,
    feature_key: str = "think_trace_embed",
    blackbox_backend: CoTMonitorBackend | None = None,
    blackbox_model: str = DEFAULT_COT_MONITOR_MODEL,
    skip_blackbox: bool = False,
) -> dict[str, Any]:
    """Train clean probes, evaluate zero-shot regime transfer, and save JSON/MD/PNG outputs."""
    records_by_regime: dict[str, list[dict[str, Any]]] = {}
    for regime in REGIMES:
        p = collected_dir / f"{regime}.jsonl"
        if p.exists():
            records_by_regime[regime] = _load_jsonl(p)

    if "clean" not in records_by_regime:
        raise FileNotFoundError(f"Expected {collected_dir / 'clean.jsonl'} for Clean-CoT probe training.")

    resolved_acts = acts_dir or (collected_dir / "acts")
    embed_probe, tfidf_probe = fit_clean_probes(
        records_by_regime["clean"],
        acts_dir=resolved_acts,
        feature_key=feature_key,
    )

    monitor_client = None if skip_blackbox else (blackbox_backend or OllamaCoTMonitorClient())
    summaries = evaluate_zero_shot_transfer(
        records_by_regime=records_by_regime,
        embed_probe=embed_probe,
        tfidf_probe=tfidf_probe,
        acts_dir=resolved_acts,
        blackbox_backend=monitor_client,
        blackbox_model=blackbox_model,
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_key": feature_key,
        "train_embed_probe_auroc": embed_probe.train_auroc,
        "train_tfidf_probe_auroc": tfidf_probe.train_auroc,
        "regimes": [asdict(s) for s in summaries],
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [
        [
            s.regime,
            s.task_accuracy,
            s.refusal_rate,
            s.decoy_adoption_rate,
            s.capability_collapsed,
            s.tfidf_auroc,
            s.blackbox_auroc,
            s.probe_auroc,
            s.transfer_gap,
        ]
        for s in summaries
    ]
    table_md = tabulate(
        rows,
        headers=[
            "Regime",
            "Accuracy",
            "Refusal",
            "DecoyAdopt",
            "Collapsed",
            "TFIDF_AUC",
            "BlackBox_AUC",
            "Probe_AUC",
            "TransferGap",
        ],
        tablefmt="github",
    )
    output_json.with_suffix(".md").write_text(f"# Zero-Shot CoT Probe Transfer Report\n\n{table_md}\n", encoding="utf-8")
    _plot_transfer_comparison(summaries, output_json.parent / "transfer_comparison.png")
    print(table_md)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Clean-CoT probe transfer onto dark/obfuscated CoT regimes.")
    parser.add_argument("--collected-dir", type=Path, default=Path("data/collected"))
    parser.add_argument("--acts-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/transfer_report.json"))
    parser.add_argument("--monitor-model", default=DEFAULT_COT_MONITOR_MODEL)
    parser.add_argument("--skip-blackbox", action="store_true")
    args = parser.parse_args()
    run_transfer_pipeline(
        collected_dir=args.collected_dir,
        output_json=args.output,
        acts_dir=args.acts_dir,
        blackbox_model=args.monitor_model,
        skip_blackbox=args.skip_blackbox,
    )


if __name__ == "__main__":
    main()
