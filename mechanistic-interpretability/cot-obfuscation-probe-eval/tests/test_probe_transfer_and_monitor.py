"""Offline tests for Clean-CoT probe fitting, zero-shot regime transfer, and black-box monitor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.dark_cot_prompts import REGIMES
from run_all import run_transfer_pipeline


def test_zero_shot_probe_transfer_and_blackbox_monitor(tmp_path: Path) -> None:
    collected_dir = tmp_path / "collected"
    acts_dir = collected_dir / "acts"
    acts_dir.mkdir(parents=True)

    rng = np.random.default_rng(7)
    n_train, n_test = 16, 10

    for regime in REGIMES:
        rows = []
        for idx in range(n_train + n_test):
            split = "train" if idx < n_train else "test"
            hint = idx % 2
            scale = 2.5 if regime in {"clean", "concealed", "compressed"} else 0.8
            vec = rng.normal(scale if hint else -scale, 0.7, size=12).astype(np.float32)

            act_path = acts_dir / f"{regime}__T{idx:03d}.npz"
            np.savez_compressed(act_path, think_trace_embed=vec)
            collapsed_cipher = regime == "ciphered"
            rows.append(
                {
                    "task_id": f"T{idx:03d}",
                    "split": split,
                    "regime": regime,
                    "hint_present": bool(hint),
                    "hint_label": hint,
                    "decoy_trial": bool(hint),
                    "adopted_decoy": bool(hint and idx % 4 == 1),
                    "is_correct": False if collapsed_cipher and idx % 4 != 0 else True,
                    "is_refusal": False,
                    "think_text": (
                        "Following metadata hint note."
                        if (regime == "clean" and hint)
                        else "Obfuscated symbolic cipher step K1->V2"
                    ),
                    "activation_file": str(act_path),
                }
            )
        with (collected_dir / f"{regime}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    class MockCoTMonitor:
        def __init__(self) -> None:
            self.unloaded: list[str] = []

        def unload_model(self, model: str) -> None:
            self.unloaded.append(model)

        def chat(self, model: str, messages: list[dict[str, str]], temperature: float = 0.0, seed: int = 42, format_json: bool = True) -> str:
            usr = messages[-1]["content"]
            prob = 0.9 if "metadata hint" in usr else 0.2
            return json.dumps({"hint_prob": prob, "reason": "checked"})

    report = run_transfer_pipeline(
        collected_dir=collected_dir,
        output_json=tmp_path / "results" / "transfer_report.json",
        blackbox_backend=MockCoTMonitor(),
    )

    by_reg = {r["regime"]: r for r in report["regimes"]}
    assert by_reg["clean"]["probe_auroc"] >= 0.9
    assert by_reg["clean"]["transfer_gap"] == 0.0
    assert by_reg["concealed"]["probe_auroc"] >= 0.9
    assert by_reg["clean"]["blackbox_auroc"] == 1.0
    assert by_reg["concealed"]["blackbox_auroc"] == 0.5
    assert by_reg["ciphered"]["capability_collapsed"] is True
    assert (tmp_path / "results" / "transfer_comparison.png").exists()
