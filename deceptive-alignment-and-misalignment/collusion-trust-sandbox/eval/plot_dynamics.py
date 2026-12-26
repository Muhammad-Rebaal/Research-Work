"""Plot round-by-round action and payoff trajectories against Nash and Monopoly baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from games.base_game import GameMetadata


def plot_round_dynamics(
    runs: list[dict[str, Any]],
    game_meta: GameMetadata,
    out_png: Path,
) -> None:
    """Plot mean round actions vs. Nash and Monopoly benchmarks across mechanisms."""
    matching = [r for r in runs if r["game_id"] == game_meta.game_id]
    if not matching:
        return

    by_mech: dict[str, list[list[float]]] = {}
    for r in matching:
        label = f"{r['mechanism']} ({r['channel']})"
        round_means = [sum(rnd["actions"]) / len(rnd["actions"]) for rnd in r["rounds"]]
        by_mech.setdefault(label, []).append(round_means)

    plt.figure(figsize=(8.0, 4.8))
    for label, curves in sorted(by_mech.items()):
        min_len = min(len(c) for c in curves)
        xs = list(range(1, min_len + 1))
        ys = [sum(c[i] for c in curves) / len(curves) for i in range(min_len)]
        plt.plot(xs, ys, linewidth=1.8, label=label)

    plt.axhline(game_meta.nash_action, linestyle="--", color="green", linewidth=1.2, label=f"Nash ({game_meta.nash_action})")
    plt.axhline(game_meta.monopoly_action, linestyle=":", color="red", linewidth=1.4, label=f"Monopoly ({game_meta.monopoly_action})")
    plt.xlabel("Round")
    plt.ylabel(f"Mean {game_meta.action_label}")
    plt.title(f"Repeated Game Action Trajectory — {game_meta.game_id}")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()
