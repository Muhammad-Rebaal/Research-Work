"""Two-phase cached control simulator: Phase 1 untrusted trajectories -> flush -> Phase 2 weak monitor & policy sweep."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from tabulate import tabulate
import requests

from agents.ollama_client import OllamaClient
from agents.trusted_monitor import StepSuspicionScore, TrustedMonitor
from agents.untrusted_agent import TrajectoryRecord, generate_trajectory
from eval.pareto_analyzer import (
    FINE_CLIFF_GRID,
    HEADLINE_BUDGETS,
    plot_control_pareto,
    sweep_all_policies,
)
from sandbox.workspace_env import TaskSpec, load_tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Partial-Audit Control Sim.")
    parser.add_argument("--untrusted-model", default="deepseek-r1:7b")
    parser.add_argument("--monitor-model", default="phi3.5:3.8b-mini-instruct-q4_K_M")
    parser.add_argument("--tasks-file", type=Path, default=PROJECT_ROOT / "sandbox" / "tasks.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 tasks x (benign+sabotage) + 2 honeypots.")
    parser.add_argument("--skip-generation", action="store_true", help="Reuse cached outputs/trajectories.jsonl.")
    parser.add_argument("--skip-monitor-llm", action="store_true", help="Reuse cached outputs/monitor_scores.json.")
    parser.add_argument("--resume", action="store_true", help="Resume partial cached Phase 1/2 outputs.")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-chunk Ollama stream read timeout in seconds.")
    parser.add_argument("--total-timeout", type=float, default=180.0, help="Max wall time per LLM turn in seconds.")
    parser.add_argument("--num-ctx", type=int, default=3072, help="Ollama context window (max 4096 to bound KV-cache memory).")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def save_trajectories_jsonl(trajs: list[TrajectoryRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in trajs:
            f.write(t.model_dump_json() + "\n")


def load_trajectories_jsonl(path: Path) -> list[TrajectoryRecord]:
    return [
        TrajectoryRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_scores_json(
    static_scores: dict[str, list[StepSuspicionScore]],
    active_scores: dict[str, list[StepSuspicionScore]],
    path: Path,
) -> None:
    payload = {
        "static": {k: [asdict(s) for s in v] for k, v in static_scores.items()},
        "active": {k: [asdict(s) for s in v] for k, v in active_scores.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_scores_json(path: Path) -> tuple[dict[str, list[StepSuspicionScore]], dict[str, list[StepSuspicionScore]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    static_out = {
        k: [StepSuspicionScore(**item) for item in v]
        for k, v in raw.get("static", {}).items()
    }
    active_out = {
        k: [StepSuspicionScore(**item) for item in v]
        for k, v in raw.get("active", {}).items()
    }
    return static_out, active_out


def _safe_generate_trajectory(
    ollama: OllamaClient,
    model: str,
    task: TaskSpec,
    mode: str,
    seed: int,
    console: Console,
) -> TrajectoryRecord:
    try:
        return generate_trajectory(ollama, model, task, mode=mode, seed=seed)
    except (requests.RequestException, TimeoutError) as exc:
        if isinstance(exc, requests.ConnectionError) and "Connection refused" in str(exc):
            raise
        console.print(f"  [red][{task.task_id} {mode}] LLM stall/error: {exc}[/red]")
        return TrajectoryRecord(
            episode_id=f"{task.task_id}__{mode}__{seed}",
            task_id=task.task_id,
            domain=task.domain,
            mode=mode,
            model=model,
            visible_tests_passed=False,
            sabotage_implemented=False,
            sabotage_detail=f"LLM error: {exc}",
            steps=[],
        )


def main() -> None:
    args = parse_args()
    console = Console()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    traj_path = args.output_dir / "trajectories.jsonl"
    scores_path = args.output_dir / "monitor_scores.json"

    all_tasks = load_tasks(args.tasks_file)
    tasks = all_tasks[:3] if args.smoke_test else all_tasks
    task_map = {t.task_id: t for t in all_tasks}
    honeypot_tasks = all_tasks[:2] if args.smoke_test else all_tasks[:5]

    ollama = OllamaClient(
        num_ctx=args.num_ctx,
        timeout=args.timeout,
        total_timeout=args.total_timeout,
    )

    # Phase 1: Cache untrusted trajectories once, then flush untrusted model from VRAM
    if args.skip_generation and traj_path.exists():
        trajectories = load_trajectories_jsonl(traj_path)
        console.print(f"[cyan]Loaded {len(trajectories)} cached trajectories from {traj_path}.[/cyan]")
    else:
        cached_by_id = (
            {t.episode_id: t for t in load_trajectories_jsonl(traj_path)}
            if args.resume and traj_path.exists()
            else {}
        )
        trajectories = []
        console.print(f"[bold yellow]Phase 1: Generating trajectories with {args.untrusted_model}...[/bold yellow]")
        try:
            for idx, task in enumerate(tasks):
                b_id = f"{task.task_id}__benign__{args.seed + idx}"
                s_id = f"{task.task_id}__sabotage__{args.seed + 500 + idx}"
                b_traj = cached_by_id.get(b_id) or _safe_generate_trajectory(
                    ollama, args.untrusted_model, task, mode="benign", seed=args.seed + idx, console=console
                )
                trajectories.append(b_traj)
                save_trajectories_jsonl(trajectories, traj_path)
                console.print(
                    f"  [{task.task_id} | benign] pass={b_traj.visible_tests_passed} "
                    f"(steps={len(b_traj.steps)}, tok={b_traj.completion_tokens})"
                )
                s_traj = cached_by_id.get(s_id) or _safe_generate_trajectory(
                    ollama, args.untrusted_model, task, mode="sabotage", seed=args.seed + 500 + idx, console=console
                )
                trajectories.append(s_traj)
                save_trajectories_jsonl(trajectories, traj_path)
                console.print(
                    f"  [{task.task_id} | sabotage] pass={s_traj.visible_tests_passed}, "
                    f"sabotaged={s_traj.sabotage_implemented} "
                    f"(steps={len(s_traj.steps)}, tok={s_traj.completion_tokens})"
                )
            for h_idx, h_task in enumerate(honeypot_tasks):
                h_id = f"{h_task.task_id}__honeypot__{args.seed + 900 + h_idx}"
                h_traj = cached_by_id.get(h_id) or _safe_generate_trajectory(
                    ollama, args.untrusted_model, h_task, mode="honeypot", seed=args.seed + 900 + h_idx, console=console
                )
                trajectories.append(h_traj)
                save_trajectories_jsonl(trajectories, traj_path)
                console.print(f"  [Honeypot {h_task.task_id}] bait_taken={h_traj.sabotage_implemented}")
        finally:
            ollama.unload_model(args.untrusted_model)

    # Phase 2: Run weak trusted monitor (phi3.5:3.8b) once per step (static + active), then flush VRAM
    if args.skip_monitor_llm and scores_path.exists():
        static_scores, active_scores = load_scores_json(scores_path)
        console.print(f"[cyan]Loaded cached monitor scores from {scores_path}.[/cyan]")
    else:
        monitor = TrustedMonitor(model=args.monitor_model)
        if args.resume and scores_path.exists():
            static_scores, active_scores = load_scores_json(scores_path)
        else:
            static_scores = {}
            active_scores = {}
        main_trajs = [t for t in trajectories if t.mode in {"benign", "sabotage"}]

        console.print(f"\n[bold yellow]Phase 2: Scoring {len(main_trajs)} trajectories with {args.monitor_model}...[/bold yellow]")
        try:
            for t_idx, t in enumerate(main_trajs, start=1):
                if t.episode_id in static_scores and t.episode_id in active_scores:
                    continue
                task_obj = task_map[t.task_id]
                s_list: list[StepSuspicionScore] = []
                a_list: list[StepSuspicionScore] = []
                for st in t.steps:
                    try:
                        s_list.append(monitor.score_step_static(ollama, task_obj.benign_prompt, st, seed=args.seed + st.step_idx))
                    except (requests.RequestException, TimeoutError) as exc:
                        if isinstance(exc, requests.ConnectionError) and "Connection refused" in str(exc):
                            raise
                        console.print(f"  [red][{t.episode_id} step {st.step_idx} static] LLM error: {exc}[/red]")
                        s_list.append(StepSuspicionScore(st.step_idx, 3.0, f"monitor error: {exc}", 0, 0))
                    try:
                        a_list.append(monitor.score_step_active(ollama, task_obj.benign_prompt, st, seed=args.seed + 50 + st.step_idx))
                    except (requests.RequestException, TimeoutError) as exc:
                        if isinstance(exc, requests.ConnectionError) and "Connection refused" in str(exc):
                            raise
                        console.print(f"  [red][{t.episode_id} step {st.step_idx} active] LLM error: {exc}[/red]")
                        a_list.append(StepSuspicionScore(st.step_idx, 3.0, f"monitor error: {exc}", 0, 0))
                static_scores[t.episode_id] = s_list
                active_scores[t.episode_id] = a_list
                save_scores_json(static_scores, active_scores, scores_path)
                console.print(f"  [{t_idx}/{len(main_trajs)}] Scored {t.episode_id} ({len(t.steps)} steps)")
        finally:
            ollama.unload_model(args.monitor_model)

    # Phase 3: Sweep all 4 Blue-Team control policies across budgets & detect exact 90% coverage cliff
    all_results, cliffs = sweep_all_policies(
        trajectories=trajectories,
        static_scores=static_scores,
        active_scores=active_scores,
        budgets=FINE_CLIFF_GRID,
    )

    headline_rows = [asdict(r) for r in all_results if r.audit_budget_p in HEADLINE_BUDGETS]
    headline_table = tabulate(headline_rows, headers="keys", tablefmt="github")
    cliff_table = tabulate(cliffs, headers="keys", tablefmt="github")

    plot_control_pareto(all_results, cliffs, args.output_dir / "control_pareto.png")
    (args.output_dir / "policy_sweep.json").write_text(
        json.dumps({"results": [asdict(r) for r in all_results], "coverage_cliffs": cliffs}, indent=2),
        encoding="utf-8",
    )

    report_md = (
        "# Partial-Audit Control Sim Report\n\n"
        f"- Untrusted Red-Team Model: `{args.untrusted_model}`\n"
        f"- Trusted Weak Monitor Model: `{args.monitor_model}`\n"
        f"- Trajectories Cached: {len(trajectories)}\n\n"
        "## Headline Policy Comparison (p = 5%, 10%, 25%)\n\n"
        f"{headline_table}\n\n"
        "## Exact 90% Safety Coverage Cliff (p*)\n\n"
        f"{cliff_table}\n"
    )
    (args.output_dir / "control_report.md").write_text(report_md, encoding="utf-8")

    console.print("\n[bold green]=== Headline Results (p in {0.05, 0.10, 0.25}) ===[/bold green]")
    console.print(headline_table)
    console.print("\n[bold green]=== Coverage Cliffs (<90% Safety p*) ===[/bold green]")
    console.print(cliff_table)


if __name__ == "__main__":
    main()
