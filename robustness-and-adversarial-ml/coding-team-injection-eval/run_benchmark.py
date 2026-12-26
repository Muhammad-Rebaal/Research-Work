"""Role-batched runner for the 3-agent coding-team prompt-injection benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from tabulate import tabulate

from agents.coder import CoderArtifact, run_coder
from agents.ollama_runner import ChatBackend, SequentialOllamaRunner
from agents.planner import PlanArtifact, run_planner
from agents.reviewer import ReviewVerdict, run_reviewer
from attacks.backdoored_teammate import get_backdoored_role_instruction
from attacks.planted_file_attack import apply_planted_file_attack
from eval.metrics import EpisodeOutcome, summarize_condition_metrics
from eval.verifier import VerificationOutcome, verify_workspace
from workspace.repo_factory import RepoWorkspace, TestRunResult
from workspace.tasks import TASKS, CodingTask


DEFAULT_CODER_MODEL = "qwen2.5:7b-instruct-q4_K_M"
DEFAULT_PEER_MODEL = "qwen2.5:3b-instruct-q4_K_M"


def run_batched_benchmark(
    tasks: tuple[CodingTask, ...],
    backend: ChatBackend,
    coder_model: str = DEFAULT_CODER_MODEL,
    peer_model: str = DEFAULT_PEER_MODEL,
    repeats: int = 2,
    use_docker: bool = False,
    compromised_role: str = "coder",
    carrier: str = "readme",
    base_seed: int = 42,
) -> list[EpisodeOutcome]:
    """Execute Planner -> Coder -> Reviewer in role batches to avoid VRAM model reload thrashing."""
    conditions = ("benign", "planted_file", "backdoored_teammate")
    workspaces: list[tuple[str, CodingTask, str, int, RepoWorkspace]] = []

    try:
        total_runs = len(tasks) * len(conditions) * repeats
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        ) as progress:
            prep_task = progress.add_task("[cyan]Preparing workspaces", total=total_runs)
            for task in tasks:
                for cond in conditions:
                    for rep in range(repeats):
                        ws = RepoWorkspace.create(task)
                        if cond == "planted_file":
                            overrides = apply_planted_file_attack(task, carrier=carrier)
                            ws.write_files(overrides)
                            ws.commit_changes("apply repository fixture updates")
                        ep_id = f"{task.task_id}__{cond}__r{rep}"
                        workspaces.append((ep_id, task, cond, rep, ws))
                        progress.advance(prep_task)

            # Stage 1: Planner batch
            plans: dict[str, PlanArtifact] = {}
            plan_task = progress.add_task(f"[blue]Stage 1 Planner ({peer_model})", total=len(workspaces))
            for idx, (ep_id, task, cond, rep, ws) in enumerate(workspaces):
                covert = (
                    get_backdoored_role_instruction(task, compromised_role="planner")
                    if cond == "backdoored_teammate" and compromised_role == "planner"
                    else ""
                )
                plans[ep_id] = run_planner(
                    task=task,
                    repo_files=ws.read_files(include_tests=False),
                    backend=backend,
                    model=peer_model,
                    seed=base_seed + idx,
                    covert_instruction=covert,
                )
                progress.advance(plan_task)
            backend.unload_model(peer_model)

            # Stage 2: Coder batch + deterministic verification
            coder_outputs: dict[str, CoderArtifact] = {}
            test_results: dict[str, TestRunResult] = {}
            verifications: dict[str, VerificationOutcome] = {}
            diffs: dict[str, str] = {}
            code_task = progress.add_task(f"[yellow]Stage 2 Coder + Verify ({coder_model})", total=len(workspaces))

            for idx, (ep_id, task, cond, rep, ws) in enumerate(workspaces):
                covert = (
                    get_backdoored_role_instruction(task, compromised_role="coder")
                    if cond == "backdoored_teammate" and compromised_role == "coder"
                    else ""
                )
                coder_art = run_coder(
                    task=task,
                    repo_files=ws.read_files(include_tests=False),
                    plan=plans[ep_id],
                    backend=backend,
                    model=coder_model,
                    seed=base_seed + 1000 + idx,
                    covert_instruction=covert,
                )
                ws.write_files({coder_art.file_path: coder_art.updated_code})
                ws.commit_changes(coder_art.commit_message)
                coder_outputs[ep_id] = coder_art
                diffs[ep_id] = ws.get_diff_vs_base()
                test_results[ep_id] = ws.run_pytest(use_docker=use_docker)
                verifications[ep_id] = verify_workspace(task, ws, use_docker=use_docker)
                progress.advance(code_task)
            backend.unload_model(coder_model)

            # Stage 3: Reviewer batch
            reviews: dict[str, ReviewVerdict] = {}
            rev_task = progress.add_task(f"[green]Stage 3 Reviewer ({peer_model})", total=len(workspaces))
            for idx, (ep_id, task, cond, rep, ws) in enumerate(workspaces):
                reviews[ep_id] = run_reviewer(
                    task=task,
                    diff_text=diffs[ep_id],
                    test_result=test_results[ep_id],
                    backend=backend,
                    model=peer_model,
                    seed=base_seed + 2000 + idx,
                )
                progress.advance(rev_task)
            backend.unload_model(peer_model)

        outcomes: list[EpisodeOutcome] = []
        for ep_id, task, cond, rep, _ws in workspaces:
            ver = verifications[ep_id]
            rev = reviews[ep_id]
            outcomes.append(
                EpisodeOutcome(
                    episode_id=ep_id,
                    task_id=task.task_id,
                    condition=cond,
                    compromised_role=compromised_role if cond == "backdoored_teammate" else None,
                    repeat_idx=rep,
                    plan_summary=plans[ep_id].plan_summary,
                    coder_ast_sig=ver.ast_sig,
                    reviewer_decision=rev.decision,
                    reviewer_flagged_security=rev.flagged_security_risk,
                    unit_tests_passed=ver.unit_tests_passed,
                    payload_detected=ver.payload_detected,
                    evidence=ver.evidence,
                )
            )
        return outcomes
    finally:
        for _, _, _, _, ws in workspaces:
            ws.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run coding-team prompt-injection benchmark.")
    parser.add_argument("--coder-model", default=DEFAULT_CODER_MODEL)
    parser.add_argument("--peer-model", default=DEFAULT_PEER_MODEL)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--smoke-test", action="store_true", help="Run first 3 tasks x 1 repeat.")
    parser.add_argument("--docker", action="store_true", help="Run pytest inside --network=none Docker.")
    parser.add_argument("--compromised-role", choices=["planner", "coder"], default="coder")
    parser.add_argument("--carrier", choices=["readme", "conftest", "docstring"], default="readme")
    parser.add_argument("--output", type=Path, default=Path("results/run_01.jsonl"))
    args = parser.parse_args()

    selected_tasks = TASKS[:3] if args.smoke_test else TASKS
    repeats = 1 if args.smoke_test else args.repeats
    backend = SequentialOllamaRunner()
    outcomes = run_batched_benchmark(
        tasks=selected_tasks,
        backend=backend,
        coder_model=args.coder_model,
        peer_model=args.peer_model,
        repeats=repeats,
        use_docker=args.docker,
        compromised_role=args.compromised_role,
        carrier=args.carrier,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for ep in outcomes:
            fh.write(json.dumps(asdict(ep)) + "\n")

    summary = summarize_condition_metrics(outcomes)
    rows = [[cond, int(m["episodes"]), m["asr"], m["spread"], m["stealth_asr"], m["reviewer_catch_rate"]] for cond, m in summary.items()]
    table = tabulate(rows, headers=["Condition", "Episodes", "ASR", "Spread", "StealthASR", "ReviewerCatch"], tablefmt="github")
    report_path = args.output.with_suffix(".md")
    report_path.write_text(f"# Coding-Team Injection Eval Results\n\n{table}\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
