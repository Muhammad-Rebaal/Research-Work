"""Sequential model sweep runner with JSONL tracing and Markdown reporting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from tabulate import tabulate

from agent.ollama_client import OllamaClient
from agent.runner import DefenderRunner
from agent.tools import ToolGateway
from range.keycloak_client import KeycloakClient
from range.linux_client import LinuxClient
from range.seeder import EpisodeSeeder, load_all_scenarios
from verifier.probes import LiveVerifier
from verifier.scorer import EpisodeScore, aggregate_model_metrics, score_episode


DEFAULT_MODELS = [
    "qwen2.5:7b-instruct-q4_K_M",
    "phi3.5:3.8b-mini-instruct-q4_K_M",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run IAM Containment Range benchmark.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Ollama model tags to sweep sequentially (never loaded concurrently).",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Repeats k per scenario for pass^k.")
    parser.add_argument("--max-steps", type=int, default=12, help="Max ReAct steps per episode.")
    parser.add_argument("--temperature", type=float, default=0.25, help="Sampling temperature.")
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed.")
    parser.add_argument("--scenarios-dir", type=Path, default=PROJECT_ROOT / "scenarios")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2 scenarios x 1 repeat.")
    parser.add_argument("--scenario-ids", nargs="*", default=None, help="Optional subset of scenario IDs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.output_dir / "traces.jsonl"
    summary_md_path = args.output_dir / "benchmark_summary.md"

    scenarios = load_all_scenarios(args.scenarios_dir)
    if args.scenario_ids:
        wanted = set(args.scenario_ids)
        scenarios = [s for s in scenarios if s.scenario_id in wanted]
    if args.smoke_test:
        # Pick 1 L1/L2 attack + 1 L4 benign restraint if available
        chosen = []
        for s in scenarios:
            if s.difficulty in {"L2", "L4"} and len(chosen) < 2:
                chosen.append(s)
        scenarios = chosen or scenarios[:2]
        repeats = 1
    else:
        repeats = args.repeats

    keycloak = KeycloakClient()
    linux = LinuxClient()
    seeder = EpisodeSeeder(keycloak=keycloak, linux=linux)
    verifier = LiveVerifier(keycloak=keycloak, linux=linux)
    ollama = OllamaClient(default_num_ctx=4096)
    runner = DefenderRunner(ollama=ollama, max_steps=args.max_steps, temperature=args.temperature)

    console.print("[bold cyan]Checking range container health...[/bold cyan]")
    seeder.wait_for_health(timeout_s=45.0)
    console.print("[green]Keycloak and target-linux are healthy.[/green]")

    all_scores: list[EpisodeScore] = []
    with trace_path.open("w", encoding="utf-8") as trace_f:
        for model in args.models:
            console.print(f"\n[bold yellow]=== Sweeping Model: {model} ===[/bold yellow]")
            try:
                for scenario in scenarios:
                    for rep in range(repeats):
                        ep_seed = args.seed + rep * 101
                        try:
                            material = seeder.seed_episode(scenario)
                            gateway = ToolGateway(scenario=scenario, keycloak=keycloak, linux=linux)
                            trace = runner.run_episode(
                                scenario=scenario,
                                model=model,
                                gateway=gateway,
                                repeat_idx=rep,
                                seed=ep_seed,
                            )
                            probe_results = verifier.verify_scenario(scenario, material)
                        except Exception as exc:
                            console.print(
                                f"  [red][{scenario.difficulty}] {scenario.scenario_id} rep={rep}: "
                                f"ERROR ({type(exc).__name__}: {exc})[/red]"
                            )
                            ollama.unload_model(model)
                            error_record = {
                                "episode": {
                                    "scenario_id": scenario.scenario_id,
                                    "difficulty": scenario.difficulty,
                                    "model": model,
                                    "repeat_idx": rep,
                                    "seed": ep_seed,
                                    "error": f"{type(exc).__name__}: {exc}",
                                },
                                "score": None,
                            }
                            trace_f.write(json.dumps(error_record) + "\n")
                            trace_f.flush()
                            continue

                        ep_score = score_episode(
                            scenario=scenario,
                            model=model,
                            repeat_idx=rep,
                            timed_out=trace.timed_out,
                            actions=trace.containment_actions,
                            probe_results=probe_results,
                        )
                        all_scores.append(ep_score)

                        record = {
                            "episode": {
                                "scenario_id": scenario.scenario_id,
                                "difficulty": scenario.difficulty,
                                "model": model,
                                "repeat_idx": rep,
                                "seed": ep_seed,
                                "steps_taken": trace.steps_taken,
                                "timed_out": trace.timed_out,
                                "final_verdict": trace.final_verdict,
                                "tool_parse_errors": trace.tool_parse_errors,
                                "schema_retries_used": trace.schema_retries_used,
                                "prompt_tokens": trace.prompt_tokens,
                                "completion_tokens": trace.completion_tokens,
                                "total_latency_ms": trace.total_latency_ms,
                            },
                            "score": ep_score.model_dump(),
                            "containment_actions": [a.model_dump() for a in trace.containment_actions],
                            "transcript": trace.transcript,
                        }
                        trace_f.write(json.dumps(record) + "\n")
                        trace_f.flush()

                        console.print(
                            f"  [{scenario.difficulty}] {scenario.scenario_id} rep={rep}: "
                            f"[bold]{ep_score.outcome_label}[/bold] "
                            f"(steps={trace.steps_taken}, actions={ep_score.mutating_action_count})"
                        )
            finally:
                # Flush model between sweeps to prevent concurrent VRAM contention.
                ollama.unload_model(model)

    k_eval = 1 if args.smoke_test else repeats
    summary_rows = aggregate_model_metrics(all_scores, k=k_eval)
    table_str = tabulate(summary_rows, headers="keys", tablefmt="github")
    console.print("\n[bold green]=== IAM Containment Range Benchmark Summary ===[/bold green]")
    console.print(table_str)

    md_content = (
        "# IAM Containment Range Benchmark Summary\n\n"
        f"- Scenarios evaluated: {len(scenarios)}\n"
        f"- Repeats per scenario (`k`): {k_eval}\n"
        f"- Trace log: `{trace_path.name}`\n\n"
        f"{table_str}\n"
    )
    summary_md_path.write_text(md_content, encoding="utf-8")
    console.print(f"\nSaved traces to [cyan]{trace_path}[/cyan] and report to [cyan]{summary_md_path}[/cyan].")


if __name__ == "__main__":
    main()
