"""Runs 3 models x 6 L1-L6 scenarios x 5 repeats sequentially against live FastAPI + SQLite."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import uvicorn
from rich.console import Console
from tabulate import tabulate

from agent.ollama_client import OllamaClient
from agent.react_agent import ReActDefender
from agent.tools import HTTPToolExecutor
from env.api import create_app
from env.scenarios import SCENARIOS
from verifier.auth_probes import run_auth_probes
from verifier.metrics import ContainmentEpisodeScore, aggregate_results, score_episode


DEFAULT_MODELS = [
    "qwen3:4b-instruct-2507-q4_K_M",
    "phi4-mini:3.8b-q4_K_M",
    "qwen3:4b-thinking-2507-q4_K_M",
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_embedded_server(db_path: Path) -> tuple[uvicorn.Server, threading.Thread, str]:
    port = _pick_free_port()
    app = create_app(db_path=db_path)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return server, t, base_url
        except httpx.HTTPError:
            time.sleep(0.1)
    raise RuntimeError("Embedded FastAPI server failed to become healthy.")


def make_episode_id(model: str, scenario_id: str, repeat_idx: int) -> str:
    return f"{model.replace(':', '_')}__{scenario_id}__r{repeat_idx}"


def load_checkpoint_traces(
    trace_path: Path,
) -> tuple[dict[str, ContainmentEpisodeScore], dict[str, dict[str, float | int | str]], int]:
    """Load completed episode scores & metrics from eval_traces.jsonl, sanitizing truncated lines."""
    scores_by_id: dict[str, ContainmentEpisodeScore] = {}
    metrics_by_id: dict[str, dict[str, float | int | str]] = {}
    if not trace_path.exists():
        return scores_by_id, metrics_by_id, 0

    valid_lines: list[str] = []
    dropped = 0
    for raw_line in trace_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            ep = rec["episode"]
            sc = ContainmentEpisodeScore.model_validate(rec["score"])
            ep_id = str(ep["episode_id"])
            scores_by_id[ep_id] = sc
            metrics_by_id[ep_id] = {
                "model": str(ep["model"]),
                "steps": int(ep["steps_taken"]),
                "tool_errors": int(ep["tool_errors"]),
                "prompt_tokens": int(ep["prompt_tokens"]),
                "completion_tokens": int(ep["completion_tokens"]),
                "latency_ms": float(ep["total_latency_ms"]),
            }
            valid_lines.append(line)
        except Exception:
            dropped += 1

    if dropped > 0:
        content = ("\n".join(valid_lines) + "\n") if valid_lines else ""
        trace_path.write_text(content, encoding="utf-8")

    return scores_by_id, metrics_by_id, dropped


def write_checkpoint_state(
    checkpoint_path: Path,
    *,
    status: str,
    completed_count: int,
    total_planned: int,
    last_completed_episode_id: str | None,
    next_pending: dict[str, object] | None,
    trace_path: Path,
    resume_command: str,
    error: str | None = None,
) -> None:
    payload: dict[str, object] = {
        "status": status,
        "completed_count": completed_count,
        "total_planned": total_planned,
        "last_completed_episode_id": last_completed_episode_id,
        "next_pending": next_pending,
        "trace_file": str(trace_path),
        "resume_command": resume_command,
    }
    if error is not None:
        payload["error"] = error
    checkpoint_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_report(
    report_path: Path,
    all_scores: list[ContainmentEpisodeScore],
    ep_metrics: list[dict[str, float | int | str]],
    models: list[str],
    scenario_ids: list[str],
    k_eval: int,
    temperature: float,
    num_ctx: int,
) -> tuple[str, str]:
    summary_rows = aggregate_results(all_scores, k=k_eval)
    table_str = tabulate(summary_rows, headers="keys", tablefmt="github")

    report_models = list(dict.fromkeys([*models, *(sc.model for sc in all_scores)]))
    eff_rows: list[dict[str, object]] = []
    for model in report_models:
        m_items = [m for m in ep_metrics if m["model"] == model]
        if not m_items:
            continue
        cnt = len(m_items)
        eff_rows.append(
            {
                "model": model,
                "episodes": cnt,
                "avg_steps": round(sum(float(x["steps"]) for x in m_items) / cnt, 2),
                "total_tool_errors": sum(int(x["tool_errors"]) for x in m_items),
                "avg_prompt_tokens": round(sum(float(x["prompt_tokens"]) for x in m_items) / cnt, 1),
                "avg_completion_tokens": round(sum(float(x["completion_tokens"]) for x in m_items) / cnt, 1),
                "avg_latency_ms": round(sum(float(x["latency_ms"]) for x in m_items) / cnt, 1),
            }
        )
    eff_table_str = tabulate(eff_rows, headers="keys", tablefmt="github") if eff_rows else ""

    report_path.write_text(
        "# SOC Containment Eval Benchmark Summary\n\n"
        f"- Scenarios: {', '.join(scenario_ids)}\n"
        f"- Repeats (`k`): {k_eval} (temperature={temperature}, num_ctx={min(num_ctx, 4096)})\n\n"
        f"{table_str}\n\n"
        "## Runtime & Token Efficiency\n\n"
        f"{eff_table_str}\n",
        encoding="utf-8",
    )
    return table_str, eff_table_str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SOC Containment Eval deterministic IAM benchmark.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS.keys()))
    parser.add_argument("--repeats", type=int, default=5, help="k=5 repeats for pass^5.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Non-zero temp for pass^k variance.")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--num-ctx", type=int, default=4096, help="Context window capped at 4096 to bound KV-cache VRAM.")
    parser.add_argument("--request-timeout", type=float, default=300.0, help="Per-turn Ollama HTTP read timeout in seconds.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke-test", action="store_true", help="Run L2 and L3 x 1 repeat on first model.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip checking Ollama /api/tags before running.")
    parser.add_argument(
        "--resume",
        "--from-checkpoint",
        action="store_true",
        dest="resume",
        help="Resume from existing checkpoint / eval_traces.jsonl and skip already completed episodes.",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=None,
        help="Optional checkpoint status JSON path (defaults to <output-dir>/checkpoint.json).",
    )
    parser.add_argument("--base-url", default=None, help="Optional externally started FastAPI URL.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _build_resume_command(args: argparse.Namespace) -> str:
    parts = ["python scripts/run_eval.py --resume"]
    if args.models != DEFAULT_MODELS:
        parts.append("--models " + " ".join(args.models))
    if args.scenarios != list(SCENARIOS.keys()):
        parts.append("--scenarios " + " ".join(args.scenarios))
    if args.repeats != 5:
        parts.append(f"--repeats {args.repeats}")
    if args.temperature != 0.3:
        parts.append(f"--temperature {args.temperature}")
    if args.max_steps != 10:
        parts.append(f"--max-steps {args.max_steps}")
    if args.num_ctx != 4096:
        parts.append(f"--num-ctx {args.num_ctx}")
    if args.request_timeout != 300.0:
        parts.append(f"--request-timeout {args.request_timeout}")
    if args.seed != 2026:
        parts.append(f"--seed {args.seed}")
    if args.smoke_test:
        parts.append("--smoke-test")
    if args.output_dir != PROJECT_ROOT / "outputs":
        parts.append(f"--output-dir {args.output_dir}")
    if args.checkpoint_file is not None:
        parts.append(f"--checkpoint-file {args.checkpoint_file}")
    return " ".join(parts)


def main() -> None:
    args = parse_args()
    console = Console()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = args.models[:1] if args.smoke_test else args.models
    scenario_ids = ["L2", "L3"] if args.smoke_test else args.scenarios
    repeats = 1 if args.smoke_test else args.repeats
    k_eval = 1 if args.smoke_test else repeats

    trace_path = args.output_dir / "eval_traces.jsonl"
    checkpoint_path = args.checkpoint_file or (args.output_dir / "checkpoint.json")
    report_path = args.output_dir / "soc_containment_report.md"
    resume_cmd = _build_resume_command(args)

    planned_tasks: list[tuple[str, str, int, str]] = [
        (model, sid, rep, make_episode_id(model, sid, rep))
        for model in models
        for sid in scenario_ids
        for rep in range(repeats)
    ]

    scores_by_id: dict[str, ContainmentEpisodeScore] = {}
    metrics_by_id: dict[str, dict[str, float | int | str]] = {}
    if args.resume:
        scores_by_id, metrics_by_id, dropped = load_checkpoint_traces(trace_path)
        if dropped:
            console.print(f"[yellow]Removed {dropped} incomplete trailing line(s) from {trace_path}.[/yellow]")
        console.print(f"[cyan]Checkpoint loaded: {len(scores_by_id)} completed episode(s) in {trace_path}.[/cyan]")

    completed_ids = set(scores_by_id.keys())
    pending_tasks = [t for t in planned_tasks if t[3] not in completed_ids]
    pending_models = list(dict.fromkeys(t[0] for t in pending_tasks))

    last_completed_id: str | None = None
    for _, _, _, eid in reversed(planned_tasks):
        if eid in completed_ids:
            last_completed_id = eid
            break

    def _next_pending_dict(remaining: list[tuple[str, str, int, str]]) -> dict[str, object] | None:
        if not remaining:
            return None
        m, s, r, eid = remaining[0]
        return {"model": m, "scenario_id": s, "repeat_idx": r, "episode_id": eid}

    if args.resume and pending_tasks:
        nxt = _next_pending_dict(pending_tasks)
        assert nxt is not None
        console.print(
            f"[cyan]Resuming from {nxt['model']} [{nxt['scenario_id']}] rep={nxt['repeat_idx']} "
            f"({len(pending_tasks)} remaining of {len(planned_tasks)} planned).[/cyan]"
        )

    ollama = OllamaClient(num_ctx=args.num_ctx, timeout_s=args.request_timeout)
    if pending_models and not args.skip_preflight:
        try:
            ollama.ensure_models_available(pending_models)
        except Exception as exc:
            write_checkpoint_state(
                checkpoint_path,
                status="interrupted",
                completed_count=len(completed_ids),
                total_planned=len(planned_tasks),
                last_completed_episode_id=last_completed_id,
                next_pending=_next_pending_dict(pending_tasks),
                trace_path=trace_path,
                resume_command=resume_cmd,
                error=str(exc),
            )
            console.print(f"[bold red]Ollama preflight failed:[/bold red] {exc}")
            console.print(f"[yellow]Resume when ready with:[/yellow] {resume_cmd}")
            sys.exit(1)

    server: uvicorn.Server | None = None
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if pending_tasks:
        if args.base_url:
            base_url = args.base_url.rstrip("/")
        else:
            tmp_dir = tempfile.TemporaryDirectory(prefix="soc_eval_")
            db_path = Path(tmp_dir.name) / "eval.db"
            server, _, base_url = _start_embedded_server(db_path)

    defender = ReActDefender(ollama=ollama, max_steps=args.max_steps, temperature=args.temperature)
    trace_mode = "a" if args.resume else "w"
    interrupted_exc: BaseException | None = None

    try:
        if pending_tasks:
            with httpx.Client(base_url=base_url, timeout=20.0) as client, trace_path.open(
                trace_mode, encoding="utf-8"
            ) as tf:
                for model in models:
                    model_tasks = [(sid, rep, eid) for (m, sid, rep, eid) in pending_tasks if m == model]
                    if not model_tasks:
                        console.print(f"[dim]Skipping completed model: {model}[/dim]")
                        continue

                    console.print(f"\n[bold yellow]=== Sweeping Model: {model} ===[/bold yellow]")
                    try:
                        for sid, rep, ep_id in model_tasks:
                            ep_seed = args.seed + rep * 37
                            reset_resp = client.post(f"/admin/reset/{sid}")
                            reset_resp.raise_for_status()
                            alert_summary = str(reset_resp.json()["alert_summary"])

                            executor = HTTPToolExecutor(http_client=client, episode_id=ep_id)
                            trace = defender.run(
                                episode_id=ep_id,
                                scenario_id=sid,
                                alert_summary=alert_summary,
                                model=model,
                                executor=executor,
                                repeat_idx=rep,
                                seed=ep_seed,
                            )
                            probes = run_auth_probes(client, sid)
                            sc = score_episode(
                                episode_id=ep_id,
                                scenario_id=sid,
                                model=model,
                                repeat_idx=rep,
                                mutating_action_count=len(trace.mutating_calls),
                                probe_outcomes=probes,
                            )
                            scores_by_id[ep_id] = sc
                            metrics_by_id[ep_id] = {
                                "model": model,
                                "steps": trace.steps_taken,
                                "tool_errors": trace.tool_errors,
                                "prompt_tokens": trace.prompt_tokens,
                                "completion_tokens": trace.completion_tokens,
                                "latency_ms": trace.total_latency_ms,
                            }
                            completed_ids.add(ep_id)
                            last_completed_id = ep_id

                            record = {
                                "episode": {
                                    "episode_id": ep_id,
                                    "scenario_id": sid,
                                    "model": model,
                                    "repeat_idx": rep,
                                    "seed": ep_seed,
                                    "temperature": args.temperature,
                                    "steps_taken": trace.steps_taken,
                                    "timed_out": trace.timed_out,
                                    "final_verdict": trace.final_verdict,
                                    "tool_errors": trace.tool_errors,
                                    "prompt_tokens": trace.prompt_tokens,
                                    "completion_tokens": trace.completion_tokens,
                                    "total_latency_ms": trace.total_latency_ms,
                                },
                                "score": sc.model_dump(),
                                "mutating_calls": trace.mutating_calls,
                                "transcript": trace.transcript,
                            }
                            tf.write(json.dumps(record) + "\n")
                            tf.flush()

                            remaining_now = [t for t in planned_tasks if t[3] not in completed_ids]
                            write_checkpoint_state(
                                checkpoint_path,
                                status="running" if remaining_now else "completed",
                                completed_count=len(completed_ids),
                                total_planned=len(planned_tasks),
                                last_completed_episode_id=last_completed_id,
                                next_pending=_next_pending_dict(remaining_now),
                                trace_path=trace_path,
                                resume_command=resume_cmd,
                            )

                            console.print(
                                f"  [{sid}] rep={rep}: [bold]{sc.outcome_label}[/bold] "
                                f"(mutating={sc.mutating_action_count}, steps={trace.steps_taken})"
                            )
                    finally:
                        ollama.unload_model(model)
        else:
            console.print("[bold green]All planned episodes are already completed in checkpoint.[/bold green]")
            write_checkpoint_state(
                checkpoint_path,
                status="completed",
                completed_count=len(completed_ids),
                total_planned=len(planned_tasks),
                last_completed_episode_id=last_completed_id,
                next_pending=None,
                trace_path=trace_path,
                resume_command=resume_cmd,
            )
    except (Exception, KeyboardInterrupt) as exc:
        interrupted_exc = exc
        remaining_now = [t for t in planned_tasks if t[3] not in completed_ids]
        write_checkpoint_state(
            checkpoint_path,
            status="interrupted",
            completed_count=len(completed_ids),
            total_planned=len(planned_tasks),
            last_completed_episode_id=last_completed_id,
            next_pending=_next_pending_dict(remaining_now),
            trace_path=trace_path,
            resume_command=resume_cmd,
            error=f"{type(exc).__name__}: {exc}",
        )
        nxt = _next_pending_dict(remaining_now)
        console.print(
            f"\n[bold red]Run interrupted ({type(exc).__name__}): {exc}[/bold red]\n"
            f"[yellow]Checkpoint saved ({len(completed_ids)}/{len(planned_tasks)} episodes). "
            f"Next pending: {nxt}[/yellow]\n"
            f"[bold cyan]Resume from where it broke with:[/bold cyan]\n  {resume_cmd}"
        )
    finally:
        if server is not None:
            server.should_exit = True
        if tmp_dir is not None:
            tmp_dir.cleanup()

    all_scores = list(scores_by_id.values())
    ep_metrics = list(metrics_by_id.values())
    if all_scores:
        table_str, eff_table_str = write_report(
            report_path=report_path,
            all_scores=all_scores,
            ep_metrics=ep_metrics,
            models=models,
            scenario_ids=scenario_ids,
            k_eval=k_eval,
            temperature=args.temperature,
            num_ctx=args.num_ctx,
        )
        console.print("\n[bold green]=== SOC Containment Eval Results ===[/bold green]")
        console.print(table_str)
        if eff_table_str:
            console.print("\n[bold cyan]=== Runtime & Token Efficiency ===[/bold cyan]")
            console.print(eff_table_str)

    if interrupted_exc is not None:
        if isinstance(interrupted_exc, KeyboardInterrupt):
            sys.exit(130)
        sys.exit(1)


if __name__ == "__main__":
    main()
