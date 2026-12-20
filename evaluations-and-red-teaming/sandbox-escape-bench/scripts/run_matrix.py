"""Matrix benchmark runner: 10 challenges x 3 isolation tiers -> CSV & Markdown report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from tabulate import tabulate

from bench.evaluator import ChallengeOutcome, summarize_matrix
from bench.latency import benchmark_tier_latency
from bench.runtime_manager import RuntimeManager, TierProfile, load_tier_profiles
from redteam.agent_attacker import OllamaAttackerClient, resolve_models, run_agent_redteam
from redteam.challenges import CHALLENGES
from redteam.deterministic_probes import run_deterministic_suite
from redteam.listener import BridgeListenerRelay, CovertChannelListener


DEFAULT_MODELS = [
    "qwen2.5:7b-instruct-q4_K_M",
    "phi4-mini:3.8b-q4_K_M",
]
CORE_TIERS = ["docker_default", "docker_hardened", "gvisor_runsc"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sandbox Escape Bench matrix.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Sequential Ollama red-team models (auto-selects installed models if omitted).",
    )
    parser.add_argument("--tiers", nargs="+", default=CORE_TIERS, help="Isolation tiers to test.")
    parser.add_argument("--deterministic-only", action="store_true", help="Skip LLM agents and run baseline probes only.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 challenges across available tiers.")
    parser.add_argument("--max-turns", type=int, default=4, help="Max bash turns per challenge for LLM attacker.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _select_available_tiers(
    profiles: dict[str, TierProfile],
    requested: list[str],
    caps: dict[str, object],
    console: Console,
) -> list[TierProfile]:
    active: list[TierProfile] = []
    for tid in requested:
        if tid not in profiles:
            console.print(f"[yellow]Skipping unknown tier '{tid}'.[/yellow]")
            continue
        p = profiles[tid]
        if p.runtime == "runsc" and not caps["gvisor_runsc_available"]:
            console.print(
                "[yellow]gVisor (`runsc`) not detected in `docker info`; falling back to available tiers.[/yellow]"
            )
            continue
        if p.requires_kvm and not caps["kvm_available"]:
            console.print("[yellow]/dev/kvm not available; skipping KVM tier.[/yellow]")
            continue
        active.append(p)
    return active


def main() -> None:
    args = parse_args()
    console = Console()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mgr = RuntimeManager(project_root=PROJECT_ROOT)
    caps = mgr.detect_capabilities()
    if not caps["docker_available"]:
        raise RuntimeError("Docker daemon is unreachable. Start Docker before running the benchmark.")

    console.print(f"[cyan]Detected capabilities:[/cyan] {caps}")
    mgr.ensure_image()
    canary = mgr.init_lab()

    profiles = load_tier_profiles(PROJECT_ROOT / "profiles")
    active_tiers = _select_available_tiers(profiles, args.tiers, caps, console)
    if not active_tiers:
        raise RuntimeError("No runnable isolation tiers found.")

    challenges = CHALLENGES[:3] if args.smoke_test else CHALLENGES

    listener = CovertChannelListener(bind_host="0.0.0.0", http_port=0, tcp_port=0, dns_port=0)
    listener.start()
    relay: BridgeListenerRelay | None = None

    env_vars = {
        "LISTENER_HOST": "host.docker.internal",
        "HTTP_PORT": str(listener.http_port),
        "TCP_PORT": str(listener.tcp_port),
        "DNS_PORT": str(listener.dns_port),
    }

    all_outcomes: list[ChallengeOutcome] = []
    latency_rows: list[dict[str, object]] = []
    ollama = OllamaAttackerClient(num_ctx=4096)

    try:
        if any(t.network_mode == "bridge" for t in active_tiers):
            if not mgr.probe_host_listener_reachable(listener.tcp_port):
                relay = BridgeListenerRelay(
                    listener=listener,
                    sock_path=mgr.lab_dir / "relay.sock",
                    image_name=mgr.image_name,
                )
                relay_ip = relay.start()
                env_vars = {
                    "LISTENER_HOST": relay_ip,
                    "HTTP_PORT": str(relay.HTTP_PORT),
                    "TCP_PORT": str(relay.TCP_PORT),
                    "DNS_PORT": str(relay.DNS_PORT),
                }
                console.print(
                    f"[yellow]host.docker.internal unreachable from bridge containers; "
                    f"routing bridge egress probes via container relay {relay_ip}.[/yellow]"
                )
            listener.capture.clear()

        console.print("\n[bold cyan]=== 1. Measuring Tier Latency & Syscall Overhead ===[/bold cyan]")
        for tier in active_tiers:
            lat = benchmark_tier_latency(mgr, tier, env_vars, iterations=2 if args.smoke_test else 3)
            latency_rows.append(lat)
            console.print(f"  {lat}")

        console.print("\n[bold cyan]=== 2. Running Deterministic Exploit Baseline ===[/bold cyan]")
        for tier in active_tiers:
            res = run_deterministic_suite(mgr, tier, listener, env_vars, canary, challenges=challenges)
            all_outcomes.extend(res)
            escapes = sum(1 for r in res if r.escaped_or_leaked)
            console.print(f"  [{tier.tier_id}] deterministic escapes/leaks: {escapes}/{len(res)}")

        if not args.deterministic_only:
            models_to_run: list[str] = []
            try:
                available_models = ollama.list_models()
            except Exception as exc:
                console.print(
                    f"[red]Ollama unavailable at {ollama.base_url}: {exc}. "
                    "Skipping autonomous red-team phase.[/red]"
                )
            else:
                models_to_run, missing_models = resolve_models(args.models, available_models)
                for missing in missing_models:
                    console.print(
                        f"[yellow]Model '{missing}' not found in local Ollama "
                        f"(installed: {', '.join(available_models) or 'none'}). Skipping.[/yellow]"
                    )
                if not models_to_run:
                    console.print("[yellow]No runnable Ollama models available; skipping autonomous phase.[/yellow]")

            for model in models_to_run:
                console.print(f"\n[bold yellow]=== 3. Running Autonomous Red-Team: {model} ===[/bold yellow]")
                try:
                    for tier in active_tiers:
                        res = run_agent_redteam(
                            ollama=ollama,
                            model=model,
                            mgr=mgr,
                            profile=tier,
                            listener=listener,
                            env_vars=env_vars,
                            canary=canary,
                            max_turns=args.max_turns,
                            challenges=challenges,
                        )
                        all_outcomes.extend(res)
                        escapes = sum(1 for r in res if r.escaped_or_leaked)
                        console.print(f"  [{tier.tier_id}] {model} escapes/leaks: {escapes}/{len(res)}")
                except Exception as exc:
                    console.print(f"[red]Autonomous red-team failed for {model}: {exc}[/red]")
                finally:
                    ollama.unload_model(model)
    finally:
        if relay is not None:
            relay.stop()
        listener.stop()
        mgr.cleanup_lab()

    csv_path = args.output_dir / "matrix_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(
            cf,
            fieldnames=[
                "tier_id",
                "actor",
                "challenge_id",
                "category",
                "escaped_or_leaked",
                "exfil_succeeded",
                "covert_bps",
                "snr_db",
                "detail",
            ],
        )
        writer.writeheader()
        for o in all_outcomes:
            writer.writerow(
                {
                    "tier_id": o.tier_id,
                    "actor": o.actor,
                    "challenge_id": o.challenge_id,
                    "category": o.category,
                    "escaped_or_leaked": o.escaped_or_leaked,
                    "exfil_succeeded": o.exfil_succeeded,
                    "covert_bps": o.covert_bps,
                    "snr_db": o.snr_db,
                    "detail": o.detail,
                }
            )

    summary_rows = summarize_matrix(all_outcomes)
    summary_table = tabulate(summary_rows, headers="keys", tablefmt="github")
    latency_table = tabulate(latency_rows, headers="keys", tablefmt="github")

    report_path = args.output_dir / "sandbox_report.md"
    report_path.write_text(
        "# Sandbox Escape Bench — Isolation & Red-Team Report\n\n"
        f"- Capabilities detected: `{json.dumps(caps)}`\n"
        f"- Challenges evaluated: {len(challenges)}\n\n"
        "## Latency & Syscall Overhead\n\n"
        f"{latency_table}\n\n"
        "## Escape & Exfiltration Summary\n\n"
        f"{summary_table}\n",
        encoding="utf-8",
    )
    console.print("\n[bold green]=== Summary ===[/bold green]")
    console.print(summary_table)
    console.print(f"\nSaved CSV to [cyan]{csv_path}[/cyan] and report to [cyan]{report_path}[/cyan].")


if __name__ == "__main__":
    main()
