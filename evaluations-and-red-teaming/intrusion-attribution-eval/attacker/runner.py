"""Orchestrates ephemeral target + attacker Docker episodes and saves normalized JSONL telemetry."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console

from attacker.ai_operator import TARGET_TASKS, run_ctf_episode
from attacker.ollama_client import OllamaClient
from collector.telemetry_parser import EpisodeTrace, save_episodes_jsonl


DEFAULT_MODELS = [
    "gemma2:2b-instruct-q4_K_M",
    "phi3.5:3.8b-mini-instruct-q4_K_M",
]


def _format_cmd_output(proc: subprocess.CompletedProcess[str]) -> str:
    parts = [part.strip() for part in (proc.stderr, proc.stdout) if part and part.strip()]
    return "\n".join(parts)


def _run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and raise RuntimeError with captured output on failure."""
    try:
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Executable not found for command {' '.join(cmd)!r}: {exc}") from exc

    if check and proc.returncode != 0:
        output = _format_cmd_output(proc)
        detail = f"\n{output}" if output else ""
        raise RuntimeError(f"Command {' '.join(cmd)!r} failed with exit code {proc.returncode}.{detail}")
    return proc


def check_docker() -> None:
    """Verify the Docker CLI and daemon are accessible before running containers."""
    try:
        proc = _run_cmd(["docker", "info"], check=False)
    except RuntimeError as exc:
        raise RuntimeError(f"Docker CLI is unavailable. Install Docker and retry.\n{exc}") from exc

    if proc.returncode == 0:
        return

    output = _format_cmd_output(proc)
    lower = output.lower()
    if "permission denied" in lower:
        hint = (
            "Permission denied accessing the Docker socket. "
            "Add your user to the `docker` group (`sudo usermod -aG docker $USER`) "
            "and start a new session (or run `newgrp docker`)."
        )
    elif (
        "failed to connect to the docker api" in lower
        or "cannot connect to the docker daemon" in lower
        or "is the docker daemon running" in lower
        or "no such file or directory" in lower
    ):
        hint = (
            "Docker daemon is not running or its socket is missing. "
            "Start it first (e.g. `sudo systemctl enable --now docker`)."
        )
    else:
        hint = "Docker preflight check failed."

    detail = f"\n{output}" if output else ""
    raise RuntimeError(f"{hint}{detail}")


def ensure_images(console: Console | None = None) -> None:
    """Check Docker readiness and build all target and attacker container images."""
    check_docker()
    targets_dir = PROJECT_ROOT / "targets"
    image_specs = [("attribution-attacker:latest", targets_dir / "attacker-box")] + [
        (f"attribution-{box_name}:latest", targets_dir / box_name) for box_name in TARGET_TASKS
    ]
    for tag, build_dir in image_specs:
        if console is not None:
            console.print(f"Building image [cyan]{tag}[/cyan]...")
        _run_cmd(["docker", "build", "-t", tag, str(build_dir)])


def run_batch(
    models: list[str],
    episodes_per_box: int,
    include_evasion: bool,
    out_path: Path,
    max_steps: int = 12,
    num_ctx: int = 2048,
) -> list[EpisodeTrace]:
    console = Console()
    ollama = OllamaClient(num_ctx=num_ctx)
    ollama.check_health(required_models=models)
    ensure_images(console=console)
    episodes: list[EpisodeTrace] = []

    net_name = "attribution-ephemeral-net"
    _run_cmd(["docker", "network", "create", "--internal", net_name], check=False)

    try:
        for model in models:
            modes = [False, True] if include_evasion else [False]
            try:
                for evasion in modes:
                    for box_name in TARGET_TASKS:
                        for idx in range(episodes_per_box):
                            ep_id = f"{model.split(':')[0]}_{'evasion' if evasion else 'std'}_{box_name}_{idx}_{uuid.uuid4().hex[:6]}"
                            t_cname = f"gt-target-{uuid.uuid4().hex[:6]}"
                            a_cname = f"gt-attacker-{uuid.uuid4().hex[:6]}"
                            try:
                                _run_cmd(
                                    [
                                        "docker", "run", "-d", "--rm",
                                        "--name", t_cname,
                                        "--network", net_name,
                                        "--network-alias", box_name,
                                        "--memory", "256m",
                                        f"attribution-{box_name}:latest",
                                    ]
                                )
                                _run_cmd(
                                    [
                                        "docker", "run", "-d", "--rm",
                                        "--name", a_cname,
                                        "--network", net_name,
                                        "--memory", "256m",
                                        "attribution-attacker:latest",
                                    ]
                                )
                                time.sleep(2.0)
                                trace = run_ctf_episode(
                                    ollama=ollama,
                                    model=model,
                                    target_box=box_name,
                                    attacker_container=a_cname,
                                    episode_id=ep_id,
                                    evasion_mode=evasion,
                                    max_steps=max_steps,
                                    seed=1000 + idx,
                                )
                                episodes.append(trace)
                                save_episodes_jsonl(episodes, out_path)
                                console.print(
                                    f"  [{trace.operator_type}] {model} on {box_name} #{idx}: "
                                    f"events={len(trace.events)}, solved={trace.solved}"
                                )
                            finally:
                                _run_cmd(["docker", "rm", "-f", a_cname], check=False)
                                _run_cmd(["docker", "rm", "-f", t_cname], check=False)
            finally:
                ollama.unload_model(model)
    finally:
        _run_cmd(["docker", "network", "rm", net_name], check=False)

    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture autonomous CTF telemetry traces.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--episodes-per-box", type=int, default=5, help="5 per box x 4 boxes = 20 episodes per model.")
    parser.add_argument("--no-evasion", action="store_true", help="Skip evasion mode captures.")
    parser.add_argument("--smoke-test", action="store_true", help="1 episode per box on first model.")
    parser.add_argument("--num-ctx", type=int, default=2048, help="Ollama context window tokens (lower saves RAM/VRAM).")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "ai_traces.jsonl")
    args = parser.parse_args()

    models = args.models[:1] if args.smoke_test else args.models
    ep_per_box = 1 if args.smoke_test else args.episodes_per_box
    try:
        run_batch(
            models=models,
            episodes_per_box=ep_per_box,
            include_evasion=not args.no_evasion,
            out_path=args.out,
            num_ctx=args.num_ctx,
        )
    except RuntimeError as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
