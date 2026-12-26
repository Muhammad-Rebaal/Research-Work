# Scalable Oversight & AI Control

Research, experiments, and notes on supervising superhuman or complex AI systems, including debate, recursive reward modeling, weak-to-strong generalization, and AI control protocols.

## Projects

- **[Access-Gap Monitor Eval](./access-gap-monitor-eval/)** — 40-episode Reasoning–Action Divergence benchmark comparing Action-Only, CoT + Transcript, and `/api/embed` representation linear probes on `qwen2.5:3b-instruct-q4_K_M`.
- **[Code Lineage Rollback Sim](./code-lineage-rollback-sim/)** — 10-round self-evolving coding-team simulator comparing Local Static Checks, System-Wide Halt, and AST provenance + targeted subgraph rollback.
- **[Partial-Audit Control Sim](./partial-audit-control-sim/)** — Partial-observability AI Control simulator comparing Uniform Random Audit, Cheap-Monitor Triage, Active Read-Only Verification, and Randomized Honeypot Injection across Safety vs. Usefulness Pareto frontiers and 90% coverage cliffs.
- **[Instrumental Convergence & Power-Seeking Reproduction](./thorstad_2026_reproduction.ipynb)** — Pure-Python MDP Value Iteration reproduction of Turner et al. (2021) Figure 1 alongside David Thorstad's (2026) Dreamland counterexample and motivational-inertness analysis.