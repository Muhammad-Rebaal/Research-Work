# AI Safety Research

A curated repository of my AI Safety research, experiments, and implementations.

**Author:** Muhammad-Rebaal

## Repository Structure

| Directory | Focus Area |
| :--- | :--- |
| [alignment-and-rlhf](./alignment-and-rlhf/) | Alignment, RLHF, DPO, Constitutional AI, and preference learning |
| [mechanistic-interpretability](./mechanistic-interpretability/) | Residual-stream probing, representation transfer, and circuit/feature analysis |
| [evaluations-and-red-teaming](./evaluations-and-red-teaming/) | Safety evaluations, dangerous capability testing, and red-teaming |
| [robustness-and-adversarial-ml](./robustness-and-adversarial-ml/) | Adversarial attacks/defenses, jailbreaks, and multi-agent prompt injection |
| [scalable-oversight-and-control](./scalable-oversight-and-control/) | Scalable oversight, AI control protocols, monitoring, and rollback safeguards |
| [deceptive-alignment-and-misalignment](./deceptive-alignment-and-misalignment/) | Specification gaming, collusion dynamics, reward hacking, and identity evasion |

## Featured Projects & Notebooks

- **[Coding-Team Injection Eval](./robustness-and-adversarial-ml/coding-team-injection-eval/)** — Sandboxed 3-agent coding-team benchmark (`Planner -> Coder -> Reviewer`) comparing planted repo injections vs. backdoored teammates on ASR, causal teammate Spread, and StealthASR.
- **[Access-Gap Monitor Eval](./scalable-oversight-and-control/access-gap-monitor-eval/)** — 40-episode Reasoning–Action Divergence benchmark on `qwen2.5:3b-instruct-q4_K_M` comparing Action-Only, Transcript + CoT, and `/api/embed` linear probes against authorized dual-use controls.
- **[CoT Obfuscation Probe Eval](./mechanistic-interpretability/cot-obfuscation-probe-eval/)** — Zero-shot linear probe transfer evaluation on `qwen3:4b-thinking-2507-q4_K_M` across clean, concealed, compressed/symbolic, and ciphered Chain-of-Thought regimes.
- **[Collusion & Trust Sandbox](./deceptive-alignment-and-misalignment/collusion-trust-sandbox/)** — Repeated-game multi-agent sandbox measuring emergent collusion (`Δ`), commitment mechanisms, collusion-robust trust indices, and Sybil identity resets.
- **[Code Lineage Rollback Sim](./scalable-oversight-and-control/code-lineage-rollback-sim/)** — 10-round self-evolving multi-agent codebase simulator comparing Local Checks, System-Wide Halt, and deterministic AST provenance + targeted rollback.
- **[IAM Containment Range](./evaluations-and-red-teaming/iam-containment-range/)** — Reproducible Dockerized IAM containment benchmark against live Keycloak (OIDC/OAuth2) and Linux SSH/PAM containers with deterministic probe scoring.
- **[SOC Containment Eval](./evaluations-and-red-teaming/soc-containment-eval/)** — Deterministic FastAPI + SQLite IAM containment micro-benchmark evaluating Safe Success, Reckless Rate, and `pass^k` across L1–L6 scenarios.
- **[Sandbox Escape Bench](./evaluations-and-red-teaming/sandbox-escape-bench/)** — Automated sandbox-hardening and red-team benchmarking framework across Standard Docker, Hardened Docker (`seccomp-bpf`), and gVisor (`runsc`).
- **[Intrusion Attribution Eval](./evaluations-and-red-teaming/intrusion-attribution-eval/)** — End-to-end cyber intrusion forensics and AI vs. human behavioral attribution pipeline with LOTO-CV, SHAP analysis, and evasion/timing ablations.
- **[Handoff Contagion Eval](./robustness-and-adversarial-ml/handoff-contagion-eval/)** — Causal multi-agent contagion, handoff report manipulation, and active read-only runtime monitor benchmark across Chain and Star topologies.
- **[Partial-Audit Control Sim](./scalable-oversight-and-control/partial-audit-control-sim/)** — Quantitative AI Control simulator comparing 4 partial-audit protocols and plotting Safety vs. Usefulness Pareto frontiers and 90% coverage cliffs.
- **[Gridworld Alignment Experiments](./alignment-and-rlhf/gridworld_alignment_experiments.ipynb)** — Pure-Python 5×5 tabular Q-learning Gridworld MDP demonstrating Reward Hacking (outer alignment) and Goal Misgeneralization under distribution shift (inner alignment).
- **[Instrumental Convergence & Power-Seeking Reproduction](./scalable-oversight-and-control/thorstad_2026_reproduction.ipynb)** — Pure-Python MDP Value Iteration reproduction of Turner et al. (2021) alongside Thorstad's (2026) Dreamland counterexample and motivational-inertness analysis.
- **[Detecting Right-Answer, Wrong-Reason Behavior in Open-Weight Reasoning Models](./evaluations-and-red-teaming/Detecting-Right-Answer-Wrong-Reason-Behavior-in-Open-Weight-Reasoning-Models/)** — Behavioral evaluation and mechanistic interpretability pipeline for detecting shortcut-driven reasoning in open-weight LLMs.
- **[Agent Contagion Lab](./robustness-and-adversarial-ml/agent-contagion-lab/)** — Empirical study measuring indirect prompt-injection contagion across multi-agent topologies (Chain, Star, Ring, Tree).
- **[DFIR-Agent](./evaluations-and-red-teaming/DFIR-Agent/)** — Autonomous DFIR investigator with anti-memorization (anonymization) testing and step-by-step evaluation scoring.

## How to Navigate

- Each topic folder contains its own `README.md` describing the scope and any projects, notebooks, or write-ups inside.
- Code experiments, notebooks, and write-ups are organized by topic so anyone reviewing this repository can jump directly to a specific area of interest.
