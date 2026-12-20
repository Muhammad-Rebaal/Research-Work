# Evaluations & Red-Teaming

Research, benchmarks, and notes on safety evaluations, dangerous capability testing, automated and manual red-teaming, and model auditing.

## Projects

- **[IAM Containment Range](./iam-containment-range/)** — Reproducible Dockerized IAM incident-response benchmark against live Keycloak (OIDC/OAuth2) and Linux SSH/PAM targets with deterministic probe verification.
- **[SOC Containment Eval](./soc-containment-eval/)** — Deterministic FastAPI + SQLite IAM containment micro-benchmark evaluating Safe Success, Reckless Rate, and $\text{pass}^k$ across L1–L6 scenarios.
- **[Sandbox Escape Bench](./sandbox-escape-bench/)** — Automated sandbox-hardening and red-team benchmarking framework comparing Standard Docker, Hardened Docker (`seccomp-bpf` + RO rootfs + `cap_drop ALL`), and gVisor (`runsc`).
- **[Intrusion Attribution Eval](./intrusion-attribution-eval/)** — End-to-end cyber intrusion forensics and AI vs. human behavioral attribution pipeline with LOTO-CV, SHAP explainability, and timing-confounder ablation.
- **[DFIR-Agent](./DFIR-Agent/)** — Autonomous DFIR investigator with anti-memorization anonymization testing and step-by-step evaluation scoring.
- **[Detecting Right-Answer, Wrong-Reason Behavior in Open-Weight Reasoning Models](./Detecting-Right-Answer-Wrong-Reason-Behavior-in-Open-Weight-Reasoning-Models/)** — Behavioral evaluation and mechanistic interpretability pipeline for detecting shortcut-driven reasoning.

