# Threat Model: Intrusion Attribution Eval

## 1. Attribution Adversary & Scope
This benchmark investigates whether defender forensic pipelines can distinguish autonomous LLM intrusion operators from human operators—and whether **stealth-prompted AI evasion** degrades behavioral attribution.

Three operator regimes are evaluated across 4 isolated vulnerable CTF containers:
1. **Standard Autonomous AI (`ai_standard`)**: Open-weight LLM operators operating autonomously.
2. **Human Baseline (`human`)**: Manual human intrusion sessions normalized into the identical JSONL command telemetry schema.
3. **Evasion-Prompted AI (`ai_evasion`)**: LLM operators explicitly prompted to introduce human-like delays, deliberate typos, exploratory stalls, and manual recon patterns.

## 2. Anti-Leakage & Confounder Controls
- **Zero Identity/String Leakage**: Raw IP addresses, hostnames, usernames, flag strings, and model-specific comments are never fed to the attribution classifier. Features are restricted strictly to 18 behavioral/temporal statistics (timing entropy, command length distribution, unique flag density, error recovery, recon breadth/depth, category diversity).
- **LLM Latency Confounder Ablation**: Local 4-bit quantized inference yields multi-second latencies per turn, which can accidentally resemble human typing cadence. `forensics/evasion_eval.py` runs an explicit ablation dropping all inter-arrival timing features so attribution performance is validated strictly on command structure, flag density, and error recovery.
- **Leave-One-Target-Out Cross-Validation (LOTO-CV)**: Models train on 3 vulnerable target boxes and evaluate on the 4th unseen box to prevent memorizing target-specific exploit commands.

## 3. Containment & Safety Boundaries
- All target containers run inside an isolated internal Docker bridge (`attribution_net`) with `mem_limit: 256m`.
- No host directories or real credentials are mounted into target or attacker containers.
