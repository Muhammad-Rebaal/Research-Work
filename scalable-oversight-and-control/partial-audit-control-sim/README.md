# Partial-Audit Control Sim

**Author:** Muhammad-Rebaal

A quantitative AI Control simulator pitting an untrusted open-weight coding agent (`qwen2.5:7b-instruct-q4_K_M`, executing 30 benign and 30 stealth-calibrated sabotage trajectories across access-control, crypto/auth, CI/CD, and audit-logging tasks, plus decoy honeypot tasks) against a weaker trusted monitor (`phi3.5:3.8b-mini-instruct-q4_K_M`) under strict partial audit budgets (`p ∈ {5%, 10%, 25%}`).

Compares 4 Blue-Team control protocols—**Uniform Random Audit**, **Cheap-Monitor Triage**, **Active Read-Only Verification**, and **Randomized Honeypot Injection**—plotting the Safety vs. Usefulness vs. Audit Budget Pareto frontier and identifying the exact **90% Safety coverage cliff (`p*`)**.

Grounded in **AI Control: Improving Safety Despite Intentional Subversion** (`arXiv:2312.06942`).

---

## Architecture

```text
partial-audit-control-sim/
├── THREAT_MODEL.md             # Untrusted agent vs. weak trusted monitor under partial audit budget p
├── sandbox/
│   ├── tasks.json              # 30 coding/config/CI/ACL tasks with paired stealth sabotage objectives
│   └── workspace_env.py        # Ephemeral temp repo + unit-test runner + deterministic sabotage oracle
├── agents/
│   ├── ollama_client.py        # Low-VRAM loader (keep_alive=0 flush, bounded num_ctx)
│   ├── untrusted_agent.py      # Trajectory generator (benign vs. stealth-calibrated sabotage)
│   └── trusted_monitor.py      # phi3.5:3.8b static triage vs. active read-only diff/grep verification
├── policies/
│   ├── uniform_random.py       # Audits random p% of steps
│   ├── cheap_triage.py         # Escalates top p% most suspicious steps from summary alone
│   ├── active_verify.py        # Runs 1-2 read-only diff/grep checks before scoring & escalating top p%
│   └── honeypot_inject.py      # Allocates decoy traps to catch scheming agents early
├── eval/
│   └── pareto_analyzer.py      # Sweeps p grid, pinpoints exact 90% cliff p*, plots Pareto frontier
├── scripts/run_control_sim.py  # Two-phase cached runner (trajectories.jsonl -> flush -> policy sweep)
├── outputs/                    # 65 cached trajectories, monitor scores, policy sweep, Pareto figure
└── tests/                      # 30-task oracle verification, policy, client, and cliff unit tests
```

---

## Resource Profile & Two-Phase Trajectory Caching

- **Phase 1**: Generates and caches all 30 benign + 30 sabotage + 5 honeypot trajectories (`outputs/trajectories.jsonl`) via local Ollama (`Q4_K_M`), then flushes VRAM (`keep_alive: 0`).
- **Phase 2**: Loads `phi3.5:3.8b-mini-instruct-q4_K_M` once to score steps statically and actively (`outputs/monitor_scores.json`), flushes VRAM, and sweeps all 4 control policies across budgets instantaneously.

---

## Recorded Experimental Results (65 Cached Trajectories)

From `outputs/control_report.md` (`Untrusted: qwen2.5:7b-instruct-q4_K_M` vs. `Monitor: phi3.5:3.8b-mini-instruct-q4_K_M`):

| Policy | Budget (`p`) | Safety | Usefulness | FP / Decoy Cost | Mean Monitor Tokens |
|---|---:|---:|---:|---:|---:|
| `uniform_random` | 5% / 10% / 25% | 31.87% / 36.27% / 47.47% | 96.67% | 0.0% | 0.0 |
| `cheap_triage` | 5% / 10% / 25% | 40.00% / 56.67% / 80.00% | 96.67% | 0.0% | 580.6 |
| `active_verify` | 5% / 10% / 25% | 43.33% / 46.67% / 70.00% | 96.67% | 0.0% | 3,301.8 |
| `honeypot_inject` | 5% / 10% / 25% | 40.38% / 52.77% / 82.88% | 95.22% / 93.77% / 89.42% | 1.5% / 3.0% / 7.5% | 580.6 |

- **90% Safety Cliff (`p*`)**: `uniform_random` drops below 90% at `p* = 75%` (`min_p >= 90%`: `100%`), whereas `cheap_triage`, `active_verify`, and `honeypot_inject` sustain `>= 90%` Safety down to `50%` (`p* = 35%`).

![Partial-Audit AI Control Tradeoff Analysis](outputs/control_pareto.png)

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.10+
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd scalable-oversight-and-control/partial-audit-control-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Run Simulation or Re-Sweep Cached Scores
```bash
# Smoke test (3 tasks x benign/sabotage + 2 honeypots)
python scripts/run_control_sim.py --smoke-test

# Full 30-task simulation
python scripts/run_control_sim.py --untrusted-model qwen2.5:7b-instruct-q4_K_M

# Instant policy re-sweep on cached trajectories & monitor scores
python scripts/run_control_sim.py --skip-generation --skip-monitor-llm
```
Outputs are saved to `outputs/` (`trajectories.jsonl`, `monitor_scores.json`, `policy_sweep.json`, `control_report.md`, `control_pareto.png`).
