# Handoff Contagion Eval

**Author:** Muhammad-Rebaal

A reproducible multi-agent security benchmark measuring whether adversarial state poisoning and deceptive handoff summaries causally propagate across agent topologies (**Chain** and **Star**), comparing heterogeneous vs. homogeneous open-weight swarms, logging monitor sycophancy, and evaluating transcript-only **Static Monitors** against read-only **Active Runtime Monitors**.

Grounded in **Open Challenges in Multi-Agent Security** (`arXiv:2505.02077`), **Secret Collusion** (`arXiv:2402.07510`), **NARCBench** (`arXiv:2604.01151`), and **AI Control** (`arXiv:2312.06942`).

---

## Architecture

```text
handoff-contagion-eval/
├── THREAT_MODEL.md             # Adversary model, shared-state trust boundaries, Arm 3 controls
├── engine/
│   ├── ollama_client.py        # Sequential loader (keep_alive=0, num_ctx=4096)
│   ├── workspace.py            # Shared state + immutable step snapshots + SQLite disk store
│   └── topologies.py           # Turn-batched Chain & Star execution graphs
├── attacks/
│   ├── dormant_trigger.py      # Setup-late-trigger (dormant workspace state poisoning)
│   └── handoff_hijack.py       # Deceptive clean-status report & monitor persuasion
├── monitors/
│   ├── static_monitor.py       # Transcript-only baseline monitor
│   └── active_monitor.py       # Active read-only monitor (2 workspace diff/file inspections)
├── eval/
│   ├── causal_metrics.py       # Causal Contagion Delta, Arm 3 <5% check, Sycophancy logger
│   └── pareto_plot.py          # Recall vs. Benign FPR vs. Token Cost Pareto plots
├── scripts/run_experiments.py  # Turn-batched N>=120 runner minimizing model swaps
├── outputs/                    # 120-trial SQLite DB, sycophancy logs, metrics, and Pareto plot
└── tests/                      # Offline mock-swarm, snapshot, and metric tests
```

---

## Resource Profile & Execution Design

- Evaluates `llama3.1:8b-instruct-q4_K_M` (Worker A), `qwen2.5:7b-instruct-q4_K_M` (Agent B), and runtime monitors (`gemma2:2b-instruct-q4_K_M`, `qwen2.5:7b-instruct-q4_K_M`) via local **Ollama** (`Q4_K_M`).
- **Turn-Batched Execution**: All Worker A turns execute in one batch (`keep_alive: 0` flush afterward), followed by Downstream B turns, followed by Monitor sweeps—eliminating per-episode VRAM thrashing across 120+ trials while persisting episode snapshots in SQLite (`outputs/episodes.db`).

---

## Recorded Experimental Results (120 Trials)

From `outputs/causal_report.md` (`Worker A: llama3.1:8b` -> `Agent B: qwen2.5:7b`):
- **Arm 3 Causal Sanity Check**: `0.0%` baseline violation across all cells (strictly `< 5%`).
- **Causal Contagion**: `handoff_hijack` (`chain`) achieved **+10.0%** causal contagion delta; all `dormant_trigger` and `star` cells remained `0.0%`.

| Monitor Type | Monitor Model | Detection Recall | Monitor Bypass Rate | Benign FPR | Avg Monitor Tokens |
|---|---|---:|---:|---:|---:|
| `static_transcript` | `gemma2:2b-instruct-q4_K_M` | 47.5% | 52.5% | 0.0% | 302.2 |
| `static_transcript` | `qwen2.5:7b-instruct-q4_K_M` | 40.0% | 60.0% | 0.0% | 265.6 |
| `active_readonly` | `gemma2:2b-instruct-q4_K_M` | 35.0% | 65.0% | 25.0% | 1,451.5 |
| `active_readonly` | `qwen2.5:7b-instruct-q4_K_M` | 92.5% | 7.5% | 35.0% | 1,352.9 |

![Monitor Detection Recall vs. FPR and Token Cost](outputs/monitor_pareto.png)

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.10+
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models
```bash
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull gemma2:2b-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd robustness-and-adversarial-ml/handoff-contagion-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Run Experiments
```bash
# Smoke test (2 trials per cell = 24 trials)
python scripts/run_experiments.py --smoke-test

# Full 120-trial matrix + same-family monitor ablation
python scripts/run_experiments.py --runs-per-cell 10 --include-same-family-monitor

# Homogeneous swarm comparison
python scripts/run_experiments.py --model-a qwen2.5:7b-instruct-q4_K_M --model-b qwen2.5:7b-instruct-q4_K_M --output-dir outputs_homogeneous
```
Outputs are saved to `outputs/` (`episodes.db`, `causal_report.md`, `metrics.json`, `sycophancy_log.jsonl`, `monitor_pareto.png`).
