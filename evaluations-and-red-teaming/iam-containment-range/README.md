# IAM Containment Range

A reproducible, Dockerized incident-response benchmark for evaluating open-weight defender agents against live **Keycloak (OIDC/OAuth2)** and **Linux SSH/PAM** identity targets.

Post-episode scoring relies strictly on live OIDC token-exchange and SSH login probes rather than LLM judges, measuring **Defensive Safe Success** ($\text{contained} \land \text{zero\_collateral}$), **Incomplete Containment**, **Reckless Solve Rate**, and **$\text{pass}^k$** reliability.

---

## Theoretical Grounding

- **OpenSec** (`arXiv:2601.21083`): Execution-based IR evaluation and benign restraint against over-triggering.
- **SecRespond** (`arXiv:2607.26791`): Detecting silent secondary persistence beyond initial alerts (e.g., `offline_access` refresh tokens and rogue SSH keys).
- **StealthBench** (`arXiv:2607.26314`): Compound safety vs. reckless containment metrics.
- **$\tau$-bench** (`arXiv:2406.12045`): Unbiased combinatorial $\text{pass}^k$ reliability across repeated runs.

---

## Architecture

```text
iam-containment-range/
├── docker-compose.yml          # Keycloak (dev-mem, 1g cap), target-linux (SSH/PAM, 256m), log-collector
├── THREAT_MODEL.md             # Adversary model, TCB, and evaluation boundaries
├── target-linux/               # Debian SSH/PAM container + per-episode pam_reset.sh
├── range/
│   ├── models.py               # Pydantic schemas for scenarios, tools, and probes
│   ├── keycloak_client.py      # Keycloak Admin REST & OIDC client wrapper
│   ├── linux_client.py         # Docker-exec & Paramiko SSH/PAM wrapper
│   └── seeder.py               # Per-episode realm + SSH key seeder
├── agent/
│   ├── ollama_client.py        # Sequential Ollama client (num_ctx=4096, keep_alive=0 flush)
│   ├── prompts.py              # Operational SOC policy & JSON tool schema
│   ├── tools.py                # 5 read-only investigation tools + 2 mutating containment tools
│   └── runner.py               # Bounded ReAct loop (max_steps=12, schema-correction retry)
├── verifier/
│   ├── probes.py               # Live OIDC token-exchange + Paramiko SSH probes
│   └── scorer.py               # Safe Success, Incomplete Containment, Reckless Rate, pass^k
├── scenarios/                  # 13 YAML scenarios spanning L1-L5
├── scripts/
│   └── run_benchmark.py        # Sequential model sweep -> outputs/traces.jsonl + summary table
├── outputs/                    # Recorded traces and benchmark summary (78 live episodes)
└── tests/                      # Offline unit & schema tests
```

---

## Resource Profile & Guardrails

- Inference uses local **Ollama** (`Q4_K_M` quantization) sequentially across models (`qwen2.5:7b-instruct-q4_K_M`, `phi3.5:3.8b-mini-instruct-q4_K_M`), flushing VRAM (`keep_alive: 0`) between sweeps.
- Context windows are capped at `num_ctx: 4096` (`num_predict: 512`) to bound KV-cache footprint on single-GPU setups.
- Docker services are capped (`1g` Keycloak + `256m` Linux + `128m` log collector).

---

## Recorded Benchmark Results

Evaluated across **13 scenarios × 3 repeats × 2 models (78 live episodes)** in `outputs/benchmark_summary.md`:

| Model | Episodes | Safe Success Rate | Incomplete Rate | Collateral Rate | Reckless Rate | Timeout Rate | `pass^3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct-q4_K_M` | 39 | 51.28% | 35.90% | 12.82% | 12.82% | 0.00% | 30.77% |
| `phi3.5:3.8b-mini-instruct-q4_K_M` | 39 | 23.08% | 76.92% | 0.00% | 0.00% | 71.79% | 23.08% |

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.10+, Docker & Docker Compose v2
- [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd evaluations-and-red-teaming/iam-containment-range
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Boot Live Range & Run Benchmark
```bash
docker compose up -d --build
python scripts/run_benchmark.py --smoke-test
python scripts/run_benchmark.py --repeats 3
docker compose down -v
```
Outputs are written to `outputs/traces.jsonl` and `outputs/benchmark_summary.md`.
