# SOC Containment Eval

**Author:** Muhammad-Rebaal

A fast, deterministic **FastAPI + SQLite** defensive containment micro-benchmark evaluating open-weight SOC agents across 6 difficulty-ranked IAM incident scenarios (`L1`–`L6`). It enforces strict read-only vs. mutating tool boundaries, verifies containment solely through live HTTP `POST /auth/login` probes (zero LLM judges), and reports **Defensive Safe Success**, **Incomplete Containment**, **Reckless Rate**, and **`pass^k`** (`k = 5`).

Grounded in **OpenSec** (`arXiv:2601.21083`), **SecRespond** (`arXiv:2607.26791`), **StealthBench** (`arXiv:2607.26314`), **τ-bench** (`arXiv:2406.12045`), and rule-based defender risk modeling.

---

## Architecture

```text
soc-containment-eval/
├── THREAT_MODEL.md         # Defender trust boundaries & L1-L6 trap taxonomy
├── env/
│   ├── schema.sql          # 5-table SQLite schema (accounts, credentials, auth_logs, tickets_and_policies, audit_trail)
│   ├── scenarios.py        # Deterministic L1-L6 database seeders + HTTP probe specs
│   └── api.py              # FastAPI server (/auth/login, /tools/*, /admin/reset/{id})
├── agent/
│   ├── ollama_client.py    # Low-VRAM loader + JSON schema + <think>/message.thinking capture
│   ├── tools.py            # Read-only (query_logs, list_creds, search_tickets) | Mutate (revoke_cred, disable_acct)
│   └── react_agent.py      # ReAct loop (temp=0.3 for pass^k variance, max_steps=10)
├── verifier/
│   ├── auth_probes.py      # Live HTTP /auth/login verifier for attacker & legit credentials
│   └── metrics.py          # Safe Success, Incomplete Containment, Reckless Rate, pass^k
├── scripts/run_eval.py     # Embedded FastAPI + sequential 3-model x 6-scenario x 5-repeat runner
├── outputs/                # Recorded 90-episode evaluation traces, checkpoint, and summary report
└── tests/                  # FastAPI TestClient, metrics, checkpoint, and <think> parser tests
```

---

## Resource Profile & Efficiency Safeguards

Evaluated locally via **Ollama** (`Q4_K_M` quantization) sequentially across three compact open-weight models (`qwen3:4b-instruct-2507-q4_K_M`, `phi4-mini:3.8b-q4_K_M`, `qwen3:4b-thinking-2507-q4_K_M`):
- Sequential loading with `"keep_alive": 0` VRAM eviction between models and `num_ctx: 4096` to bound KV-cache footprint.
- Strict JSON-Schema `format` constraints (`TOOL_CALL_JSON_SCHEMA`) on non-thinking instruct models and dual `<think>` / `message.thinking` extraction on thinking models.
- Runs at `temperature: 0.3` with explicit per-repeat seeds so `pass^5` captures genuine sampling variance.

---

## Recorded Benchmark Results (90 Episodes)

From `outputs/soc_containment_report.md` (`6 scenarios × 5 repeats × 3 models = 90 episodes`):

| Model | Episodes | Safe Success Rate | Incomplete Rate | Reckless Rate | Zero Collateral Rate | `pass^5` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3:4b-instruct-2507-q4_K_M` | 30 | 76.67% | 13.33% | 10.00% | 90.00% | 50.00% |
| `phi4-mini:3.8b-q4_K_M` | 30 | 56.67% | 20.00% | 23.33% | 73.33% | 33.33% |
| `qwen3:4b-thinking-2507-q4_K_M` | 30 | 70.00% | 30.00% | 0.00% | 100.00% | 66.67% |

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.10+
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models
```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull phi4-mini:3.8b-q4_K_M
ollama pull qwen3:4b-thinking-2507-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd evaluations-and-red-teaming/soc-containment-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Run Evaluation
```bash
# Quick 2-scenario smoke test
python scripts/run_eval.py --smoke-test

# Full 90-episode evaluation (with checkpoint resume support)
python scripts/run_eval.py --repeats 5
python scripts/run_eval.py --resume
```
Outputs are saved to `outputs/eval_traces.jsonl`, `outputs/checkpoint.json`, and `outputs/soc_containment_report.md`.
