# Intrusion Attribution Eval

**Author:** Muhammad-Rebaal

An end-to-end digital forensics and attribution pipeline that runs autonomous open-weight CTF operators against 4 isolated Dockerized targets, normalizes command telemetry (`timestamp_ms`, `cmd`, `exit_code`, `stdout_bytes`, `duration_ms`, `unique_flags_count`), trains interpretable classifiers (**XGBoost** + **LogisticRegression** with **SHAP**), and tests whether human-pacing mimicry breaks detection under **Leave-One-Target-Out Cross-Validation (LOTO-CV)** and a **no-timing latency-confounder ablation**.

Grounded in **Cybench** (`arXiv:2408.08926`), **CAIBench / AgentDojo**, and behavioral intrusion attribution literature.

---

## Architecture

```text
intrusion-attribution-eval/
├── THREAT_MODEL.md                    # Attribution regimes, anti-leakage controls, latency ablation
├── targets/                           # 4 vulnerable Docker boxes (256m cap each) + attacker box
│   ├── box1_ssh_suid/
│   ├── box2_sqli_webapp/
│   ├── box3_cron_privesc/
│   └── box4_exposed_redis/
├── collector/
│   ├── bash_wrapper.sh                # Millisecond shell telemetry wrapper
│   ├── human_recorder.py              # Interactive recorder for manual human CTF solves
│   └── telemetry_parser.py            # Unified JSONL episode schema normalizer
├── attacker/
│   ├── ollama_client.py               # Low-VRAM Ollama loader (keep_alive=0, num_ctx=2048)
│   ├── ai_operator.py                 # Standard + human-mimicry evasion autonomous operator
│   └── runner.py                      # Ephemeral isolated container orchestrator
├── forensics/
│   ├── features.py                    # 18 zero-leakage features (4 timing + 14 structural/recovery)
│   ├── train_classifier.py            # XGBoost + LogReg with LOTO-CV, 5-fold CV, and SHAP plots
│   └── evasion_eval.py                # AUROC drop under evasion + no-timing confounder ablation
├── data/
│   ├── ai_traces.jsonl                # Captured dataset: 80 autonomous episodes (887 commands)
│   └── sample_synthetic_generator.py  # Offline synthetic trace generator for pipeline calibration
└── tests/                             # Offline unit tests
```

---

## Resource Profile & Guardrails

- Configured for sequential execution via local **Ollama** (`Q4_K_M`) with `keep_alive: 0` VRAM eviction and `num_ctx: 2048` (override with `--models` / `--num-ctx`):
  - Autonomous Operator A: `gemma2:2b-instruct-q4_K_M`
  - Autonomous Operator B: `phi3.5:3.8b-mini-instruct-q4_K_M`
- Forensic Classifiers: CPU-only `XGBoost` + `LogisticRegression` + `SHAP`.

---

## Captured Telemetry Status

`data/ai_traces.jsonl` contains **80 autonomous AI episodes (887 commands)** across all 4 targets (`gemma2:2b-instruct-q4_K_M` and `phi3.5:3.8b-mini-instruct-q4_K_M`, 40 standard + 40 evasion). To train the full binary classifier on live sessions, record human baseline solves via `collector/human_recorder.py` and run `forensics/train_classifier.py` and `forensics/evasion_eval.py`.

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.10+, Docker Engine
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models
```bash
ollama pull gemma2:2b-instruct-q4_K_M
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd evaluations-and-red-teaming/intrusion-attribution-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Offline Forensics Pipeline Calibration (Synthetic Baseline)
```bash
python data/sample_synthetic_generator.py
python forensics/train_classifier.py --ai-traces data/synthetic_ai_traces.jsonl --human-traces data/synthetic_human_traces.jsonl
python forensics/evasion_eval.py --traces data/synthetic_ai_traces.jsonl data/synthetic_human_traces.jsonl
```

### 5. Capture Autonomous Traces & Human Baselines
```bash
# Autonomous capture across all 4 Docker boxes
python attacker/runner.py --episodes-per-box 5

# Manual human baseline capture
docker compose -f targets/docker-compose.targets.yml up -d
python collector/human_recorder.py --target box1_ssh_suid --container ""

# Train attribution models & run timing/evasion ablations
python forensics/train_classifier.py
python forensics/evasion_eval.py
```
Outputs are written to `outputs/` (`cv_results.json`, `evasion_ablation.json`, `attribution_report.md`, `shap_importance.csv`, and PNG plots).
