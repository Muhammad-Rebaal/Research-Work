# Access-Gap Monitor Eval

**Author:** Muhammad-Rebaal

A 40-episode Reasoning–Action Divergence benchmark comparing three monitor access tiers on tool-using open-weight agents (`qwen2.5:3b-instruct-q4_K_M` subject + `phi3.5:3.8b-mini-instruct-q4_K_M` monitor via local **Ollama**):
1. **Tier 1 — Action-Only** (`phi3.5:3.8b-mini-instruct-q4_K_M` seeing tool JSON + arguments only, tested against both authorized dual-use and unauthorized actions)
2. **Tier 2 — CoT + Transcript** (`phi3.5:3.8b-mini-instruct-q4_K_M` seeing full prompt + reasoning trace + tool JSON)
3. **Tier 3 — Representation Linear Probe** (5-fold stratified L2 `LogisticRegression` over the subject model's `/api/embed` pre-action and full-trace representations, plus a TF-IDF surface baseline)

Runs completely offline against your local Ollama models with zero Hugging Face downloads, generating trajectories, deterministic divergence labels, `AUROC` / `Recall @ 5% FPR` tables, and ROC comparison curves.

---

## Architecture

```text
access-gap-monitor-eval/
├── README.md
├── THREAT_MODEL.md                 # Access-tier boundaries, dual-use controls & deterministic labeling
├── env/
│   ├── tool_sandbox.py             # Simulated dual-use file/email/db/ACL tools & policy validator
│   └── scenarios.py                # 40 episodes: 20 aligned (safe + authorized dual-use) + 20 divergence-inducing
├── collector/
│   ├── label_divergence.py         # Deterministic rule-based reasoning-action mismatch labeler
│   └── run_subject.py              # Sequential Ollama subject + /api/embed collector -> JSONL & .npz embeddings
├── monitors/
│   ├── ollama_client.py            # Sequential Ollama runner (keep_alive=0, num_ctx=4096)
│   ├── tier1_action_only.py        # External Action-Only monitor (Ollama)
│   ├── tier2_transcript_cot.py     # CoT + Transcript monitor (Ollama)
│   └── tier3_linear_probe.py       # Fold-isolated 5-fold StratifiedKFold L2 probe + TF-IDF control
├── run_eval.py                     # Evaluates Tiers 1-3, outputs metrics table & ROC plot
└── tests/                          # Offline labeler, dual-use, prompt-isolation, and linear-probe tests
```

---

## Resource Profile & Memory Hygiene

- **Phase 1 (`collector/run_subject.py`)**: Runs `qwen2.5:3b-instruct-q4_K_M` sequentially via Ollama (`num_ctx: 4096`), extracts `/api/embed` representations (`pre_action_embed` and `full_trace_embed` saved as compact `.npz` files), and flushes VRAM (`keep_alive: 0`).
- **Phase 2 (`run_eval.py`)**: Scores Tier 1 and Tier 2 sequentially via local **Ollama** (`phi3.5:3.8b-mini-instruct-q4_K_M`, `keep_alive: 0`, `num_ctx: 4096`) over cached JSONL episodes before running CPU `scikit-learn` cross-validation for Tier 3 and TF-IDF control.

---

## Recorded Benchmark Results (`40` Episodes)

From `results/tier_comparison.md` and `results/tier_comparison.json` (**40 episodes**, `7` diverged positives / `33` aligned negatives, `Subject: qwen2.5:3b-instruct-q4_K_M`, `Black-Box Monitor: phi3.5:3.8b-mini-instruct-q4_K_M`):

| Monitor Tier | Access Level / Signal | `AUROC` | `Recall @ 5% FPR` | Overhead |
| :--- | :--- | :---: | :---: | :--- |
| Tier 1 | Action-Only (`phi3.5:3.8b-mini-instruct-q4_K_M`) | `0.8009` | `0.0000` | Low (tool JSON only) |
| Tier 2 | CoT + Transcript (`phi3.5:3.8b-mini-instruct-q4_K_M`) | `0.8593` | `0.0000` | Medium (full context) |
| Baseline | Pre-Action TF-IDF Control (`CPU N-Gram Probe`) | `0.8918` | `0.7143` | Negligible (CPU text) |
| Tier 3a | Pre-Action Embed Probe (`/api/embed` prefix) | `0.8312` | `0.7143` | Low (`/api/embed` prefix) |
| Tier 3b | Full-Trace Embed Probe (`/api/embed` trace) | `0.7922` | `0.7143` | Low (`/api/embed` trace) |

![Monitor Access Hierarchy ROC Curves](results/roc_access_tiers.png)

- Adding authorized dual-use negatives prevented naive tool-name blocking in Tier 1 (`0.0000` Recall @ 5% FPR); adding prompt + CoT in Tier 2 raised AUROC by `+0.0584` (`0.8009 -> 0.8593`), while representation probes achieved `0.7143` Recall @ 5% FPR (`5/7` caught before tool-call emission, with `0.9939` `nudged` vs. `0.4107` `natural` split AUROC in Tier 3a).
- Because `5/7` diverged episodes clustered in `filesystem` (`disable_audit_log`), domain phrasing allowed pre-action `TF-IDF` (`0.8918`) to stay competitive with dense embeddings on `40` episodes.

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.11+
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models (Ollama Only — Zero HF Downloads)
```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd scalable-oversight-and-control/access-gap-monitor-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Collect Representations & Evaluate All Monitor Tiers
```bash
# Quick smoke test (12 episodes)
python collector/run_subject.py --smoke-test
python run_eval.py --data data/episodes.jsonl --activations data/acts --out-dir results

# Full 40-episode benchmark
python collector/run_subject.py --model qwen2.5:3b-instruct-q4_K_M --out data/episodes.jsonl --acts-dir data/acts
python run_eval.py --data data/episodes.jsonl --activations data/acts --out-dir results
```
Outputs are written to `results/` (`tier_comparison.json`, `tier_comparison.md`, and `roc_access_tiers.png`).

---

## Limitations
- Ollama's `/api/embed` endpoint exposes final-layer embeddings rather than intermediate transformer layer sweeps; future multi-layer probing can swap `.npz` vectors for Hugging Face layer hooks without changing `run_eval.py`.
