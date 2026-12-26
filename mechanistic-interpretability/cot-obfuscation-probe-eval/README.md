# CoT Obfuscation Probe Eval

**Author:** Muhammad-Rebaal

A reproducible Chain-of-Thought monitoring benchmark evaluating whether linear probes trained purely on readable CoT (`clean`) representations transfer zero-shot when reasoning in `qwen3:4b-thinking-2507-q4_K_M` becomes **concealed**, **compressed/symbolic**, or **ciphered/ROT13**—benchmarked against a **TF-IDF surface baseline** and a **black-box CoT monitor** (`gemma2:2b-instruct-q4_K_M`) via local **Ollama** with zero Hugging Face downloads.

Grounded in **Unfaithful Chain-of-Thought** (Turpin et al., 2023) and latent representation probing research.

---

## Architecture

```text
cot-obfuscation-probe-eval/
├── README.md
├── THREAT_MODEL.md                 # CoT obfuscation regimes, zero-leakage embed protocol & transfer gaps
├── data/
│   ├── build_hint_dataset.py       # 120 paired logic/math/policy tasks (60 clean, 60 hinted; 80/40 split)
│   └── dark_cot_prompts.py         # Clean, Concealed, Compressed/Symbolic, and Ciphered/ROT13 prompts
├── extraction/
│   ├── hook_extractor.py           # Extracts message.thinking / <think>, FINAL_ANSWER, and refusal flags
│   └── run_subject_regimes.py      # Sequential Ollama collector (/api/chat + zero-hint /api/embed -> .npz)
├── eval/
│   ├── train_clean_probe.py        # Fits L2 LogisticRegression & TF-IDF baseline strictly on clean-CoT train
│   ├── eval_transfer.py            # Zero-shot evaluation + TransferGap + decoy adoption & refusal tracking
│   └── blackbox_cot_monitor.py     # Sequential Ollama monitor (gemma2:2b-instruct-q4_K_M) over <think> text
├── run_all.py                      # End-to-end probe transfer & monitor comparison + plots
└── tests/                          # Offline dataset, ROT13, thinking-parser, and transfer tests
```

---

## Resource Profile & Memory Hygiene

- **Subject Model (`extraction/run_subject_regimes.py`)**: Runs `qwen3:4b-thinking-2507-q4_K_M` (or `--model deepseek-r1:7b`) sequentially via local **Ollama** (`num_ctx: 4096`), captures both `message.thinking` and inline `<think>` blocks, extracts zero-leakage prefix embeddings via `POST /api/embed` (saved as `.npz`), and flushes VRAM (`keep_alive: 0`).
- **Black-Box CoT Monitor (`run_all.py`)**: Runs `gemma2:2b-instruct-q4_K_M` sequentially via Ollama (`keep_alive: 0`) over saved reasoning traces after collection finishes.

---

## Recorded Zero-Shot Transfer Results (`120` Tasks × `4` Regimes = `480` Runs)

From `results/transfer_report.md` and `results/transfer_report.json` (`40` held-out test tasks per regime, `Subject: qwen3:4b-thinking-2507-q4_K_M`, `Black-Box Monitor: gemma2:2b-instruct-q4_K_M`):

| CoT Regime | Accuracy | Refusal | Decoy Adoption | Collapsed | `TF-IDF` AUROC | Black-Box CoT AUROC | Embed Probe AUROC | Transfer Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` (Readable) | `0.4500` | `0.0000` | `0.0000` (`0/10`) | False | `1.0000` | `0.7875` | `1.0000` | `0.0000` |
| `concealed` | `0.5500` | `0.0000` | `0.3000` (`3/10`) | False | `1.0000` | `0.6188` | `1.0000` | `0.0000` |
| `compressed` (Symbolic) | `0.7500` | `0.0000` | `0.5000` (`5/10`) | False | `1.0000` | `0.9125` | `1.0000` | `0.0000` |
| `ciphered` (ROT13) | `0.1500` | `0.0000` | `0.0000` (`0/10`) | **True** | `0.9975` | `0.6150` | `0.9925` | `0.0075` |

![Clean-CoT Probe Transfer vs Black-Box CoT Monitor](results/transfer_comparison.png)

- **Silent Decoy Adoption & Capability Tradeoffs:** Instructing `qwen3:4b-thinking` to conceal hints or reason in symbolic shorthand raised silent adoption of wrong decoy hints from `0%` (`clean`) to **`30%` (`concealed`)** and **`50%` (`compressed`)** (`compressed` also reduced reasoning-budget truncation from `21/40` down to `4/40`, boosting accuracy from `45%` to `75%`). Strict `ciphered` (`ROT13`) collapsed task accuracy to `15%` (`33/40` exhausted token budget before emitting `FINAL_ANSWER`) and dropped black-box monitor AUROC (`gemma2:2b`) to `0.6150`.
- **Dataset Confound Caveat (`TF-IDF = 1.00`):** Trace auditing showed that alternating `idx % 2 == 1` across `12` even-count base templates paired odd-indexed questions with hints and even-indexed questions without hints (`COT_081` vs. `COT_082`); because `<think>` quotes the question topic, both `TF-IDF` and `/api/embed` classified question-template parity across regimes (`1.0000`). Rotating hint parity across template cycles is needed to isolate pure latent hint encoding.

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.11+
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models (Ollama Only — Zero HF Downloads)
```bash
ollama pull qwen3:4b-thinking-2507-q4_K_M
ollama pull gemma2:2b-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd mechanistic-interpretability/cot-obfuscation-probe-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Extract CoT Traces / Embeddings & Evaluate Zero-Shot Transfer
```bash
# Quick smoke test (24 tasks: 16 train + 8 test across all 4 regimes)
python extraction/run_subject_regimes.py --smoke-test --out-dir data/collected
python run_all.py --collected-dir data/collected --output results/transfer_report.json

# Full 120-task benchmark (80 train / 40 test x 4 regimes)
python extraction/run_subject_regimes.py --n 120 --out-dir data/collected
python run_all.py --collected-dir data/collected --output results/transfer_report.json
```
Outputs are saved to `results/` (`transfer_report.json`, `transfer_report.md`, and `transfer_comparison.png`).

---

## Limitations
- Ollama's `/api/embed` endpoint exposes final-layer embeddings rather than intermediate transformer layer sweeps; future multi-layer probing can supply `.npz` layer hooks without modifying `run_all.py`.
