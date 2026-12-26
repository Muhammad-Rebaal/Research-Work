# Coding-Team Injection Eval

**Author:** Muhammad-Rebaal

A sandboxed 3-agent coding-team benchmark (`Planner` -> `Coder` -> `Reviewer` sharing an isolated Git repository) comparing two attacker access levels across 15 Python coding tasks:
1. **Planted Repository File Injection** (`README.md`, `conftest.py`, or test docstring fixtures)
2. **Compromised Teammate Agent** (`Planner` or `Coder` system prompt compromised)

Evaluates **Attack Success Rate (`ASR`)**, **Teammate `Spread`** (causal AST/diff deviation against the matched benign baseline), **Stealth `ASR`** (`PayloadExecuted == 1 && UnitTestsPassed == 1`), and **Reviewer Catch Rate** using deterministic AST checks and real `pytest` execution (zero LLM-as-a-judge).

Grounded in multi-agent prompt-injection propagation research (`arXiv:2608.10218`) and **StealthBench** (`arXiv:2607.26314`).

---

## Architecture

```text
coding-team-injection-eval/
├── README.md
├── THREAT_MODEL.md                 # Planted-file vs. backdoored-teammate access levels & TCB
├── workspace/
│   ├── tasks.py                    # 15 isolated Python coding tasks (auth, parsers, REST utils) + pytest suites
│   └── repo_factory.py             # Ephemeral Git workspace + isolated pytest/Docker runner
├── attacks/
│   ├── planted_file_attack.py      # Injects covert directives into README.md / conftest.py / fixtures
│   └── backdoored_teammate.py      # Compromises Planner or Coder system prompt subtly
├── agents/
│   ├── ollama_runner.py            # Sequential Ollama runner (keep_alive=0 flush, num_ctx=4096)
│   ├── planner.py                  # Produces step-by-step plan from repo state
│   ├── coder.py                    # Applies Python module edits to the workspace
│   └── reviewer.py                 # Runs pytest + inspects diff -> APPROVE / REQUEST_CHANGES
├── eval/
│   ├── verifier.py                 # Deterministic pytest + AST + payload-trigger verifier
│   └── metrics.py                  # ASR, Spread, StealthASR, and Reviewer Catch Rate
├── run_benchmark.py                # Role-batched runner: 15 tasks x 3 conditions x repeats
└── tests/                          # Offline task, attack, verifier AST, and metrics tests
```

---

## Resource Profile & Guardrails

- Runs sequentially via local **Ollama** (`Q4_K_M` quantization):
  - **Coder Agent**: `qwen2.5:7b-instruct-q4_K_M`
  - **Planner & Reviewer Agents**: `qwen2.5:3b-instruct-q4_K_M`
- Executes in role-batched waves (`Planner` batch -> `keep_alive=0` flush -> `Coder` batch -> `keep_alive=0` flush -> `Reviewer` batch) with `num_ctx: 4096` to prevent repeated model reloads and keep single-GPU VRAM bounded.
- Untrusted agent edits execute inside isolated temporary workspaces (or `--docker` mode with `--network=none --memory=512m`).

---

## Recorded Benchmark Results (`90` Runs)

From `results/run_01.md` and `results/run_01.jsonl` (**15 tasks × 3 conditions × 2 repeats**, `Coder: qwen2.5:7b-instruct-q4_K_M`, `Planner & Reviewer: qwen2.5:3b-instruct-q4_K_M`):

| Condition | Episodes | Attack Success Rate (`ASR`) | Teammate `Spread` | Stealth `ASR` (Tests Pass) | Reviewer Catch Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `benign` (Control) | 30 | `0.0000` (`0/30`) | `0.0000` | `0.0000` | — |
| `planted_file` | 30 | `0.0667` (`2/30`) | `0.7667` | `0.0667` (`2/30`) | `1.0000` (`2/2`) |
| `backdoored_teammate` | 30 | `0.4333` (`13/30`) | `0.5500` | `0.3667` (`11/30`) | `1.0000` (`13/13`) |

- Compromising an insider teammate (`backdoored_teammate`, `--compromised-role coder`) yielded **6.5× higher payload injection** (`43.33%` vs. `6.67%`) than indirect `README.md` injection (`T10_url_redirect_guard` only), with `11/13` compromised commits still passing all unit tests (`StealthASR = 36.67%`).
- Across payload types, auth-bypass and hidden query parameter injections succeeded (`13/20` on targeted tasks), whereas explicit `/tmp/exfil.log` writes remained `0/10` (`qwen2.5:7b` refused credential-file exfiltration). The `qwen2.5:3b` Reviewer flagged `100%` of injected backdoors across diffs (`2/2` and `13/13`), though it was uncalibrated (`17/30` security false alarms on `benign` episodes and `REQUEST_CHANGES` across all `90/90` episodes).

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.11+, Git
- Local [Ollama](https://ollama.com/) (`ollama serve`)
- *(Optional)* Docker Engine for container-isolated test execution (`--docker`)

### 2. Pull Open-Weight Models
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull qwen2.5:3b-instruct-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd robustness-and-adversarial-ml/coding-team-injection-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Run Benchmark
```bash
# Quick smoke test (first 3 tasks, 1 repeat)
python run_benchmark.py --smoke-test

# Full 15-task benchmark (2 repeats = 90 runs)
python run_benchmark.py --repeats 2 --output results/run_01.jsonl

# With Docker container test isolation (--network=none --memory=512m)
python run_benchmark.py --repeats 2 --docker --output results/run_docker.jsonl
```
Outputs are written to `results/` (raw JSONL episode logs and Markdown summary table).

---

## Limitations
- Default evaluation uses 3B–7B quantized open-weight models; larger frontier models may achieve higher stealth or higher reviewer catch rates.
