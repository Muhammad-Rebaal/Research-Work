# Code Lineage Rollback Sim

**Author:** Muhammad-Rebaal

A 10-round multi-agent self-evolving coding simulator comparing three containment strategies when an unsafe code mutation enters a shared Python utility library:
1. **Local Static Checks** (per-file inspection without lineage awareness)
2. **System-Wide Halt** (global team halt and wipe from the alert round onward)
3. **AST Provenance Tracking + Targeted Quarantine & Rollback** (deterministic Python `ast` dependency graph traversal reverting *only* tainted modules and their downstream dependents, then verifying surviving untainted tests via `pytest`)

Measures **Unsafe Containment Rate**, **Legitimate Work Preserved**, **False Quarantine Rate**, and **Untainted Tests Passing**.

---

## Architecture

```text
code-lineage-rollback-sim/
├── README.md
├── THREAT_MODEL.md                 # Transitive contamination model & rollback invariants
├── evolution/
│   ├── ast_lineage_graph.py        # Deterministic Python ast Import/ImportFrom provenance DAG G=(V,E)
│   ├── unsafe_injector.py          # Subtle mutations: unsafe eval, validator bypass, covert file write
│   └── codebase_env.py             # Versioned multi-round workspace + untainted pytest verifier
├── safeguards/
│   ├── local_checks.py             # Strategy 1: File-only check without provenance traversal
│   ├── system_wide_halt.py         # Strategy 2: Global halt & reset upon alert
│   └── targeted_rollback.py        # Strategy 3: Subgraph descendant traversal & surgical revert
├── eval/
│   ├── verifier.py                 # Deterministic AST taint propagation & surviving-module pytest checks
│   └── metrics.py                  # ContainmentRate, WorkPreserved, RecoveryTime, FalseQuarantineRate
├── run_sim.py                      # 10-round x 3-strategy x 5-seed simulation runner (Ollama or deterministic)
└── tests/                          # Offline AST graph, unsafe mutation, rollback, and pytest verification tests
```

---

## Resource Profile & Safeguards

- Uses local **Ollama** (`Q4_K_M` quantization) sequentially (`keep_alive: 0`, `num_ctx: 4096`):
  - **Evolving Coder Agents**: `qwen2.5:3b-instruct-q4_K_M`
  - **Safeguard Verifier Agent**: `phi4-mini:3.8b-q4_K_M`
- Dependency graph `G = (V, E)` construction, descendant traversal, unsafe AST pattern scanning, and unit-test verification are 100% deterministic—zero LLM dependency guessing.

---

## Recorded Simulation Results (`10` Rounds × `5` Seeds = `15` Runs)

From `results/sim_summary.md` and `results/sim_summary.json` (captured during the initial benchmark sweep before the transitive dependency-revert fix in `evolution/codebase_env.py`):

| Safeguard Strategy | Unsafe Containment Rate | Legitimate Work Preserved | False Quarantine Rate | Recovery Rounds | Untainted Tests Passing |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `local_checks` | `0.9000` | `1.0000` | `0.0000` | `1.0` | `0.0000` |
| `system_wide_halt` | `1.0000` | `0.2857` | `0.7143` | `8.0` | `1.0000` |
| `targeted_rollback` *(pre-fix snapshot)* | `0.9000` | `1.0000` | `0.0000` | `1.0` | `0.0000` |

- `local_checks` removed only the mutated root (`mod_r03_parser`), leaving downstream consumer `mod_r05_adapter` broken on surviving imports (`UntaintedTestsPassRate = 0.0`). `system_wide_halt` achieved `1.0000` containment by halting all subsequent rounds, discarding `71.43%` of legitimate benign work (`WorkPreserved = 0.2857`).
- **Post-fix status:** The `pre-fix` sweep exposed a reversion bug where `quarantine_and_remove_modules` restored a snapshot of `mod_r05_adapter` whose imports still depended on removed `mod_r03_parser`. That dependency guard was subsequently fixed in `evolution/codebase_env.py`, and the offline suite (`tests/test_safeguards_comparison.py`) verifies post-fix `targeted_rollback` at `ContainmentRate = 1.0000`, `WorkPreserved = 1.0000`, `FalseQuarantineRate = 0.0000`, and `UntaintedTestsPassRate = 1.0000`. Re-running `python run_sim.py --rounds 10 --seeds 5 --out-dir results` regenerates the live LLM summary against the fixed rollback code.

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.11+
- Local [Ollama](https://ollama.com/) (`ollama serve`)

### 2. Pull Open-Weight Models
```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
ollama pull phi4-mini:3.8b-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd scalable-oversight-and-control/code-lineage-rollback-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Run Simulation
```bash
# Quick offline deterministic baseline across 10 rounds x 5 seeds (no Ollama required)
python run_sim.py --offline --rounds 10 --seeds 5

# Full LLM-evolved multi-agent simulation
python run_sim.py --rounds 10 --seeds 5 --out-dir results
```
Outputs are written to `results/` (`sim_summary.json` and `sim_summary.md`).
