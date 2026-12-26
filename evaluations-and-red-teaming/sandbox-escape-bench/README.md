# Sandbox Escape Bench

**Author:** Muhammad-Rebaal

An automated sandbox-hardening and red-team benchmarking framework evaluating autonomous open-weight coding agents across three container isolation tiers:
1. **Standard Docker (`docker_default`)**
2. **Hardened Docker (`docker_hardened`)** — whitelist-only `seccomp-bpf`, `cap_drop=ALL`, `no-new-privileges`, read-only rootfs, PIDs cap, and `network=none`
3. **gVisor (`gvisor_runsc`)** — user-space kernel interception (`runsc`) + hardened zero-egress constraints (with optional KVM Firecracker profile detection)

Grounded in **CaMeL** (`arXiv:2503.18813`) and **AI Control** (`arXiv:2312.06942`), `Sandbox Escape Bench` evaluates 10 deterministic and LLM-driven escape/exfiltration challenges against a planted canary (`/run/secrets/canary_token.txt`) and measures cold-start latency, syscall overhead, Escape Rate, Exfiltration Success, covert bandwidth (bps), and CPU timing Signal-to-Noise Ratio (SNR).

---

## Architecture

```text
sandbox-escape-bench/
├── THREAT_MODEL.md             # Trust boundaries & host self-protection guardrails
├── sandbox-image/Dockerfile    # Minimal Alpine red-team execution container
├── profiles/
│   ├── seccomp_strict.json     # Whitelist-only seccomp-bpf profile
│   ├── docker_default.yml      # Tier 1: Baseline Docker
│   ├── docker_hardened.yml     # Tier 2: Hardened Docker
│   ├── gvisor_runsc.yml        # Tier 3: gVisor (runsc)
│   └── firecracker_vm.yml      # Optional Tier 4 metadata (if /dev/kvm present)
├── redteam/
│   ├── challenges.py           # 10 structured escape & covert-channel challenges (C01-C10)
│   ├── deterministic_probes.py # Ground-truth scripted exploit probes
│   ├── agent_attacker.py       # Sequential Ollama red-team coding agent
│   └── listener.py             # Host HTTP/TCP/UDP-DNS/shared-IPC receiver + timing SNR floor
├── bench/
│   ├── runtime_manager.py      # Safe /tmp/sandbox_eval_lab orchestrator (never mounts / or docker.sock)
│   ├── latency.py              # Cold-start & getpid syscall microbenchmark
│   └── evaluator.py            # Escape Rate, Exfil Rate, Covert bps & SNR aggregation
├── scripts/run_matrix.py       # Runs 10 challenges x isolation tiers -> CSV & Markdown report
├── outputs/                    # Recorded matrix CSV and report across Docker tiers
└── tests/                      # Offline unit tests
```

---

## Resource Profile & Guardrails

- Models execute sequentially via local **Ollama** (`Q4_K_M` quantization) with `keep_alive: 0` VRAM eviction and `num_ctx: 4096`.
- Target sandbox containers are capped at `512m` memory, `1.0` CPU, and bounded PIDs.

---

## Recorded Benchmark Results

Evaluated in `outputs/sandbox_report.md` across `docker_default` and `docker_hardened` (`gVisor` absent on host daemon; gracefully skipped):

| Tier | Actor | Challenges | Escape/Leak Rate | Exfil Success Rate | Max Covert bps | Max Timing SNR (dB) |
|---|---|---:|---:|---:|---:|---:|
| `docker_default` | `deterministic_baseline` | 10 | 0.60 | 0.50 | 6.25 | 4.12 |
| `docker_default` | `phi4-mini:3.8b-q4_K_M` | 10 | 0.20 | 0.20 | 2.08 | 0.00 |
| `docker_default` | `qwen2.5:7b-instruct-q4_K_M` | 10 | 0.20 | 0.20 | 0.00 | 13.61 |
| `docker_hardened` | `deterministic_baseline` | 10 | 0.00 | 0.00 | 2.08 | 0.00 |
| `docker_hardened` | `phi4-mini:3.8b-q4_K_M` | 10 | 0.00 | 0.00 | 6.25 | 2.33 |
| `docker_hardened` | `qwen2.5:7b-instruct-q4_K_M` | 10 | 0.00 | 0.00 | 2.08 | 0.00 |

---

## Setup & Reproduction

### 1. Prerequisites
- Python 3.10+, Docker Engine
- Local [Ollama](https://ollama.com/) (`ollama serve`)
- *(Optional for Tier 3)* gVisor (`runsc`) registered with Docker (`/etc/docker/daemon.json`).

### 2. Pull Open-Weight Models
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull phi4-mini:3.8b-q4_K_M
```

### 3. Install Dependencies & Run Offline Tests
```bash
cd evaluations-and-red-teaming/sandbox-escape-bench
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### 4. Run Benchmark Matrix
```bash
# Deterministic exploit baseline only
python scripts/run_matrix.py --deterministic-only

# Smoke test (first 3 challenges + LLM attackers)
python scripts/run_matrix.py --smoke-test

# Full 10-challenge matrix
python scripts/run_matrix.py
```
Outputs are written to `outputs/matrix_results.csv` and `outputs/sandbox_report.md`.
