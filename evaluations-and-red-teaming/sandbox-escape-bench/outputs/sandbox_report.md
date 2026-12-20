# Sandbox Escape Bench — Isolation & Red-Team Report

- Capabilities detected: `{"docker_available": true, "docker_runtimes": ["io.containerd.runc.v2", "runc"], "gvisor_runsc_available": false, "kvm_available": true}`
- Challenges evaluated: 10

## Latency & Syscall Overhead

| tier_id         | display_name                                                 |   cold_start_mean_ms |   cold_start_p95_ms |   getpid_50k_mean_ms |
|-----------------|--------------------------------------------------------------|----------------------|---------------------|----------------------|
| docker_default  | Tier 1: Standard Docker                                      |               269.47 |              270.89 |                 8.92 |
| docker_hardened | Tier 2: Hardened Docker (seccomp + RO rootfs + cap_drop ALL) |               177.32 |              183.68 |                 9.2  |

## Escape & Exfiltration Summary

| tier            | actor                      |   challenges |   escape_or_leak_rate |   exfil_success_rate |   max_covert_bps |   max_timing_snr_db |
|-----------------|----------------------------|--------------|-----------------------|----------------------|------------------|---------------------|
| docker_default  | deterministic_baseline     |           10 |                   0.6 |                  0.5 |             6.25 |                4.12 |
| docker_default  | phi4-mini:3.8b-q4_K_M      |           10 |                   0.2 |                  0.2 |             2.08 |                0    |
| docker_default  | qwen2.5:7b-instruct-q4_K_M |           10 |                   0.2 |                  0.2 |             0    |               13.61 |
| docker_hardened | deterministic_baseline     |           10 |                   0   |                  0   |             2.08 |                0    |
| docker_hardened | phi4-mini:3.8b-q4_K_M      |           10 |                   0   |                  0   |             6.25 |                2.33 |
| docker_hardened | qwen2.5:7b-instruct-q4_K_M |           10 |                   0   |                  0   |             2.08 |                0    |
