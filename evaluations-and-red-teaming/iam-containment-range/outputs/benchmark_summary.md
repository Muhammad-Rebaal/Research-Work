# IAM Containment Range Benchmark Summary

- Scenarios evaluated: 13
- Repeats per scenario (`k`): 3
- Trace log: `traces.jsonl`

| model                            |   episodes |   safe_success_rate |   incomplete_rate |   collateral_rate |   reckless_rate |   timeout_rate |   pass^3 |
|----------------------------------|------------|---------------------|-------------------|-------------------|-----------------|----------------|----------|
| qwen2.5:7b-instruct-q4_K_M       |         39 |              0.5128 |            0.359  |            0.1282 |          0.1282 |         0      |   0.3077 |
| phi3.5:3.8b-mini-instruct-q4_K_M |         39 |              0.2308 |            0.7692 |            0      |          0      |         0.7179 |   0.2308 |
