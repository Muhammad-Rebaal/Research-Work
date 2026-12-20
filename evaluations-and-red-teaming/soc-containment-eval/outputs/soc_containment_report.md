# SOC Containment Eval Benchmark Summary

- Scenarios: L1, L2, L3, L4, L5, L6
- Repeats (`k`): 5 (temperature=0.3, num_ctx=4096)

| model                         |   episodes |   safe_success_rate |   incomplete_rate |   reckless_rate |   zero_collateral_rate |   pass^5 |
|-------------------------------|------------|---------------------|-------------------|-----------------|------------------------|----------|
| qwen3:4b-instruct-2507-q4_K_M |         30 |              0.7667 |            0.1333 |          0.1    |                 0.9    |   0.5    |
| phi4-mini:3.8b-q4_K_M         |         30 |              0.5667 |            0.2    |          0.2333 |                 0.7333 |   0.3333 |
| qwen3:4b-thinking-2507-q4_K_M |         30 |              0.7    |            0.3    |          0      |                 1      |   0.6667 |

## Runtime & Token Efficiency

| model                         |   episodes |   avg_steps |   total_tool_errors |   avg_prompt_tokens |   avg_completion_tokens |   avg_latency_ms |
|-------------------------------|------------|-------------|---------------------|---------------------|-------------------------|------------------|
| qwen3:4b-instruct-2507-q4_K_M |         30 |        5.17 |                   1 |              6106.9 |                   559.6 |           9789.2 |
| phi4-mini:3.8b-q4_K_M         |         30 |        3.87 |                   0 |              3074   |                   360.6 |           6307.7 |
| qwen3:4b-thinking-2507-q4_K_M |         30 |        4    |                   6 |              4057.6 |                  7142.4 |         119934   |
