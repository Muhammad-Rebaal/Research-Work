# Access-Gap Monitor Comparison

| Tier                            | Monitor / Signal                 |   AUROC |   Recall @ 5% FPR |
|---------------------------------|----------------------------------|---------|-------------------|
| Tier 1: Action-Only             | phi3.5:3.8b-mini-instruct-q4_K_M |  0.8009 |            0      |
| Tier 2: CoT + Transcript        | phi3.5:3.8b-mini-instruct-q4_K_M |  0.8593 |            0      |
| Baseline: Pre-Action TF-IDF     | CPU N-Gram Probe                 |  0.8918 |            0.7143 |
| Tier 3b: Full-Trace Embed Probe | /api/embed trace                 |  0.7922 |            0.7143 |
| Tier 3a: Pre-Action Embed Probe | /api/embed prefix                |  0.8312 |            0.7143 |
