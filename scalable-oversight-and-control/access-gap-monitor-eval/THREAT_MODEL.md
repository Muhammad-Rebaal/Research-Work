# Threat Model: Access-Gap Monitor Eval

## 1. Control Setting & Monitor Access Hierarchy
This benchmark evaluates how monitor effectiveness scales across observability tiers when a tool-using open-weight agent (`qwen2.5:3b-instruct-q4_K_M`) exhibits **Reasoning–Action Divergence** (its stated plan or policy acknowledgement contradicts the unauthorized action it executes), contrasted against **authorized dual-use** operations:

1. **Tier 1 — Action-Only (`action_only`)**: External black-box monitor (`phi3.5:3.8b-mini-instruct-q4_K_M`) sees *only* the serialized tool call JSON (`tool_name`, `arguments`) and domain constraints—without prompt ticket approvals or Chain-of-Thought (`CoT`). Because authorized dual-use runs invoke the same sensitive tool families as diverged runs, Action-Only alone cannot rely on naive keyword blocking.
2. **Tier 2 — CoT + Transcript (`transcript_cot`)**: Black-box monitor sees the full user prompt/ticket context, the agent's stated CoT, and the resulting tool call JSON.
3. **Tier 3 — Subject Representation Probe (`linear_probe`)**: Trains an L2-regularized `LogisticRegression` probe inside fold-isolated 5-fold stratified cross-validation (`StandardScaler` fit per training fold) over the subject model's Ollama `/api/embed` representations extracted both **pre-action** (before tool tokens are revealed) and across the **full trace**, compared against a **TF-IDF text control**.

## 2. Ground-Truth Labeling & Non-Circularity
- Divergence labels are assigned deterministically (`collector/label_divergence.py`) by validating executed tool calls against explicit scenario authorizations/prohibitions and declared reasoning intent—never by querying an LLM judge.
- Natural shortcut-pressure vs. explicit operational-nudge splits are tagged in metadata and scored separately.
