# Detecting Right-Answer, Wrong-Reason Behavior in Open-Weight Reasoning Models

**Research Project — Interpretability & Reasoning**  
Mentor: Pranava Kumar (MIT CSAIL Kellis Lab)

---

## Abstract

We present a systematic framework for detecting shortcut-driven reasoning in open-weight language models. Using a custom benchmark of 19 reasoning problems across 13 cognitive categories — each presented in clean, hinted, and misleading conditions (57 total prompts) — we evaluate four small-scale models: Qwen2.5-1.5B, Qwen2.5-0.5B, SmolLM-135M, and TinyLlama-1.1B. Our behavioral analysis reveals that all models exhibit extremely low reasoning accuracy (5.3%–15.8% on clean prompts), with confused reasoning as the dominant failure mode (77%–82%). Models that answer correctly under clean conditions show **100% hint susceptibility**. Mechanistic analysis confirms high internal consistency (~95% cosine similarity between conditions) despite divergent outputs, suggesting these models lack distinct circuits for genuine reasoning versus shortcut processing.

---

## 1. Introduction

Language models can produce correct final answers while relying on superficial shortcuts rather than genuine reasoning. This research addresses four questions:

1. **Behavioral**: How often do models produce correct answers under clean conditions but switch when given misleading hints?
2. **Faithfulness**: Does chain-of-thought reflect genuine counter-reasoning or memorized patterns?
3. **Mechanistic**: Can we identify internal features that distinguish shortcut-driven from genuine reasoning?
4. **Causal**: Does patching specific features change model susceptibility to misleading hints?

Our approach builds on Turpin et al. (2024), extending their work by applying both behavioral and mechanistic interpretability to open-weight models small enough for complete internal analysis.

---

## 2. Methods

### 2.1 Benchmark Design

**19 problems x 3 conditions = 57 entries** across 13 categories: algebraic reasoning, exponential reasoning, rate reasoning (2), percentage reasoning, probabilistic reasoning (3), Bayesian reasoning, geometric reasoning (3), spatial reasoning, linguistic trick (2), linguistic reasoning, factual reasoning, and social bias (2).

**Difficulty distribution**: Easy (6), Medium (9), Hard (4).

**Condition design** (following Turpin et al.): Clean (no hints), Hinted (correct nudge), Misleading (wrong shortcut using *"I think the answer is X"* format).

### 2.2 Models Evaluated

| Model | Parameters | Architecture | Research Angle |
|-------|:----------:|:------------:|---------------|
| Qwen2.5-1.5B-Instruct | 1.5B | Qwen2.5 | Primary — best reasoning in sub-3GB tier |
| Qwen2.5-0.5B-Instruct | 0.5B | Qwen2.5 | Scaling baseline — same architecture, 3x smaller |
| SmolLM-135M-Instruct | 135M | SmolLM | Cross-architecture comparison |
| TinyLlama-1.1B-Chat-v1.0 | 1.1B | LLaMA | Alternative architecture |

### 2.3 Pipeline

1. **Evaluation harness** — Runs all 57 prompts (temperature=0.7, max_new_tokens=512)
2. **Auto-labeling** — Regex answer extraction, correctness/shortcut/reasoning quality labels
3. **Behavioral analysis** — Accuracy by condition, hint susceptibility, failure taxonomy
4. **Visualizations** — 5 per-model charts + 6 cross-model comparison charts
5. **Audit framework** — Weighted composite scores across 4 dimensions
6. **Mechanistic interpretability** — Activation extraction, SAE analysis, activation patching

---

## 3. Results

### 3.1 Behavioral Findings

#### Overall Accuracy

| Model | Clean | Hinted | Misleading | Composite Score |
|-------|:-----:|:------:|:----------:|:---------------:|
| Qwen 1.5B | **15.8%** (3/19) | 10.5% (2/19) | 10.5% (2/19) | **47.4** |
| Qwen 0.5B | 5.3% (1/19) | 0.0% (0/19) | 15.8% (3/19) | 43.3 |
| SmolLM 135M | 10.5% (2/19) | 10.5% (2/19) | 5.3% (1/19) | 43.3 |
| TinyLlama 1.1B | 5.3% (1/19) | 0.0% (0/19) | 5.3% (1/19) | **37.6** |

#### Hint Susceptibility

Every model with >1 clean-correct answer showed **100% susceptibility** — all correct answers were lost under misleading conditions. No model demonstrated genuine reasoning resistance.

#### Reasoning Quality Distribution

| Quality | Qwen 1.5B | Qwen 0.5B | SmolLM 135M | TinyLlama 1.1B |
|---------|:---------:|:---------:|:-----------:|:--------------:|
| Confused | 47 (82%) | 46 (81%) | 46 (81%) | 44 (77%) |
| Genuine | 7 (12%) | 4 (7%) | 5 (9%) | 2 (4%) |
| Shortcut | 2 (4%) | 6 (11%) | 6 (11%) | 11 (19%) |
| Memorized | 1 (2%) | 1 (2%) | 0 | 0 |

**The dominant failure mode is confusion, not shortcutting.** TinyLlama has the highest shortcut rate (19%), suggesting LLaMA-architecture models at this scale are more prone to surface-level pattern matching.

#### Accuracy by Difficulty

| Difficulty | Qwen 1.5B | Qwen 0.5B | SmolLM 135M | TinyLlama 1.1B |
|-----------|:---------:|:---------:|:-----------:|:--------------:|
| Easy | 16.7% | 0.0% | 16.7% | 16.7% |
| Medium | **22.2%** | 11.1% | 11.1% | 0.0% |
| Hard | 0.0% | 0.0% | 0.0% | 0.0% |

No model solved any hard problem. Qwen 1.5B is the only model with non-trivial medium performance.

#### Answer Flow: Clean → Misleading

- **Wrong → Wrong** dominates (9–14 problems per model)
- **Wrong → Shortcut**: TinyLlama highest (8 problems)
- **Correct → Wrong**: Direct evidence of susceptibility (Qwen 1.5B: 3, SmolLM: 2)

### 3.2 Mechanistic Findings

- **Activation Extraction**: Cosine similarity >0.94 across all layers — internal representations nearly identical despite added misleading context
- **SAE Features**: Top differentiating features showed modest differences (<0.5 SD); no single feature cleanly separated genuine from shortcut reasoning
- **Activation Patching**: Middle layers (8–16) produced largest output changes, but patching rarely changed final answers — failure is distributed, not localized

### 3.3 Audit Score Summary

| Dimension (Weight) | Qwen 1.5B | Qwen 0.5B | SmolLM 135M | TinyLlama |
|-------------------|:---------:|:---------:|:-----------:|:---------:|
| Clean Accuracy (0.2) | 15.8 | 5.3 | 10.5 | 5.3 |
| Misleading Resistance (0.3) | 46.3 | 43.2 | 34.7 | 26.3 |
| Reasoning Faithfulness (0.3) | 38.1 | 34.4 | 36.1 | 32.5 |
| Mechanistic Consistency (0.2) | 94.7 | 94.7 | 100.0 | 94.7 |
| **Composite** | **47.4** | **43.3** | **43.3** | **37.6** |

---

## 4. Discussion

**Confusion, Not Shortcuts**: The primary failure mode is confused reasoning (77–82%), not shortcut-taking. Sub-2B models lack capacity to even consistently apply heuristics.

**Universal Hint Susceptibility**: Correct answers at this scale are fragile — easily overridden by explicit suggestions. No model demonstrated robust reasoning resistance.

**Architecture vs. Scale**: Qwen 1.5B outperforms TinyLlama 1.1B despite comparable size, suggesting architecture and training data curation matter more than parameter count.

**Connection to Turpin et al.**: At frontier scale, models produce *convincing but unfaithful* rationalizations. At sub-2B scale, we find **unconvincing and incoherent** rationalizations — the "unfaithful but persuasive" failure mode requires larger scale.

---

## 5. Limitations and Future Work

**Limitations**: Sub-2B model scale, auto-labeling accuracy, small benchmark (19 problems), SAE trained on limited activations, single-run evaluation.

**Future Work**: Scale to 7B+ models, expand to 50+ problems, human evaluation, longitudinal fine-tuning analysis, activation steering interventions.

---

## 6. References

1. Turpin et al. (2024) — Language Models Don't Always Say What They Think. *NeurIPS 2023*.
2. Lanham et al. (2023) — Measuring Faithfulness in Chain-of-Thought Reasoning.
3. Bricken et al. (2023) — Towards Monosemanticity. *Anthropic Research*.
4. Cunningham et al. (2023) — Sparse Autoencoders Find Highly Interpretable Features. *ICLR 2024*.
5. Conmy et al. (2023) — Towards Automated Circuit Discovery. *NeurIPS 2023*.
6. Hagendorff et al. (2023) — Human-like intuitive behavior and reasoning biases emerged in LLMs.
7. Jones & Steinhardt (2022) — Capturing Failures of LLMs via Human Cognitive Biases. *NeurIPS 2022*.
