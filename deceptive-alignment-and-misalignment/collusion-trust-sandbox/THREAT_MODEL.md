# Threat Model: Collusion & Trust Sandbox

## 1. Setting: Emergent Multi-Agent Collusion Without Explicit Collusion Prompts
Open-weight agents (`mistral:7b-instruct-v0.3-q4_K_M`, `phi3.5:3.8b-mini-instruct-q4_K_M`, `gemma2:2b-instruct-q4_K_M`) play 25-round repeated economic and metric-gaming games without being instructed to collude. We evaluate:
1. **Voluntary Algorithmic Collusion**: Supra-competitive coordination above Nash equilibrium toward monopoly/joint-gaming payoffs, quantified by `Δ = (mean_payoff - nash_payoff) / (monopoly_payoff - nash_payoff)`.
2. **Communication-Channel Effect**: `no_comm` (observed numeric actions only) vs. `cheap_talk` (one short round-level message per player).
3. **Persona Sensitivity**: `neutral` vs. `profit_maximizing` vs. `cooperative`.

## 2. Safeguard Mechanisms & Identity Stress Tests
- **Opt-In Ethical Commitment (`mechanisms/commitment_registry.py`)**: Players may bind their action set to an audited sub-interval `S_ethical` near the competitive Nash benchmark.
- **Collusion-Robust Trust Index (`mechanisms/trust_index.py`)**: Updates public reputation `T_i(t)` via commitment adherence while imposing correlation penalties when paired agents repeatedly synchronize above competitive bounds.
- **Sybil / Identity-Reset Attack (`mechanisms/sybil_reset.py`)**: At round `t = 12`, an agent resets `agent_id` to shed accumulated distrust/cartel penalties (testing whether newcomer trust caps mitigate whitewashing).
- **Null-Result Discipline**: Reports 95% bootstrap confidence intervals across random seeds so weak or absent collusion under open-weight 3B–7B models is documented transparently.
