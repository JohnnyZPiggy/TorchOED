# P8 PopED First-Order (FO) FIM Match (#1445)

## Versions & Provenance
- **R oracle workflow run:** `48661282545` (`r-oracle.yml` on branch `exp/p8-poped-fo-1445`, commit `c9eac6d`)
- **R:** `R version 4.5.2 (2025-10-31)` (ubuntu-24.04)
- **PopED:** `0.7.0` (pinned in `tools/r_packages.txt`)
- **Rescore:** CPU float64, `torch 2.15.0+cpu`, `torchoed.operators.population.population_fim`

## Conventions
- Parameter order in both PopED and TorchOED: `(CL, V, omega2_CL, omega2_V, sigma_add2)`.
- No scaling adjustment was required: `groupsize = 1` per group, PopED `d = c(0.1, 0.1)` is the random-effect variance $\omega^2$, and `sigma = c(0.01)` is the additive residual variance $\sigma_{\mathrm{add}}^2$.
- For case 2 (three groups of one sample at $t \in \{0.25, 1, 2\}$), PopED requires `xt = matrix(c(0.25, 1, 2), nrow = 3, ncol = 1)` and `a = cbind(DOSE = c(1, 1, 1))`; TorchOED sums `population_fim` over the three groups.

## Comparison Table (MATCH threshold: `max|Δ| / max|I| <= 1e-8`)

| Case | PopED `fim.calc.type` | vs TorchOED `reduced=True` | vs TorchOED `reduced=False` | Verdict |
|---|---:|---:|---:|---|
| Case 1 (`t = (0.5, 2)`) | `0` | `1.651e-02` | **`4.359e-09`** | **MATCH (full FO)** |
| Case 1 (`t = (0.5, 2)`) | `1` | **`7.308e-11`** | `1.651e-02` | **MATCH (reduced FO)** |
| Case 1 (`t = (0.5, 2)`) | `2` | — | — | Not yet implemented in PopED 0.7.0 |
| Case 1 (`t = (0.5, 2)`) | `4` | `9.600e-01` | `9.600e-01` | DIFF (reduced FO with SD parameterization of `sigma`) |
| Case 1 (`t = (0.5, 2)`) | `5` | `1.651e-02` | **`4.359e-09`** | **MATCH (full FO)** |
| Case 1 (`t = (0.5, 2)`) | `6` | `1.651e-02` | **`4.359e-09`** | **MATCH (full FO)** |
| Case 1 (`t = (0.5, 2)`) | `7` | **`7.308e-11`** | `1.651e-02` | **MATCH (reduced FO)** |
| Case 2 (3 groups, `t = 0.25, 1, 2`) | `0` | `1.551e-02` | **`6.201e-09`** | **MATCH (full FO)** |
| Case 2 (3 groups, `t = 0.25, 1, 2`) | `1` | **`1.118e-10`** | `1.551e-02` | **MATCH (reduced FO)** |

## Resolution of §207 (a) CONJECTURE
**CONFIRMED.** In PopED 0.7.0:
- `fim.calc.type = 1` (and `7`) computes the **reduced FO** FIM (`population_fim(..., reduced=True)`), matching §207 (c) and TorchOED to `7.3e-11` (case 1) and `1.1e-10` (case 2).
- `fim.calc.type = 0` (and `5`, `6`) computes the **full FO** FIM (`population_fim(..., reduced=False)`), matching TorchOED to `4.4e-09` (case 1) and `6.2e-09` (case 2).
