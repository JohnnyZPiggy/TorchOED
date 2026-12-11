# P10 `gsDesign` Oracle Match Report (#1480)

## Versions & Provenance
- **R:** `R version 4.5.2 (2025-10-31)` (`ubuntu-24.04` via `r-oracle.yml`)
- **R `gsDesign`:** `4.0.0` (pinned in `tools/r_packages.txt`)
- **`r-oracle.yml` run ID:** `48694379935` (source SHA `18ef9042ea344135fa05dfe7aea59212bbf30902`)
- **TorchOED rescore:** Python `3.14.6`, PyTorch `2.15.0+cpu`, AMD Ryzen 7 4800H (CPU, float64)

## Spending-Function Conventions (exact match, no tuning)
- `sfLDOF` (`spending="OF"`): $\alpha^*(t) = 2(1 - \Phi(z_{1-\alpha/2}/\sqrt{t}))$
- `sfLDPocock` (`spending="P"`): $\alpha^*(t) = \alpha \log(1 + (e - 1)t)$
- `sfHSD` (`spending="HSD"`): $\alpha^*(t) = \alpha (1 - e^{-\gamma t}) / (1 - e^{-\gamma})$ with $\gamma = \text{sfupar}$ (same sign convention as `gsDesign`)
- All cases use `test.type = 1` (one-sided efficacy), `alpha = 0.025`, `beta = 0.1` (`power = 0.9`), `n.fix = 1`.

## Match Table (threshold: `|Δ bound| <= 1e-6` and `|Δ inflation| <= 1e-6`)

| Case | $k$ | Timing | Spending | `sfupar` | R inflation (`max(n.I)`) | TorchOED inflation | `max |Δ bound|` | `|Δ inflation|` | `max |Δ cum_alpha_H0|` | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) | 3 | (1/3, 2/3, 1) | `sfLDOF` | — | `1.011852482806` | `1.011852759945` | `4.674e-07` | `2.771e-07` | `3.125e-10` | **MATCH** |
| (b) | 3 | (1/3, 2/3, 1) | `sfLDPocock` | — | `1.154219840562` | `1.154220184033` | `6.698e-07` | `3.435e-07` | `1.772e-08` | **MATCH** |
| (c) | 5 | (0.2, 0.4, 0.6, 0.8, 1) | `sfLDOF` | — | `1.023077768669` | `1.023078326088` | `9.287e-07` | `5.574e-07` | `3.153e-09` | **MATCH** |
| (d) | 3 | (0.3, 0.6, 1) | `sfHSD` | `-4` | `1.013101152370` | `1.013101538216` | `1.001e-08` | `3.858e-07` | `8.190e-12` | **MATCH** |
| (e) | 4 | (0.25, 0.5, 0.75, 1) | `sfHSD` | `1` | `1.180111424923` | `1.180111831802` | `2.366e-07` | `4.069e-07` | `5.700e-09` | **MATCH** |

**Overall verdict:** **5/5 MATCH** (P10 exit criterion "the `gsDesign` examples are matched" met).
