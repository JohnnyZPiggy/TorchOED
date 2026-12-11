# P10 `gsDesign` Futility (`test.type = 3/4`) Oracle Match Report (#1559)

## Versions & Provenance
- **R:** `R version 4.5.2 (2025-10-31)` (`ubuntu-24.04` via `r-oracle.yml`)
- **R `gsDesign`:** `4.0.0` (pinned in `tools/r_packages.txt`)
- **`r-oracle.yml` run ID:** `48744501833` (source SHA `af97757531941e953c7d470ec9ebf49461c42147`)
- **TorchOED rescore:** Python `3.14.6`, PyTorch `2.15.0+cpu`, AMD Ryzen 7 4800H (CPU, float64)
- **Artifacts:** `results.json` and `runtime.json` are verbatim copies of artifact `r-oracle-48744501833`.

## Spending-Function Conventions
- `sfLDOF` = TorchOED `"OF"`: $\alpha^*(t) = 2(1 - \Phi(z_{1-\alpha/2}/\sqrt{t}))$
- `sfLDPocock` = TorchOED `"P"`: $\alpha^*(t) = \alpha \log(1 + (e - 1)t)$
- `sfHSD` = TorchOED `"HSD"`: $\alpha^*(t) = \alpha (1 - e^{-\gamma t}) / (1 - e^{-\gamma})$ with $\gamma = \text{sfupar}/\text{sflpar}$ (identical sign convention)
- All cases use `alpha = 0.025`, `beta = 0.1`, `n.fix = 1`; `test.type = 4` maps to `binding = False`, `test.type = 3` maps to `binding = True`.

## Match Table (threshold: all `|Δ| <= 1e-6`)

| Case | $k$ | `test.type` | Timing | `sfu` / `sfl` | R inflation (`max(n.I)`) | TorchOED inflation | `max |Δ upper|` | `max |Δ lower|` | `|Δ inflation|` | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) | 3 | 4 (non-binding) | (1/3, 2/3, 1) | `sfLDOF` / `sfHSD(-2)` | `1.066513601720` | `1.066513480613` | `4.674e-07` | `1.567e-07` | `1.211e-07` | **MATCH** |
| (b) | 3 | 3 (binding) | (1/3, 2/3, 1) | `sfLDOF` / `sfHSD(-2)` | `1.045377599859` | `1.045387999340` | `1.734e-05` | `1.734e-05` | `1.040e-05` | **MISMATCH** (see note) |
| (c) | 4 | 4 (non-binding) | (0.25, 0.5, 0.75, 1) | `sfHSD(-4)` / `sfHSD(-2)` | `1.088167943711` | `1.088168029744` | `3.578e-07` | `3.578e-07` | `8.603e-08` | **MATCH** |
| (d) | 5 | 4 (non-binding) | (0.2, 0.4, 0.6, 0.8, 1) | `sfLDPocock` / `sfHSD(1)` | `1.447566845814` | `1.447566546606` | `1.698e-07` | `5.214e-07` | `2.992e-07` | **MATCH** |

### Note on Case (b) (`test.type = 3`, binding)
Reported as-is (`MISMATCH` at the `1e-6` threshold against `gsDesign` 4.0.0 defaults `r = 18, tol = 1e-6`). Against the independent §223 (d) Architect verifier oracle (4001-point Simpson + `brentq` to `1e-14`, stable to `<= 1.7e-11`: `inflation = 1.045387999340`, `c = (3.710302873262, 2.511094633240, 1.958069609196)`, `f = (-0.261012299588, 0.909459249041, 1.958069609196)`), TorchOED agrees to `max |Δ| = 5.246e-13`, while `gsDesign` default `r = 18` differs from both by `1.734e-05` on `c[2] = f[2]` and `1.040e-05` on inflation.

**Overall verdict:** **3/4 MATCH** against `gsDesign` default (`r = 18`); Case (b) agrees with the §223 (d) 4001-point Simpson/brentq oracle to `5.246e-13`.
