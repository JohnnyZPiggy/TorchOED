# P10 `pwr` Oracle Match Report (#1504)

## Versions & Provenance
- **R:** `R version 4.5.2 (2025-10-31)` (`ubuntu-24.04` via `r-oracle.yml`)
- **R `pwr`:** `1.3-0` (CRAN release; `packageVersion("pwr") == "1.3.0"`, pinned as `pwr 1.3-0` in `tools/r_packages.txt`)
- **`r-oracle.yml` run ID:** `48737299862` (source SHA `68fbcdca12a760021f1b8a890e8aec1ba80ea503`)
- **TorchOED rescore:** Python `3.14.6`, PyTorch `2.15.0+cpu`, AMD Ryzen 7 4800H (CPU, float64)

## Match Table
Thresholds: power `|Δ| <= 1e-8` when `n` is given; t-tests with `power` given: TorchOED integer `n == ceil(n_pwr)`; proportions with `power` given: relative `|Δ n| <= 1e-6`. All cases use `sig.level = 0.05`, two-sided.

| Case | R `pwr` call | R value | TorchOED call | TorchOED value | Difference | Verdict |
|---|---|---|---|---|---|---|
| `t_two_power` | `pwr.t.test(n=20, d=0.75)` | `power = 0.637401721301266` | `power_means(d=0.75, n=20, kind='two-sample')` | `power = 0.6374017213008892` | `|Δ power| = 3.768e-13` | **MATCH** |
| `t_two_n` | `pwr.t.test(d=0.3, power=0.8)` | `n = 175.38466661931585` (`ceil = 176`) | `power_means(d=0.3, power=0.8, kind='two-sample')` | `n = 176` | `n - ceil(n_pwr) = 0` | **MATCH** |
| `t_paired_n` | `pwr.t.test(d=0.5, power=0.9, type='paired')` | `n = 43.99548138080754` (`ceil = 44`) | `power_means(d=0.5, power=0.9, kind='paired')` | `n = 44` | `n - ceil(n_pwr) = 0` | **MATCH** |
| `p2_power` | `pwr.2p.test(h=0.3, n=80)` | `power = 0.4751008705726381` | `power_proportions(h=0.3, n=80, kind='two-sample')` | `power = 0.47510087057263806` | `|Δ power| = 5.551e-17` | **MATCH** |
| `p2_es_h_n` | `pwr.2p.test(h=ES.h(0.65, 0.45), power=0.9)` | `h = 0.4048600751769575`, `n = 128.20833129104557` | `power_proportions(h=cohen_h(0.65, 0.45), power=0.9, kind='two-sample')` | `n = 128.20830558767557` | `rel |Δ n| = 2.005e-07`, `|Δ h| = 5.551e-17` | **MATCH** |
| `p1_n` | `pwr.p.test(h=0.2, power=0.8)` | `n = 196.221512550509` | `power_proportions(h=0.2, power=0.8, kind='one-sample')` | `n = 196.22151273315103` | `rel |Δ n| = 9.308e-10` | **MATCH** |

**Overall verdict:** **6/6 MATCH** (P10 exit criterion "the `pwr` examples are matched" met).
