# Phase S RQ2 / P16: K = 3 Skewed-Prior Regret Sweep (#2102)

- **CPU:** AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (1 thread)
- **OS:** Windows-11-10.0.26300-SP0
- **Python / PyTorch:** 3.14.6 / 2.15.0+cpu
- **Library SHA (PR #2080 head):** `327088d269f62428570adbe5f94ef9ea09b8acb6`
- **Families:** 40 · **R:** 20000 · **Wall time:** 19.63 s

## Regret and §296 Certificates by Prior `p` (prior = `(1 - 2p, p, p)`)

| `p` | Cells | min `r̂` ± SE | 1% q | median `r̂` | frac `r̂ < 0.99` | median `cert / r̂` | `guarantee` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0001 | 120 | 0.452150 ± 0.020822 | 0.586831 | 1.000000 | 0.3333 | 0.2665 | 0.060283 |
| 0.001 | 120 | 0.536091 ± 0.016229 | 0.678554 | 1.000000 | 0.2583 | 0.3259 | 0.081862 |
| 0.01 | 120 | 0.689530 ± 0.011006 | 0.763213 | 1.000000 | 0.2167 | 0.4433 | 0.123231 |
| 0.1 | 120 | 0.853254 ± 0.007753 | 0.880485 | 1.000000 | 0.1417 | 0.6222 | 0.219379 |
| 1/3 | 120 | 0.902764 ± 0.003736 | 0.918744 | 1.000000 | 0.0667 | 0.7350 | 0.326160 |

## Worst Cell

- **Family:** 10 (`T=3`, `d=1`), `N=1`, `p=0.0001`
- **Allocations:** `n_L = [1, 0, 0]`, `n̂* = [0, 1, 0]`
- **Regret ratio:** `r̂ = 0.452150 ± 0.020822` (`ratio_certificate = 0.087182`, `guarantee = 0.060283`)
- **Diagonal `λ` (candidates 1, 2):** `[[[3.0717887729000357], [9.111172857160756], [0.03801787791497407]], [[0.004603394732174839], [23.68339723046379], [20.894731993638217]]]`

## Predictions

- **P1** (§296 (b), `r̂ ≥ guarantee - 3 SE` everywhere): **HIT**
- **P2** (§296 (c), `ratio_certificate ≤ r̂ + 3 SE` everywhere): **HIT**
- **P3** (§267 (a)/§296 (a), `lower - 3 SE ≤ Î(n_L) ≤ upper + 3 SE` everywhere): **HIT**
- **P4** (`min r̂ ≥ 0.9` at `p = 1/3`; observed `0.902764`): **HIT**
- **P5** (`min r̂ < 0.5` at `p ≤ 1e-3`; observed `0.452150`): **HIT**

## Summary

Across all 600 K = 3 cells, the proved §296/§267 bounds P1–P3 are HIT/HIT/HIT. At uniform prior p = 1/3, min r̂ = 0.9028 (P4: HIT), whereas under skewed priors p ≤ 1e-3, min r̂ drops to 0.4521 (P5: HIT). The worst cell occurs at family 10 (T=3, d=1, N=1, p=0.0001) with r̂ = 0.4521 ± 0.0208.
