# P13 / L08 — Exact §342(c) Switch Radii and Disagreement Measure vs #2522 Grid (#2546)

## Question
On the frozen 150 `K = 3` instances of `reports/p13-l08-multistate-rankings/` (`#2522`), how many strict sign reversals of `M = V_d - V_e` and how much of the disagreement set `{M < 0 < W}` does the 51-point grid `j/50` (`j = 0..50`) miss, and does the matched continuous measure change the `#2522` top-bin headline (`360/900 = 40.0%`) by more than 1 percentage point?

## Inputs and Rational Lift (A2)
- **Cohort:** 150 `K = 3` instances, seeds `34400..34549`, replayed from the exact integer RNG draws of `rand_instance` / `rand_lik` (`reports/p13-l08-multistate-rankings/probe.py`) as exact `Fraction` values (`p_k = c_k / sum(c)`, likelihood rows `r_y / sum(r)`, integer losses, costs `c/100`).
- **Distinction from historical rounded float coefficients:** Every rational datum satisfies `float(rational) == original_float` (`verified_all = true`, 150/150 instances, exact unit sums and nonnegativity). By contrast, lifting the historical rounded float64 arrays via `Fraction(float)` gives **85/150** non-unit dyadic priors (**54** below 1, **31** above 1) and **310/900** non-unit dyadic likelihood rows; for seed `34402`, `1 - sum(Fraction(p_k)) = 1/18014398509481984` (`2^-54`).
- **Dominated risk-vector pruning:** Dropped **892** coordinatewise-dominated/duplicate risk vectors for `d` and **867** for `e` across the 150 instances (preserving `B_d` and `B_e` identically on the simplex).

## Math Used
- `docs/P13_GATE.md` **§342 (a)–(c)** (piecewise-affine `V_d`, `V_e`, `M`, `W`, exact rational basis enumeration and event sweep on `[0, R_i]` with `R_i = max_k(1 - p_k)`).
- `docs/P13_GATE.md` **§344 (d)** (supplementary `K >= 3` sufficient condition `C < min_Δ(B_e - B_d)` or `C > max_Δ(B_e - B_d)` certifying `sign(M) = sign(W)` at every radius).

## Method
1. Exact integer-scaled `Fraction` implementation of §342(c) (`probe.py`, 199 lines, committed at `0aec5e5be83882532ebc6d4870eb6543bc19f012`) computing exact piecewise-affine `V_d`, `V_e`, `M = V_d - V_e`, and `W = max_j W_j` on `[0, R_i]`, extended by constants on `[R_i, 1]`.
2. Evaluated all 51 original labels `j/50` (`j = 0..50`, `7,650` instance-radius pairs) with the matched `#2522` strict threshold (`M < -1e-9` and `W > 1e-9`), comparing the frozen `#2522` float LP signs against the exact rational-lift signs.
3. Computed exact continuous disagreement measure per bin `[b/10, (b+1)/10]` (length `1/10`, including saturated tails) and overall `[0, 1]`, both at the matched threshold (`±1e-9`) and at the strict zero threshold (`M < 0 < W`).
4. Computed the A3 supplementary §344(d) certification count from exact simplex extrema at `ε = R_i`.

## Results

### Strict Sign Reversals of `M` (150 instances)
| Reversals per instance | Exact count (instances) | 51-point grid count (instances) |
|---:|---:|---:|
| 0 | 107 | 107 |
| 1 | 37 | 37 |
| 2 | 4 | 4 |
| 3 | 2 | 2 |
| **Total reversals** | **51** | **51** |

- **Missed strict reversals:** `0 / 51` (`0.00%`, threshold `<= 1%`).

### Float LP vs Rational-Lift Sign Discrepancies (7,650 grid pairs, `±1e-9` threshold)
- Adjacent to tolerance boundary: **0**
- Genuine mismatches: **0**

### Disagreement Fraction per Bin and Overall
| Bin | `#2522` Float LP Grid | Rational-Lift Grid (`±1e-9`) | Matched Continuous (`±1e-9`) | Zero-Threshold Continuous (`M < 0 < W`) |
|---|---:|---:|---:|---:|
| `[0.0,0.1]` | 47/750 (6.27%) | 47/750 (6.27%) | 7.92% | 7.92% |
| `[0.1,0.2]` | 161/750 (21.47%) | 161/750 (21.47%) | 22.34% | 22.34% |
| `[0.2,0.3]` | 216/750 (28.80%) | 216/750 (28.80%) | 29.38% | 29.38% |
| `[0.3,0.4]` | 268/750 (35.73%) | 268/750 (35.73%) | 36.40% | 36.40% |
| `[0.4,0.5]` | 298/750 (39.73%) | 298/750 (39.73%) | 39.82% | 39.82% |
| `[0.5,0.6]` | 300/750 (40.00%) | 300/750 (40.00%) | 40.00% | 40.00% |
| `[0.6,0.7]` | 300/750 (40.00%) | 300/750 (40.00%) | 40.00% | 40.00% |
| `[0.7,0.8]` | 300/750 (40.00%) | 300/750 (40.00%) | 40.00% | 40.00% |
| `[0.8,0.9]` | 300/750 (40.00%) | 300/750 (40.00%) | 40.00% | 40.00% |
| `[0.9,1.0]` | 360/900 (40.00%) | 360/900 (40.00%) | 40.00% | 40.00% |
| **Overall** | **33.33%** | **33.33%** | **33.59%** | **33.59%** |

### Supplementary §344(d) Column (A3)
- `(instance, radius)` pairs certified `sign(M) = sign(W)` by §344(d) (`C < min_Δ(B_e - B_d)` or `C > max_Δ(B_e - B_d)`): **2,244 / 7,650** (44/150 instances, 29.33%).

## Oracles
- **O1 (§342(d) exact example):** **PASS** (`V_d = 1/4`, `V_e = 1/2`, `W(r) = r - 1/4` on `[0, 1/2]`, disagreement set `(1/4, 1/2]`, exact measure `1/4`).
- **O2 (LP agreement vs HiGHS):** **PASS** (20 instances × 25 random rational radii; max relative error `6.66e-16 <= 1e-9`).
- **O3 (structure):** **PASS** (every `V_d`, `V_e` piece has nonnegative, nonincreasing slopes; `W >= M` at every breakpoint; `M(0) == W(0)`; piece and reversal counts within §342(a) bounds).

## PROVED / OBSERVED
- **PROVED (§342 (a)–(c), §344 (d)):** `V_d`, `V_e`, `M`, `W` are continuous and piecewise affine on `[0, R]` with exact rational breakpoints for rational data; `sign(M) = sign(W)` at every radius whenever `C < min_Δ(B_e - B_d)` or `C > max_Δ(B_e - B_d)`.
- **OBSERVED (150 `K = 3` instances, `0aec5e5be83882532ebc6d4870eb6543bc19f012`, Windows-11 AMD64, Python 3.14.6, torch 2.15.0+cpu, SciPy 1.18.1, wall 313.8 s / CPU 312.547 s):** the 51-point grid misses `0/51` (`0.00%`) strict reversals of `M`, has `0` sign discrepancies against the exact rational lift across all `7,650` grid pairs, and matches the exact continuous top-bin disagreement measure (`40.00%` vs `40.00%`, difference `0.00 pp`).

## Decision
**GRID-ADEQUATE** (`0.00% <= 1%` missed strict reversals and `|40.00% - 40.00%| = 0.00 pp <= 1 pp` on the matched top-bin estimand).

## Next Question
Tighter, sharper piece-count bounds using Bayes-risk region adjacency (`[Math]` follow-up).
