# P13/L08 — Mixing Gain and Pairwise-Surrogate Gap Scaling in D and K (#2631 + A1)

## Question
How do the common-prior mixing gain `g` and pairwise-surrogate gap `s = (H* - G*)/H*` scale with the number of designs `D in {2, 3, 4, 5}` and states `K in {3, 4}` using the library `mixed_regret_design` (§353 cutting plane), and does the cutting-plane bracket close within `max_iter = 50` at larger `D`?

## Inputs & Method
- **Generator:** `rand_instance` and `rand_lik` imported via `importlib` from `reports/p13-l08-multistate-rankings/probe.py`; extra designs `d = 3..D` generated as `P_d = rand_lik(rng, K, rng.choice((1, 2, 3)))`, `c_d = rng.randint(0, 10) / 100`, `utility = -L`.
- **Seeds & budget fallback:** `seed = 37000 + 1000*K + 100*D + i`. For `K = 3`, `20` instances (`i = 0..19`, `60` pairs/cell). Per the authorized budget fallback in Issue #2631 (the 20-instance `K = 4` run exceeded 25 min wall time on AMD Ryzen 7 4800H), `K = 4` cells use `10` instances (`i = 0..9`, `30` pairs/cell), and the decision flags read on those. Held-out H71–H74 are untouched.
- **Library call:** `mixed_regret_design(p, [P_1..P_D], -L, radius=eps, cost=c, tol=1e-10, max_iter=50)` in float64 for `eps in {0.2, 0.5, 1.0}`, parallelised across `8` CPU worker processes with `torch.set_num_threads(1)` per worker.
- **Surrogate `H*`:** `min_{xi in Delta_D} max_e sum_d xi_d W[d, e]` computed from the returned `pairwise` matrix `W` via `scipy.optimize.linprog` (HiGHS, dev oracle).
- **O2 reconciliation:** copies the 5-line 3-design instance generation loop from `reports/p13-l08-mixed-regret/probe.py::run_suite(..., three_design=True)` on seeds `36000..36049` and 11 radii `j/10` (`550` pairs).
- **Point-estimate disclaimer (A1 §3):** `g = 1 - U / P_est` and `s = 1 - U / H_est` are **point estimates**, not certified lower bounds, because `P_est` and `H_est` are numerical estimates (no independent outward-rounded `P_-`, `P_+`, `H_-`, `H_+` bounds are computed here).

## Elementary Gain Ceiling (PROVED; elementary; no literature-novelty claim — A1 §1)
- **Definitions:** Let `p_d = sup_pi r_d(pi)` where `r_d(pi) = f_d(pi) - min_e f_e(pi) >= 0`, and let `P = min_d p_d`.
- **Derivation:** If `P > 0`, then for any mixture `xi in Delta_D` and any design `d`, `G(xi) = sup_pi (sum_j xi_j r_j(pi)) >= sup_pi (xi_d r_d(pi)) = xi_d p_d` (since `r_j >= 0` for all `j`). Therefore `xi_d <= G(xi) / p_d`; summing over `d = 1..D` gives `1 <= G(xi) sum_d (1/p_d)`, so `G* >= B := 1 / sum_d (1/p_d)`. Consequently the relative mixing gain satisfies:
  `g* = 1 - G*/P <= 1 - B/P <= 1 - 1/D` (using `p_d >= P => sum_d (1/p_d) <= D/P => B >= P/D`).
- **Sharp witness:** Take `K = 2D` states partitioned into `D` disjoint pairs, 0–1 loss, the full simplex (`eps = 1`), and design `d` confusing exactly pair `d` (revealing all other states perfectly) with zero costs. Each pure design has `p_d = 1/2` (`P = 1/2`), while the uniform mixture `xi = (1/D, ..., 1/D)` achieves `G* = 1/(2D)`, giving exact relative gain `1 - (1/(2D))/(1/2) = 1 - 1/D`.

## Per-Cell Results (OBSERVED; scores are point estimates; ceiling is CONDITIONAL)
Note: seeds differ by `D` (`37000 + 1000*K + 100*D + i`), so `MIXING-GROWS/FLAT` compares independently sampled populations and does **not** establish monotonicity on nested design menus.

| Cell | Pairs | Elig | Open | Closed | g>=0.05 (est) | g med | g max | s>=0.05 (est) | s med | s max | Ceil med | Ceil max | Ceil<0.05 | Iters med/max | Max gap | Wall med/max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K3_D2 | 60 | 43 | 0 | 1.0000 | 33 (0.7674) | 0.1401 | 0.4931 | 0 (0.0000) | -0.0000 | 0.0000 | 0.1401 | 0.4931 | 10 | 3.0/50 | 1.37e-10 | 1.270/26.743 |
| K3_D3 | 60 | 52 | 0 | 1.0000 | 39 (0.7500) | 0.2454 | 0.4967 | 9 (0.1731) | -0.0000 | 0.3471 | 0.3771 | 0.6371 | 7 | 4.0/50 | 1.56e-10 | 2.424/45.235 |
| K3_D4 | 60 | 52 | 0 | 1.0000 | 51 (0.9808) | 0.2640 | 0.4699 | 5 (0.0962) | -0.0000 | 0.0604 | 0.4355 | 0.7060 | 0 | 4.0/50 | 1.62e-10 | 3.803/36.975 |
| K3_D5 | 60 | 57 | 0 | 1.0000 | 54 (0.9474) | 0.3465 | 0.4670 | 14 (0.2456) | -0.0000 | 0.2238 | 0.6648 | 0.7658 | 1 | 4.0/50 | 1.61e-10 | 7.152/58.926 |
| K4_D2 | 30 | 20 | 0 | 1.0000 | 18 (0.9000) | 0.2971 | 0.4595 | 0 (0.0000) | -0.0000 | 0.0000 | 0.2971 | 0.4595 | 2 | 3.0/50 | 1.33e-10 | 3.249/39.839 |
| K4_D3 | 30 | 28 | 0 | 1.0000 | 21 (0.7500) | 0.2197 | 0.4877 | 1 (0.0357) | -0.0000 | 0.0591 | 0.3699 | 0.6356 | 5 | 4.0/50 | 1.13e-10 | 5.769/37.291 |
| K4_D4 | 30 | 21 | 0 | 1.0000 | 21 (1.0000) | 0.3063 | 0.4443 | 1 (0.0476) | -0.0000 | 0.0530 | 0.5595 | 0.7217 | 0 | 4.0/50 | 1.38e-10 | 6.193/54.499 |
| K4_D5 | 30 | 29 | 0 | 1.0000 | 28 (0.9655) | 0.4012 | 0.4896 | 7 (0.2414) | -0.0000 | 0.2767 | 0.6898 | 0.7662 | 0 | 4.0/50 | 1.38e-10 | 16.021/142.446 |
| **Overall** | 360 | 302 | 0 | 1.0000 | 265 (0.8775) | 0.2796 | 0.4967 | 37 (0.1225) | -0.0000 | 0.3471 | 0.4570 | 0.7662 | 25 | 4.0/50 | 1.62e-10 | 3.817/142.446 |

### A1 Per-Row Ceiling & Low-P Checks (OBSERVED / CONDITIONAL)
- Conditional ceiling `1 - B/P` computed from numerical `p_d = max_e W[d, e]` (CONDITIONAL: not outward-rounded).
- Rows with point gain `g` exceeding conditional ceiling by `> 1e-8`: **`0`**.
- Eligible rows with `P_est < 1e-6`: **`0`**.

## Oracles (O1–O3)
- **O1 (two-design closed form, `D = 2` cells):** **PASS** — `n = 90` pairs, max abs deviation `|U - ab/(a+b)| = 1.370e-10 <= 1e-8`.
- **O2 (#2604 3-design reconciliation, seeds `36000..36049`, 11 radii):** **PASS** — `n = 550` pairs, max abs `pairwise` deviation vs #2604 `W_matrices` = `1.502e-10 <= 1e-8`; pairs with `H* - upper > 1e-9`: **`27`** (matches #2604's `27` exactly).
- **O3 (soundness spot-check on 20 pairs of `K = 3, D = 3` on 1/200 simplex grid):** **PASS** — `n = 20` pairs, `min(U - G_grid) = 2.635e-11`, `max(U - G_grid) = 3.393e-03` (all within `[0, 2e-2]`).

## Decision Flags (Conditional Descriptive — A1 §4)
- **Bracket:** **`BRACKET-CLOSES`** — `100.0%` (`360/360`) of pairs across all 8 cells closed to `U - L <= 1e-8` within `50` iterations (`0` open brackets in every cell; `max_open_gap = 1.62e-10`, `iters_max = 50`).
- **Mixing (conditional descriptive):** **`MIXING-FLAT`** — eligible material fraction (`g >= 0.05`, point estimate) from `D = 2` to `D = 5`:
  - `K = 3`: `0.7674` (`33/43`, `0` open) -> `0.9474` (`54/57`, `0` open), delta `+0.1799`.
  - `K = 4` (10-instance fallback): `0.9000` (`18/20`, `0` open) -> `0.9655` (`28/29`, `0` open), delta `+0.0655`.
  - Does not meet `+0.10` for both `K` (`0` open brackets, `0` ceiling excesses => resolved).
- **Surrogate (conditional descriptive):** **`SURROGATE-MATTERS`** — `D >= 4` eligible pairs with `s >= 0.05` (point estimate): `K3_D4`: `5/52` (`0.0962`), `K3_D5`: `14/57` (`0.2456`), `K4_D4`: `1/21` (`0.0476`), `K4_D5`: `7/29` (`0.2414`). Exceeds the `>= 10%` bar on `D >= 4` (`0` open brackets, `0` ceiling excesses => resolved).

## Epistemic Labels
- **PROVED:** Elementary gain ceiling `g* <= 1 - B/P <= 1 - 1/D` and sharp `K = 2D` witness (elementary; no literature-novelty claim).
- **OBSERVED:** All per-cell counts, point estimates (`g`, `s`), iteration counts, runtimes, and O1–O3 oracle outcomes on the specified seeds on this host.
- **CONDITIONAL:** `mixed_regret_design` runs in float64 without outward rounding; `p_d`, `P_est`, `H_est`, and per-row ceilings `1 - B/P` are numerical estimates; decision flags are conditional descriptive on the sampled populations (and `K = 4` uses the authorized 10-instance fallback). Per A1 §5, stop after this comparison (no new theory task follows from an apparent trend alone).

## Provenance
- `probe.py` commit SHA (clean tree): `24c56746f346e4307fcb923ce0040819a3bbb618`
- Host: `Windows-11-10.0.26300-SP0` · `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (`8` workers)
- Python `3.14.6` · PyTorch `2.15.0+cpu` · SciPy `1.18.1`
- Seeds: `37000 + 1000*K + 100*D + i (K=3: i=0..19; K=4: i=0..9 budget fallback)`; O2 `36000..36049`
- Runtime: wall `937.6408 s`, summed CPU `4641.25 s`
