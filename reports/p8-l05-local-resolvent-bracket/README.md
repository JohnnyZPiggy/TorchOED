# P8 / L05 — §361 Local Resolvent Bracket on Plain Lanczos vs Reorthogonalised §356(b) (#2645)

- **Decision (pre-registered):** **`LOCAL-GO`**
- **Measured `probe.py` commit SHA:** `f1d317f64722b60c98acf826b2b0900e82bbd01e`
- **Gate §361 commit (`docs/P8_GATE.md`):** block SHA-256 `91edd62e8da9c1610acb4ce93a01b32796392b58472ced2bebed4eef55d0f931`; whole-file SHA-256 `27fa2381d349c20540422d4f067e81f1987214a32982fc3b946e6f3b5e708cff`.
- **Host:** `Windows-11-10.0.26300-SP0` (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, mpmath `1.3.0`.
- **Runtime:** wall `529.7492 s`, summed CPU `4168.9844 s`.
- **Seeds:** probes `33700`, swaps `100000+10000*f+1000*q+j`, O4 `5`.

> **CONDITIONAL label (§361(e)):** Every float64 §361 bracket reported below is **CONDITIONAL** (no outward rounding; rounding inflation and exact first-column normalisation belong to `[Math]` #2646). Mathematical identities in §361(a)–(d) are **PROVED** in exact arithmetic; empirical timings, matvec ratios, and `(L only)` stopping counts are **OBSERVED**.

## Question

On the 8 rows of #2612 (4 bases `B1, B2, L1, L2` × `eps in {0.5, 0.1}`), does plain Lanczos (no reorthogonalisation) with `Radau ∩ §361(b)` (`L_inter`) eliminate every component/pair inversion and containment violation at `<= 1.05×` the Lanczos matvecs of reorthogonalised `(R1_inf)`? Does stopping on the §361 width alone (`L_only`) stop earlier than Radau-only stopping?

## Inputs & Method

- **Inputs:** Identical bases, neighbours (`N_NEIGHBORS=49` / 4-swap), probes (`N_PROBES=16`, seed `33700`), and dense `eigh` truths imported via `importlib` from `reports/p8-l05-lanczos-residual-certificate/probe.py` (#2612).
- **Method (§361(b), (e) + Amendment A1):** Plain three-term Lanczos storing `V` and `XV = q + v_raw`, `E = V^T V - I` with `E[0, 0] := 0`, and symmetric `log1p` divided difference `I_{jl} = 1/a` if `a == b` else `log1p((b-a)/a)/(b-a)` (no threshold). Variants: `(L_inter)` = `Radau ∩ §361(b)` (falling back to §361 alone and incrementing `radau_excl` when Radau is non-finite or disjoint), `(L_only)` = §361(b) alone, `(Radau)` = plain Radau-only baseline, and `(R1_inf)` = #2612 reorthogonalised reference on this host.

## Main Results (`L_inter` vs `R1_inf` — CONDITIONAL / OBSERVED)

| Base | `eps` | `L_inter` mv | `R1_inf` mv | mv ratio | comp inv / cv | pair inv / cv | `radau_excl` | `L_inter` k med / max | `L_inter` wall (s) | `L_inter` / call (s) | `R1_inf` wall (s) | wall ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 9456 | 9456 | 1.0000 | 0 / 0 | 0 / 0 | 0 | 6.0 / 7 | 2.2865 | 0.0457 | 2.5456 | 0.8982 |
| B1 | 0.1 | 10393 | 10393 | 1.0000 | 0 / 0 | 0 / 0 | 0 | 7.0 / 8 | 2.5358 | 0.0507 | 2.6674 | 0.9507 |
| B2 | 0.5 | 13665 | 13665 | 1.0000 | 0 / 0 | 0 / 0 | 738 | 9.0 / 9 | 3.4127 | 0.0683 | 3.6480 | 0.9355 |
| B2 | 0.1 | 13936 | 13936 | 1.0000 | 0 / 0 | 0 / 0 | 913 | 9.0 / 9 | 3.4585 | 0.0692 | 3.6981 | 0.9352 |
| L1 | 0.5 | 10733 | 10733 | 1.0000 | 0 / 0 | 0 / 0 | 0 | 7.0 / 7 | 5.3530 | 0.1071 | 6.1459 | 0.8710 |
| L1 | 0.1 | 11523 | 11523 | 1.0000 | 0 / 0 | 0 / 0 | 0 | 7.0 / 8 | 5.9119 | 0.1182 | 6.5788 | 0.8986 |
| L2 | 0.5 | 55500 | 55500 | 1.0000 | 0 / 0 | 0 / 0 | 0 | 35.0 / 38 | 46.2844 | 0.9257 | 61.4914 | 0.7527 |
| L2 | 0.1 | 59763 | 59763 | 1.0000 | 0 / 0 | 0 / 0 | 0 | 38.0 / 41 | 55.6532 | 1.1131 | 77.5902 | 0.7173 |

## `(L_only)` vs Radau-only Stopping (OBSERVED)

| Base | `eps` | `L_only` mv | `Radau` mv | `L_only / Radau` | comp inv / cv | `L_only` k med / max | `Radau` k med / max | Earlier than Radau | `L_only` wall (s) | `L_only` / call (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 12030 | 9456 | 1.2722 | 0 / 0 | 8.0 / 9 | 6.0 / 7 | 0 / 1568 | 2.4733 | 0.0495 |
| B1 | 0.1 | 12497 | 10393 | 1.2024 | 0 / 0 | 8.0 / 9 | 7.0 / 8 | 0 / 1568 | 2.6166 | 0.0523 |
| B2 | 0.5 | 14107 | 13665 | 1.0323 | 0 / 0 | 9.0 / 9 | 9.0 / 9 | 0 / 1568 | 2.9154 | 0.0583 |
| B2 | 0.1 | 14110 | 13936 | 1.0125 | 0 / 0 | 9.0 / 9 | 9.0 / 9 | 0 / 1568 | 2.9462 | 0.0589 |
| L1 | 0.5 | 12544 | 10733 | 1.1687 | 0 / 0 | 8.0 / 8 | 7.0 / 7 | 0 / 1568 | 5.9126 | 0.1183 |
| L1 | 0.1 | 13646 | 11523 | 1.1842 | 0 / 0 | 9.0 / 9 | 7.0 / 8 | 0 / 1568 | 6.4419 | 0.1288 |
| L2 | 0.5 | 84407 | 55500 | 1.5208 | 0 / 0 | 54.0 / 57 | 35.0 / 38 | 0 / 1568 | 87.2394 | 1.7448 |
| L2 | 0.1 | 88649 | 59763 | 1.4833 | 0 / 0 | 56.0 / 59 | 38.0 / 41 | 0 / 1568 | 98.9766 | 1.9795 |

## Oracles (PROVED / CONDITIONAL / OBSERVED)

- **O1 (reproduction):** **PASS** — all 8 `(R1_inf)` primary matvec totals match #2612 row by row (`diffs=0`).
- **O2 (50-digit mpmath on captured B2 component, `n=50`, `k=9`):** **PASS** — `tau_mp=64.415057472511`, `lo_diff=3.060e-12`, `hi_diff=3.061e-12` (both `<= tol=6.442e-11`), `width_f64=3.756e-16`, `width_mp=3.755e-16`, `mp_contains_tau=True`.
- **O3 (§361 Q3 witness):** **PASS** — `width=0.000e+00 <= 1e-15`, `centre=0.000e+00`.
- **O3b (A1 divided-difference witness, 80-digit mpmath + float64):** **PASS** — new symmetric `I`: `w_new_mp=2.399999100000e-15`, `rel_err=2.056e-68 <= 1e-40` (nonzero); old directed substitution: `w_old_mp=-2.636e-82` (= 0 to working precision); float64 value (report only): `w_f64=2.402557671343e-15`.
- **O4 (§356(c) rank-8 `n=1000` example, seed 5, `tau=18.321594011935`):** **PASS** — all 5 checkpoints (`k in {9, 10, 12, 20, 40}`) satisfy `width <= 1e-9*|tau| = 1.832e-08` and contain `tau` within `1e-9*|tau|` (strict float64 containment is `False` at width `~1e-29` because float64 centre rounding is `2.13e-14..1.39e-13`, as expected for uninflated float64):

| `k` | `omega` | `width` | `tol = 1e-9*|tau|` | `|centre - tau|` | `contains_tau_tol` | `strict_contains_tau` |
|---:|---:|---:|---:|---:|---|---|
| 9 | 1.825e-13 | 8.108e-30 | 1.832e-08 | 4.619e-14 | True | False |
| 10 | 7.211e-01 | 8.207e-30 | 1.832e-08 | 4.619e-14 | True | False |
| 12 | 1.000e+00 | 1.265e-29 | 1.832e-08 | 2.132e-14 | True | False |
| 20 | 2.000e+00 | 1.266e-29 | 1.832e-08 | 1.386e-13 | True | False |
| 40 | 4.000e+00 | 1.266e-29 | 1.832e-08 | 9.948e-14 | True | False |

## Decision & Next Question

- **Decision:** **`LOCAL-GO`** — `(L_inter)` achieves **0 component inversions, 0 pair inversions, and 0 containment violations** on all 8 rows (`violations_total=0`), at **`1.0000×` `(R1_inf)` Lanczos matvecs** on every row (≤ 1.05× bar) and `0.7173×–0.9507×` `(R1_inf)` wall time, with O1–O4 and O3b all **PASS**. `(L_only)` is also violation-free but needs `1.0125×–1.5208×` Radau matvecs (`0/1568` components stop earlier than Radau on every row).
- **Next question unlocked:** Once `[Math]` #2646 (outward-rounded float64 certification of §361) is independently verified, evaluate a §361 certificate inside `sensor_logdet_bounds` for the plain recurrence as an alternative to `reorth=True` (#2643).
