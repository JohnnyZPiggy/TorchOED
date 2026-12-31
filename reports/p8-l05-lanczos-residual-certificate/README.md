# P8/L05 — §356(b) Lanczos Residual Certificate on B2 and Reorthogonalised Intersection Fix (#2612)

## Question, inputs and methods
- **Question:** Does the computed-quantity Lanczos residual bracket of §356(b) explain and safely contain the O(1e-10) inverted intervals observed on rank-8 frozen base B2 in #2567/#2579, and does full reorthogonalisation intersected with §356(b) eliminate all inversions at <= 1.25x #2567 matvecs?
- **Gate commit (Part 1):** `docs/P8_GATE.md` appends §355 (SHA-256 `a099e1a51a13d8b894a65ab92c8e79b85e41b3199183e3f2b1fd0439f07e7755`) and §356 (SHA-256 `e07d3cd6f52c75f752851a7273da1ab63bb47165af3b64f48d906c704dae7e1a`) byte-identically.
- **Inputs:** Exact 8 rows (`B1`, `B2`, `L1`, `L2` x `eps in {0.5, 0.1}`) imported via `importlib` from `reports/p8-l05-library-ordering/probe.py` (64 Rademacher probes, seed `33700`, 49 neighbour swaps `r=4`, seeds `100000+10000*f+1000*q+j`).
- **Methods (including A2 amendment):**
  - **(P):** plain non-reorthogonalised adaptive Lanczos (matching the #2579 primary path), recording `omega`, `omega_inf = omega + k * n * 2^-53`, `phi`, `beta`, `||vhat||`, `||Vhat^T vhat||`, `a`, `||That||`, `||log That||`, and both plain and overlap-aware §356(b) brackets using `d = omega / (1 + sqrt(1 - omega))` (both raw `(omega, phi)` and A2-inflated `(omega_inf, phi_inf = phi + 1e-14 * ||That||)`).
  - **(R1) / (R1_inf):** DGKS full reorthogonalisation intersected with the overlap-aware §356(b) bracket using raw `(omega, phi)` (`R1`) and A2-inflated `(omega_inf, phi_inf)` (`R1_inf`). If the intersection is empty, the §356(b) bracket is used alone (`Radau excl`). The pre-registered decision uses `(R1_inf)` per A2.
- **Run metadata:** `probe.py` git SHA `7820fb7d50009e103e5f43668e48679a21d29660`, host `Windows-11-10.0.26300-SP0` (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), Python `3.14.6`, PyTorch `2.15.0+cpu`, mpmath `1.3.0`, wall `453.6408 s`, summed CPU `3506.8438 s`.

## Per-row results

### (P) Plain Lanczos (library path) + §356(b) diagnostics
| Base | eps | Lanczos mv | #2567 mv | Ratio | Diag mv | Comp inv | Pair inv | Comp cv | Pair cv | WF (c/p) | Stalls | Radau excl | w_ratio med | w_ratio max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 9456 | 9456 | 1.000 | 9456 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 5.289e+06 | 4.963e+07 |
| B1 | 0.1 | 10393 | 10393 | 1.000 | 10393 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.984e+07 | 2.331e+08 |
| B2 | 0.5 | 13665 | 13665 | 1.000 | 13665 | 308 | 163 | 0 | 0 | 0/0 | 0 | 0 | 2.825e-02 | 1.596e+09 |
| B2 | 0.1 | 13936 | 13936 | 1.000 | 13936 | 385 | 261 | 0 | 0 | 0/0 | 0 | 0 | 6.299e-02 | 1.314e+10 |
| L1 | 0.5 | 10733 | 10733 | 1.000 | 10733 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 3.097e+05 | 4.146e+05 |
| L1 | 0.1 | 11523 | 11523 | 1.000 | 11523 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.534e+06 | 2.036e+06 |
| L2 | 0.5 | 55500 | 55500 | 1.000 | 55500 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.145e+14 | 1.983e+14 |
| L2 | 0.1 | 59763 | 59763 | 1.000 | 59763 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 5.493e+14 | 8.853e+14 |

### (R1) DGKS reorthogonalisation + §356(b) overlap-aware intersection (raw omega, phi)
| Base | eps | Lanczos mv | #2567 mv | Ratio | Diag mv | Comp inv | Pair inv | Comp cv | Pair cv | WF (c/p) | Stalls | Radau excl | w_ratio med | w_ratio max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 9456 | 9456 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 5.289e+06 | 4.963e+07 |
| B1 | 0.1 | 10393 | 10393 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.984e+07 | 2.331e+08 |
| B2 | 0.5 | 13665 | 13665 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 432 | 1.092e-07 | 1.596e+09 |
| B2 | 0.1 | 13936 | 13936 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 486 | 4.682e-07 | 1.314e+10 |
| L1 | 0.5 | 10733 | 10733 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 3.097e+05 | 4.146e+05 |
| L1 | 0.1 | 11523 | 11523 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.534e+06 | 2.036e+06 |
| L2 | 0.5 | 55500 | 55500 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.145e+14 | 1.983e+14 |
| L2 | 0.1 | 59763 | 59763 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 5.493e+14 | 8.853e+14 |

### (R1_inf) DGKS reorthogonalisation + §356(b) overlap-aware intersection (A2 inflated omega_inf = omega + k*n*2^-53, phi_inf = phi + 1e-14*||That||; decision run)
| Base | eps | Lanczos mv | #2567 mv | Ratio | Diag mv | Comp inv | Pair inv | Comp cv | Pair cv | WF (c/p) | Stalls | Radau excl | w_ratio med | w_ratio max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.5 | 9456 | 9456 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 5.289e+06 | 4.963e+07 |
| B1 | 0.1 | 10393 | 10393 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.984e+07 | 2.331e+08 |
| B2 | 0.5 | 13665 | 13665 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 432 | 4.164e-06 | 1.596e+09 |
| B2 | 0.1 | 13936 | 13936 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 486 | 1.906e-05 | 1.314e+10 |
| L1 | 0.5 | 10733 | 10733 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 3.097e+05 | 4.146e+05 |
| L1 | 0.1 | 11523 | 11523 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.534e+06 | 2.036e+06 |
| L2 | 0.5 | 55500 | 55500 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 1.145e+14 | 1.983e+14 |
| L2 | 0.1 | 59763 | 59763 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 5.493e+14 | 8.853e+14 |

## B2 inverted-component summary in (P)
Total inverted components recorded in `(P)` on B2: `357` (note: `A` contributes 1 record per inverted probe here, whereas per-row `comp_inv` weights `A` by `49` neighbours).

| eps | Count | Applicable (raw/inf) | omega (min / med / max) | beta/Lam (min / med / max) | w_ov (min / med / max) | w_ov_inf (min / med / max) | Contains (ov / ov_inf) |
|---:|---:|---:|---|---|---|---|---|
| 0.5 | 164 | 164/164 | 1.150e-13 / 5.289e-11 / 2.999e-08 | 1.408e-14 / 1.762e-11 / 1.313e-08 | 2.252e-07 / 1.820e-04 / 1.686e-01 | 3.080e-07 / 1.821e-04 / 1.686e-01 | 164/164 / 164/164 |
| 0.1 | 193 | 193/193 | 1.150e-13 / 6.608e-11 / 1.506e-07 | 1.410e-14 / 2.242e-11 / 6.099e-08 | 2.253e-07 / 2.350e-04 / 6.880e-01 | 3.081e-07 / 2.351e-04 / 6.880e-01 | 193/193 / 193/193 |

## Host-dependence note (second-host observation)
B2 inversion counts, B2 `Radau excl` counts, and which inverted component is captured first for O3 are **host-dependent** (they depend on float64 rounding in near-rank-deficient Lanczos trajectories) and say nothing about which host run is "correct".
- **Architect Linux second-host observation** (pre-A2 head `4b8b955b`, x86-64, Python `3.13.18`, PyTorch `2.16.0`, mpmath `1.3.0`; wall `358 s`, CPU `708 s`): `(R1_inf)` had `0` component inversions, `0` pair inversions, and `0` containment violations on all 8 rows, matvec ratio `<= 1.00002`, O1 PASS, O2 PASS (`19200` brackets, `0` violations), B2 `Radau excl` `513` (`eps=0.5`) / `664` (`eps=0.1`) vs Windows `432` / `486`, and captured a different O3 component with `omega_f64 = 7.64e-12` (relative error `6.5e-5`, absolute error `5e-16` vs 50-digit mpmath; Windows captured `omega_f64 = 1.528e-10`).

## Oracles (O1–O3)
- **O1 (`PASS`):** `(P)` with diagnostics off reproduces #2579 `F1_prime` primary matvecs, `comp_inv`, and `pair_inv` exactly on `B1`, `L1`, and `L2`. Host-dependent `B2` no-diag counts: `eps=0.5` -> `matvecs=13665`, `comp_inv=308`, `pair_inv=163`; `eps=0.1` -> `matvecs=13936`, `comp_inv=385`, `pair_inv=261`.
- **O2 (`PASS` — A2 inflated brackets):** `0` containment violations across `6400` `(P)` + `6400` `(R1)` + `6400` `(R1_inf)` = `19200` applicable A2-inflated §356(b) brackets (checked for inflated plain and inflated overlap-aware at tolerance `1e-9 * max(1, |truth|)`).
- **O3 (`PASS` — A2 amended 50-digit `mpmath` enclosure on B2 inverted component, `k=9`, `n=50`):**
  - `omega`: `omega_f64=1.528335e-10`, `omega_inf=1.528835e-10`, `omega_mp=1.528335e-10`, `|omega_f64 - omega_mp|=8.449e-18 <= k*n*2^-53 = 4.996e-14`.
  - `phi`: `phi_f64=7.811791e-12`, `phi_mp=7.170795e-12`, `|phi_f64 - phi_mp|=6.410e-13`, `|phi_f64 - phi_mp| / ||That|| = 3.083e-17 <= 1e-14` (`||That|| = 20793.20`).
  - Inflated enclosure (1e-12 relative slack):
    - `plain`: `lo_ok=True` (`lo_mp - lo_inf = 6.240e-08`), `hi_ok=True` (`hi_inf - hi_mp = 6.240e-08`).
    - `ov`: `lo_ok=True` (`lo_mp - lo_inf = 6.240e-08`), `hi_ok=True` (`hi_inf - hi_mp = 6.240e-08`).

## PROVED / OBSERVED / CONDITIONAL
- **PROVED:** Gate §355 (KKT-margin lower bound on §346 zero-fixes) and §356(a)–(b) (exact and computed-quantity Lanczos residual brackets for `z^T log(X) z`) committed in `docs/P8_GATE.md`.
- **OBSERVED:** On all 8 frozen rows (`B1`, `B2`, `L1`, `L2` x `eps in {0.5, 0.1}`), `(R1)` and `(R1_inf)` achieve `0` component inversions, `0` pair inversions, `0` containment violations, `0` width failures, and `0` cap stalls, with `ratio_to_2567 = 1.000` on every row. On B2, `radau_excl` is `432` (`eps=0.5`) and `486` (`eps=0.1`) for both `(R1)` and `(R1_inf)`, with median width ratio `1.092e-07` / `4.682e-07` (raw) and `4.164e-06` / `1.906e-05` (A2-inflated), confirming that §356(b) easily satisfies the `eta` tolerance whenever the shifted singular-Jacobi Radau branch is excluded. On `B1`, `L1`, `L2`, `radau_excl = 0` (the non-singular Radau bracket governs stopping while §356(b) widths are large due to non-zero `beta` before rank exhaustion).
- **CONDITIONAL:** Float64 §356(b) evaluations are not outward-rounded; cancellation in `omega` and `phi` is absorbed in `(R1_inf)` by the A2 inflations `omega_inf = omega + k*n*2^-53` and `phi_inf = phi + 1e-14*||That||` (with cancellation-free `d = omega / (1 + sqrt(1 - omega))`), verified by O2 and O3 enclosure.

## Decision and next question
- **Decision:** **`FIX-GO`** — `(R1_inf)` has `0` component/pair inversions and `0` containment violations on all 8 rows, Lanczos matvec ratio `1.000 <= 1.25` on every row, and O1–O3 PASS.
- **Next question unlocked:** A scoped `src/` task implementing the reorthogonalised adaptive Lanczos path + overlap-aware §356(b) intersection (with A2-inflated `omega` and `phi`) in `sensor_logdet_bounds(quad_tol=...)`.
