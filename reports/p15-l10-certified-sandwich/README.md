# P15 / L10 Certified vs Retrospective Solve Counts: `sandwich_front_bound` vs Uniform Weights (#2564)

## Question

With the a-posteriori indicator `gap` of `sandwich_front_bound` (§340(a)/(c) + tangent minorant, #2551) on the 77 open F2/F4 $(n, \text{instance})$ pairs from #2544, how many scalarised solves $Q$ does each weight rule (**S** `sandwich_front_bound`, **U** uniform `linspace(0, 1, Q)`) need until `gap` $\le \tau \in \{10^{-3}, 10^{-4}, 10^{-6}\}$ (censored at $Q = 321$), and what is the certification overhead $Q^{\text{cert}} - Q^{\text{retro}}$ relative to the retrospective counts of #2544?

## Inputs and provenance

- **Script:** `reports/p15-l10-certified-sandwich/probe.py` (measured at git SHA `07550a11d5a30170b3892d9be0bf707f34488ff3` on a clean tree, 187 lines $\le 200$).
- **Instances:** 77 open F2/F4 pairs (`seeds`: F2 `7100..7149`, F4 `7200..7249`), importing `enum_nrun`, `nondominated_front` from `reports/p15-l10-local-exchange/probe.py` and `extreme_envelope` from `reports/p15-l10-sandwich-weights/probe.py`, with exact integer oracle `(h^int(t), z)` using the #2544 tie rule.
- **Retrospective source:** $Q_S^{\text{retro}}(\tau)$ and $Q_U^{\text{retro}}(\tau)$ read per instance from `reports/p15-l10-sandwich-weights/results.json`.
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, torch `2.15.0+cpu`.
- **Runtime:** wall `13.8197 s`, summed CPU `105.1094 s`.
- **Scope:** `reports/p15-l10-certified-sandwich/` only; `src/`, `tests/`, and `docs/` equal `main`.

## Certified solve counts, ratios, and certification overhead (censored at $Q = 321$)

| Slice | $N$ | med $V$ | $\tau$ | med $Q_U^{\text{cert}}$ | med $Q_S^{\text{cert}}$ | med $Q_U^{\text{retro}}$ | med $Q_S^{\text{retro}}$ | med $Q_U^{\text{cert}}/Q_S^{\text{cert}}$ | min $Q_U^{\text{cert}}/Q_S^{\text{cert}}$ | med $(Q_S^{\text{cert}}-Q_S^{\text{retro}})$ | med $(Q_U^{\text{cert}}-Q_U^{\text{retro}})$ | frac (`gap=0` & $2V-1$) | frac ($2V-1$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined | 77 | 3.0 | 0.001 | 14.0 | 3.0 | 7.0 | 3.0 | 3.400 | 1.000 | 1.0 | 6.0 | 0.416 (32/77) | 0.909 |
| Combined | 77 | 3.0 | 0.0001 | 58.0 | 4.0 | 19.0 | 4.0 | 13.000 | 1.000 | 0.0 | 29.0 | 0.455 (35/77) | 0.974 |
| Combined | 77 | 3.0 | 1e-06 | 321.0 | 5.0 | 200.0 | 4.0 | 64.200 | 1.000 | 0.0 | 64.0 | 0.455 (35/77) | 0.987 |
| F2_n4 | 12 | 2.0 | 0.001 | 12.0 | 3.0 | 7.5 | 3.0 | 2.667 | 2.250 | 0.0 | 4.5 | 0.500 (6/12) | 0.917 |
| F2_n4 | 12 | 2.0 | 0.0001 | 64.5 | 3.0 | 20.5 | 3.0 | 15.300 | 6.667 | 0.0 | 31.0 | 0.500 (6/12) | 1.000 |
| F2_n4 | 12 | 2.0 | 1e-06 | 321.0 | 3.0 | 238.0 | 3.0 | 95.833 | 14.000 | 0.0 | 23.5 | 0.500 (6/12) | 1.000 |
| F2_n6 | 23 | 3.0 | 0.001 | 17.0 | 5.0 | 8.0 | 4.0 | 4.143 | 2.000 | 1.0 | 11.0 | 0.391 (9/23) | 0.957 |
| F2_n6 | 23 | 3.0 | 0.0001 | 57.0 | 5.0 | 20.0 | 4.0 | 13.000 | 7.400 | 1.0 | 32.0 | 0.435 (10/23) | 1.000 |
| F2_n6 | 23 | 3.0 | 1e-06 | 321.0 | 5.0 | 180.0 | 4.0 | 64.200 | 21.667 | 1.0 | 115.0 | 0.435 (10/23) | 1.000 |
| F4_n5 | 21 | 2.0 | 0.001 | 14.0 | 3.0 | 7.0 | 3.0 | 3.333 | 1.000 | 0.0 | 5.0 | 0.429 (9/21) | 0.810 |
| F4_n5 | 21 | 2.0 | 0.0001 | 41.0 | 3.0 | 17.0 | 3.0 | 12.333 | 1.000 | 0.0 | 26.0 | 0.476 (10/21) | 0.905 |
| F4_n5 | 21 | 2.0 | 1e-06 | 321.0 | 3.0 | 200.0 | 3.0 | 64.200 | 1.000 | 0.0 | 6.0 | 0.476 (10/21) | 0.952 |
| F4_n7 | 21 | 3.0 | 0.001 | 14.0 | 5.0 | 7.0 | 4.0 | 3.333 | 1.000 | 1.0 | 5.0 | 0.381 (8/21) | 0.952 |
| F4_n7 | 21 | 3.0 | 0.0001 | 80.0 | 5.0 | 19.0 | 4.0 | 12.000 | 2.333 | 0.0 | 24.0 | 0.429 (9/21) | 1.000 |
| F4_n7 | 21 | 3.0 | 1e-06 | 321.0 | 5.0 | 210.0 | 4.0 | 64.200 | 35.667 | 0.0 | 97.0 | 0.429 (9/21) | 1.000 |

*Note on exact zero vs float64 roundoff:* `frac (gap=0 & 2V-1)` counts literal `gap == 0.0` (exact floating-point zero). At $Q_S^{\text{cert}} = 2V - 1$, every remaining instance has float64 roundoff `gap` $\le 2.220e-16$ (`70/77` at $\tau = 10^{-3}$, `75/77` at $\tau = 10^{-4}$, `76/77` at $\tau = 10^{-6}$ with `gap <= 1e-15` and $Q_S^{\text{cert}} = 2V - 1$). These exact-zero fractions are host-dependent (for example, the Architect's Linux re-run gives `7/12` on `F2_n4` vs `6/12` on Windows, and `6/21` or `7/21` on `F4_n7` vs `8/21` or `9/21` on Windows); the `gap <= 2.22e-16` fractions are the robust statistic.

## Oracles

- **O1 (probe `E_ab` equals `sandwich_front_bound` `gap` on all 77 × 3):** `PASS` (`max_err = 0.00e+00 <= 1e-12`).
- **O2 (validity on real data, `gap >= disc - 1e-12` at all 77 × 3 × 2 stops):** `PASS` (`max(disc - gap) = 0.00e+00 <= 1e-12`).
- **O3 ($Q_S^{\text{retro}}$, $Q_U^{\text{retro}}$ medians match #2544):** `PASS` (Combined $\tau = 10^{-4}$: `4.0` and `19.0`; all three $\tau$ match `reports/p15-l10-sandwich-weights/results.json`).

## Decision and next question

- **Decision:** **CERTIFIED-GO** — (a) Combined median $Q_U^{\text{cert}}(10^{-4}) / Q_S^{\text{cert}}(10^{-4}) = 13.000 \ge 2.0$ (`True`) and (b) Combined median certification overhead $Q_S^{\text{cert}}(10^{-4}) - Q_S^{\text{retro}}(10^{-4}) = 0.0 \le 2.0$ solves (`True`), with O1–O3 PASS.
- **Interpretation:** Certification increases uniform solve counts substantially (Combined median $19.0 \to 58.0$ at $\tau = 10^{-4}$, overhead `+29.0`; censored at `321.0` for $\tau = 10^{-6}$), while `sandwich_front_bound` incurs `0.0` median overhead at $\tau = 10^{-4}$ (`4.0` vs `4.0`) and `1.0` at $\tau = 10^{-3}$, widening the certified median speedup to `13.000x` at $\tau = 10^{-4}$ (min `1.000x`).
- **Next question:** With the library sandwich rule delivering certified solve-count savings at zero median certification overhead, the remaining looseness is the hull-edge term $\delta^* - \delta_{\text{true}}$, awaiting integer-aware $\varepsilon$-constraint / branching bounds ([Math] #2538).
