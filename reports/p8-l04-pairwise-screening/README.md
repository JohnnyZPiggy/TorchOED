# P8 / L04 Joint Pairwise Gap-Safe Screening (§346) on S2 and S3 (#2569)

## Question

§341 per-column gap-safe screening fixed **0/300** columns on S3 at every iterate down to $\bar{G} \approx 9.8 \times 10^{-7}$ (#2553, `cfed86bd`, GAP-SAFE NO-GO). Does the joint pairwise rule §346 fix a useful number of S3 columns ($\ge 30$, i.e. 10%) using (A) exact Gram data at the iterate or (B) interval Gram data from the CG iterate that the §341 certificate already computes?

## Inputs and provenance

- **Script:** `reports/p8-l04-pairwise-screening/probe.py` (190 lines $\le 200$; measured at git SHA `547dfd363033663fbc4c948bb58e306fc7f1dc19` on a clean tree).
- **Gate commit:** §346 appended byte-identically to `docs/P8_GATE.md` (block SHA-256 `a79a216df7c45cee6f16efafe7f06ed4212c3c12632f9e2c1a318e73c8bb8408`, file SHA-256 `58aa7e9aad02aa9d06aa7dd4e110999dd637d9da63c4438c388bab0f22bdec69`).
- **Instances:** S2 (`seed=4041`, $n=8, m=12, k=3, \sigma=1/\sqrt{2}$) and S3 (`seed=4042`, $n=200, m=300, k=10, \sigma=10^-2$), importing `ITER_TOLS`, `CG_TOLS`, `dense_eval`, `screen_341` from `reports/p8-l04-gap-safe-screening/probe.py`. CG gap matches `sensor_gap_bound` with max diff `0.00e+00`.
- **Host:** `Windows-11-10.0.26300-SP0`, CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, torch `2.15.0+cpu`.
- **Runtime:** wall `29.1823 s`, summed CPU `231.0156 s`.
- **Scope:** `docs/P8_GATE.md` (§346 block only) and `reports/p8-l04-pairwise-screening/`; `src/` and `tests/` equal `main`.

## Math and method

- **Exact pairwise sign test (§346(b)/(c)):** using the unscaled Gram $\Gamma = B^\top A(w)^{-1} B$ ($p_i = \Gamma_{ii}$, $h_{ij} = \Gamma_{ij}$), $\Delta_{ij}(G) < 0$ iff $b > a$ and $G < \log((R + 1)^2 / (4R))$ with $R = b/a$ (or for all finite $G$ when $a = 0 < b$). Column $i$ is zero-fixed if $\Delta_{ij}(\bar{G}) < 0$ for $\ge k$ distinct $j \ne i$, and one-fixed if $\Delta_{ji}(\bar{G}) < 0$ for $\ge m - k$ distinct $j \ne i$.
- **Sound interval relaxation for (B) (Architect-derived):** from CG iterate $X$, $E = B - A(w)X$, $C = B^\top X + X^\top B - X^\top A(w)X$, we have $p_i \in [C_{ii}, C_{ii} + \|E_i\|^2]$ and $h_{ij} \in [C_{ij} - \|E_i\|\|E_j\|, C_{ij} + \|E_i\|\|E_j\|]$ (§346(d)). Writing $d = p - q$ and $P = pq - h^2$, $R = (\sqrt{d^2 + 4P} - d)/(\sqrt{d^2 + 4P} + d)$ is decreasing in $d$ and, for $d < 0$, decreasing in $P$. Hence $\min R$ over the interval box is $\ge R(d_{\max}, P_{\max})$, where $d_{\max} = p_{\text{hi}} - q_{\text{lo}}$, $P_{\max} = p_{\text{hi}} q_{\text{hi}} - h^2_{\min}$, and $h^2_{\min} = 0$ if $0 \in [h_{\text{lo}}, h_{\text{hi}}]$ else $\min(h_{\text{lo}}^2, h_{\text{hi}}^2)$. If $d_{\max} \ge 0$, no fix is possible from that pair.

## Per-(case, iterate, tol) screening results

| Case | FW tol | CG tol | $\bar{G}$ | §341 (Z, O) | (A) Exact (Z, O) | (A) wall (s) | (B) Interval (Z, O) | (B) wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S2 | 1e-01 | 1e-04 | 6.228e-02 | (1, 0) | (1, 0) | 0.000295 | (1, 0) | 0.000365 |
| S2 | 1e-01 | 1e-06 | 6.228e-02 | (1, 0) | (1, 0) | 0.000244 | (1, 0) | 0.000319 |
| S2 | 1e-01 | 1e-08 | 6.228e-02 | (1, 0) | (1, 0) | 0.000233 | (1, 0) | 0.000308 |
| S2 | 1e-02 | 1e-04 | 7.494e-03 | (2, 0) | (2, 0) | 0.000228 | (2, 0) | 0.000318 |
| S2 | 1e-02 | 1e-06 | 7.494e-03 | (2, 0) | (2, 0) | 0.000221 | (2, 0) | 0.000300 |
| S2 | 1e-02 | 1e-08 | 7.494e-03 | (2, 0) | (2, 0) | 0.000293 | (2, 0) | 0.000434 |
| S2 | 1e-03 | 1e-04 | 9.264e-04 | (3, 0) | (3, 0) | 0.000450 | (3, 0) | 0.000598 |
| S2 | 1e-03 | 1e-06 | 9.263e-04 | (3, 0) | (3, 0) | 0.000395 | (3, 0) | 0.000615 |
| S2 | 1e-03 | 1e-08 | 9.263e-04 | (3, 0) | (3, 0) | 0.000261 | (3, 0) | 0.000328 |
| S2 | 1e-04 | 1e-04 | 7.249e-05 | (3, 0) | (3, 0) | 0.000269 | (3, 0) | 0.000362 |
| S2 | 1e-04 | 1e-06 | 7.239e-05 | (3, 0) | (3, 0) | 0.000252 | (3, 0) | 0.000332 |
| S2 | 1e-04 | 1e-08 | 7.239e-05 | (3, 0) | (3, 0) | 0.000331 | (3, 0) | 0.000453 |
| S2 | 1e-06 | 1e-04 | 7.956e-07 | (3, 0) | (3, 0) | 0.000297 | (3, 0) | 0.000400 |
| S2 | 1e-06 | 1e-06 | 7.034e-07 | (3, 0) | (3, 0) | 0.000293 | (3, 0) | 0.000357 |
| S2 | 1e-06 | 1e-08 | 7.034e-07 | (3, 0) | (3, 0) | 0.000273 | (3, 0) | 0.000348 |
| S3 | 1e-01 | 1e-04 | 1.094e-01 | (0, 0) | (0, 0) | 0.001731 | (0, 0) | 0.002997 |
| S3 | 1e-01 | 1e-06 | 9.640e-02 | (0, 0) | (0, 0) | 0.001714 | (0, 0) | 0.002949 |
| S3 | 1e-01 | 1e-08 | 9.640e-02 | (0, 0) | (0, 0) | 0.002243 | (0, 0) | 0.003972 |
| S3 | 1e-02 | 1e-04 | 2.492e-02 | (0, 0) | (0, 0) | 0.001820 | (0, 0) | 0.003258 |
| S3 | 1e-02 | 1e-06 | 9.942e-03 | (0, 0) | (0, 0) | 0.001865 | (0, 0) | 0.003203 |
| S3 | 1e-02 | 1e-08 | 9.940e-03 | (0, 0) | (0, 0) | 0.001710 | (0, 0) | 0.003408 |
| S3 | 1e-03 | 1e-04 | 2.235e-02 | (0, 0) | (0, 0) | 0.001680 | (0, 0) | 0.002894 |
| S3 | 1e-03 | 1e-06 | 9.906e-04 | (0, 0) | (0, 0) | 0.001743 | (0, 0) | 0.003664 |
| S3 | 1e-03 | 1e-08 | 9.894e-04 | (0, 0) | (0, 0) | 0.001782 | (0, 0) | 0.003056 |
| S3 | 1e-04 | 1e-04 | 2.108e-02 | (0, 0) | (0, 0) | 0.001730 | (0, 0) | 0.003176 |
| S3 | 1e-04 | 1e-06 | 9.943e-05 | (0, 0) | (0, 0) | 0.001766 | (0, 0) | 0.002996 |
| S3 | 1e-04 | 1e-08 | 9.846e-05 | (0, 0) | (0, 0) | 0.001835 | (0, 0) | 0.003428 |
| S3 | 1e-06 | 1e-04 | 2.098e-02 | (0, 0) | (0, 0) | 0.001749 | (0, 0) | 0.003009 |
| S3 | 1e-06 | 1e-06 | 2.371e-06 | (0, 0) | (0, 0) | 0.001785 | (0, 0) | 0.005232 |
| S3 | 1e-06 | 1e-08 | 9.790e-07 | (0, 0) | (0, 0) | 0.001825 | (0, 0) | 0.003193 |

- **S2 max total fixes (out of 12):** §341 `3`, (A) Exact `3`, (B) Interval `3`.
- **S3 max total fixes (out of 300):** §341 `0`, (A) Exact `0`, (B) Interval `0`.

## Oracles

- **O1 (safety against $w^*$, 0 wrong fixes for §341, (A), (B)):** `PASS`.
- **O2 (dominance: (A) $\supseteq$ §341 and (A) $\supseteq$ (B) at every row):** `PASS`.
- **O3 (closed form (b) vs 2-D $801^2$ grid of §346(a) on 50 S2 pairs at tol=$10^{-2}$, cg\_tol=$10^{-6}$):** `PASS` (`checked=50`, `mismatches=0`, `near_thresh_ignored=0`, `neg_closed_form=1`, `neg_grid=1`).

## Status labels

- **PROVED:** §346(a)-(e) exact pairwise reduction, closed-form sign test, interval Gram enclosure, and dominance over §341 (in `docs/P8_GATE.md`, verified [Math] #2541).
- **OBSERVED:** On S2, (A) Exact increases max fixes from `3/12` (§341) to `3/12` and (B) Interval reaches `3/12`. On S3, both (A) Exact and (B) Interval fix `0/300` and `0/300` columns at every iterate down to $\bar{G} \approx 9.8 \times 10^{-7}$.
- **CONDITIONAL:** All float64 Gram, CG, and threshold evaluations are without outward rounding.

## Decision and next question

- **Decision:** **PAIRWISE-NO-GO** — neither (A) Exact (`0/300`) nor (B) Interval (`0/300`) fixes $\ge 30$ S3 columns at any row, with O1-O3 PASS.
- **Next question:** Close joint pairwise screening for dense relaxed iterates on S3 (the barrier is intrinsic to the dense relaxed iterate's pairwise gradient ratios, not CG interval looseness).
