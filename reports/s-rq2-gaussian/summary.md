# S RQ2 / P16: Linear-Gaussian Bhattacharyya-Surrogate Reversal (§290, #2047)
**F1** (p=1e-5, N=1; `graph_allocation` weights `[1.0, 0.0]`; `ratio_quad=0.453808`; wall 14.9 s, seed 2039, 1e6 draws/graph):
| Target | L | I_quad | I_mc ± SE |
|---|---|---|---|
| empty | 2.81743e-5 | 4.10987e-5 | 4.10412e-5 ± 6.82e-7 |
| do(X) | 2.43289e-5 | 9.05641e-5 | 9.04005e-5 ± 7.88e-7 |
**F2** (`I(n_L)/I*`; `*` = `n_L != n*` by >2 MC SE; `n_L=(N,0)` throughout):
| p | N=1 | N=2 | N=3 |
|---|---|---|---|
| 1e-5 | 0.4540* | 0.7597* | 0.9416* |
| 1e-4 | 0.5400* | 0.8610* | 0.9870* |
| 1e-3 | 0.6701* | 0.9582* | 1.0000 |
| 1e-2 | 0.8612* | 1.0000 | 1.0000 |
| 0.1 | 1.0000 | 1.0000 | 1.0000 |
| 0.5 | 1.0000 | 1.0000 | 1.0000 |
**F3** (p=0.5; ρ_min=0.141062, N_0=2, 0/3 violations):
| N | I_mc(n_L) ± SE | I_mc - 3 SE | §290(c) bound |
|---|---|---|---|
| 1 | 0.640764 ± 5.15e-5 | 0.640610 | 0.429228 |
| 2 | 0.690459 ± 1.16e-5 | 0.690424 | 0.653741 |
| 3 | 0.693020 ± 2.30e-6 | 0.693013 | 0.687541 |
**Predictions (4/4 HIT):** P1 HIT: L(empty)=2.8174e-5 and L(do(X))=2.4329e-5 match within 1e-4 and `graph_allocation` puts weight 1.0 on empty.
P2 HIT: quadrature I(empty)=4.10987e-5 and I(do(X))=9.05641e-5 match within 1e-9 with ratio 0.4538 ≤ 0.46.
P3 HIT: Monte Carlo I lies within 0.08 SE (empty) and 0.21 SE (do(X)) of quadrature, well inside 4 SE.
P4 HIT: all three uniform-prior N=1..3 rows satisfy `I_mc(n_L) - 3 SE >= log 2 - 2 log(1 + rho_min^N)` with 0 violations.
