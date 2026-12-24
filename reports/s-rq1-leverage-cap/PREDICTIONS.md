# Pre-registered Predictions — Leverage-Capped `logdet` Selection on 4 Datasets (#2297)

Committed before writing or running `benchmarks/p14/rq1_leverage_cap.py`.

Fixed rule (not tuned): drop the top 10 % of pool rows by leverage `ℓ_i = x_iᵀ (XᵀX)⁻¹ x_i` on `X_svd` (Cholesky of `XᵀX + 1e-6 I`), keeping `ℓ_i ≤ quantile(ℓ, 0.9)`, then run unchanged `torchoed.select_subset(X_svd[keep], k, ridge=1.0, criterion="D")["subset"]` mapped back to pool indices.

## Predictions (word for word from #2297)

- **P1:** in ≥ 5 of the 8 cells (BANKING77, CLINC150, DBpedia-14, LEDGAR × k ∈ {500, 2 000}), `logdet_cap` held-out accuracy ≥ the mean of 5 `random` seeds − 2 pp.
- **P2:** in all 8 cells, `logdet_cap` accuracy > `logdet` accuracy.
- **P3:** in all 8 cells, the `logdet_cap` D4 leverage ratio (raw standardised features, as D4 is defined in `rq1.py`) is < the `logdet` D4 ratio.
