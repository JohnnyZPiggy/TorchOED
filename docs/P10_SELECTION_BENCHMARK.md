# P10 frozen data-selection benchmark

Frozen 2026-12-11 by the Claude Architect, before `torchoed.selection.select_subset` (#1501) is merged. Roadmap P10 exit: "A frozen data-selection benchmark is reported as-is." Run once, as-is, with the merged `select_subset` defaults; never tuned against; results go to `reports/p10-selection-bench/` without re-runs. A failure is reported as FAIL with a one-line reason.

## Instances (CPU, float64)
Each instance uses one `torch.Generator()` seeded with its seed and draws, in this order: the fixed components (S2 centres, S3 matrix A; none for S1 and S4), then X (m × d), then β ~ N(0, I_d)/√d, then training noise ε ~ N(0, 0.5²) (m,), then a test set X_test (5 000 × d) from the same distribution as X (same procedure, same generator, continuing), then test noise ε_test ~ N(0, 0.5²) (5 000,). Labels y = Xβ + ε, y_test = X_test β + ε_test.

| id | seed | m | d | k | ridge λ | distribution of a row x |
|---|---|---|---|---|---|---|
| S1 | 1101 | 20 000 | 16 | 32 | 1.0 | N(0, I_d) |
| S2 | 1102 | 20 000 | 32 | 64 | 1.0 | Gaussian mixture: 20 centres c_g ~ N(0, 9 I_d), re-used by the test set; component g has probability ∝ g^−1.2, g = 1..20; draw labels with `torch.multinomial(prob, m, replacement=True, generator=gen)`; x = c_g + N(0, I_d) |
| S3 | 1103 | 50 000 | 64 | 128 | 0.1 | low rank plus noise: A ~ N(0, I) (8 × 64), re-used by the test set; x = zA + 0.05 e, z ~ N(0, I_8), e ~ N(0, I_64) |
| S4 | 1104 | 20 000 | 16 | 16 | 1.0 | heavy tail: x = g / sqrt(c/3), g ~ N(0, I_16), c ~ χ²₃ per row (c = sum of 3 squared N(0, 1) draws) |

## Methods
1. `select_subset(X, k, ridge=λ)` with all other arguments at their defaults; record `value`, `greedy_value`, `upper`, `loss`, `swaps`, `iterations`, `reason`, wall time.
2. Random: 20 subsets `torch.randperm(m, generator=torch.Generator().manual_seed(r))[:k]`, r = 0..19; report mean and standard deviation of every metric.
3. k-center greedy (farthest-first traversal, Euclidean distance on X): start at index 0; repeatedly add the point with the largest distance to the selected set (ties: lowest index).

## Metrics (identical code for every method)
- Ψ(S) = log det(λ I_d + X_Sᵀ X_S) − d log λ by `torch.linalg.slogdet`.
- Downstream ridge regression on (X_S, y_S) with penalty λ: β̂ = (λ I + X_SᵀX_S)⁻¹X_Sᵀy_S; test MSE = mean((X_test β̂ − y_test)²); excess risk = test MSE − 0.25.
- Wall time (s) per method; CPU model, threads, torch version.

## Report
`reports/p10-selection-bench/{run.py, results.json, summary.md}`; `summary.md` has one table per instance (methods × metrics) and states, as measured only: whether `select_subset` has the highest Ψ, and its test MSE rank among the three methods. No claims beyond the table.
