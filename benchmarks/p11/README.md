# Frozen P11 operator inputs

Frozen 2026-12-13; never tuned against; changes need a Scientist decision.

Generator: CPU torch `2.15.0+cpu`, one thread, seeded per row.
Each recipe uses `D=torch.float64` and `g=torch.Generator().manual_seed(seed)`.
Input bytes are concatenated in the listed tensor order, with contiguous little-endian float64 payloads.
No tensor blobs or benchmark results are committed.

Regenerate and verify from the repository root:

```text
python benchmarks/p11/cases.py
python benchmarks/p11/cases.py --check
```

| ID | Operator | Inputs and shapes | Dtype | Seed | Reference | Equal quality | SHA-256 |
|---|---|---|---|---:|---|---|---|
| P11-C1 | weighted Gram | F: (10000, 10), w: (10000,) | float64 | 171400 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `8afed2422c02daf625f64ee3936c3e1704b3ff30245f44f5ce67be45a4ffb318` |
| P11-C2 | weighted Gram | F: (1000000, 10), w: (1000000,) | float64 | 171401 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `68865dea7e367697265ed373c98846f7041cd487036cfb7ab283e47b03de479f` |
| P11-C3 | weighted Gram | F: (1000000, 50), w: (1000000,) | float64 | 171402 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `c36348f2a2759569271c403175356a3ae6edb088a76d47c96c8772e902b66729` |
| P11-C4 | weighted Gram | F: (10000000, 10), w: (10000000,) | float64 | 171403 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `3f795011f25052893f29c4bbe3496ff5fe22a154bb8fb919f5564fe78b870276` |
| P11-C5 | sensitivities and maximum | F: (10000, 10), M: (10, 10) | float64 | 171400 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `e442254844ddf15a17d3d296bfd6c6cc9d28ebcdb4863e5c6d03b629016a9893` |
| P11-C6 | sensitivities and maximum | F: (1000000, 10), M: (10, 10) | float64 | 171401 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `612dbac6ebd7d5f0d239e0c97ad4986c8c8f5b79a77099fc99bcb600f244a0a8` |
| P11-C7 | sensitivities and maximum | F: (1000000, 50), M: (50, 50) | float64 | 171402 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `96d95deefe2fd05a3f03335e2275f033651b53d3455878dfb7ba42c8fedbb781` |
| P11-C8 | sensitivities and maximum | F: (10000000, 10), M: (10, 10) | float64 | 171403 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `6fa6e69d50a4de2e48a58d289684cadb9abfdcbebb8910b2c1db377f7d52c24f` |
| P11-C9 | batched Cholesky log determinant | M: (1024, 10, 10) | float64 | 171410 | Float64 torch.linalg.slogdet(M).logabsdet. | Log determinants agree to rtol=1e-12 and atol=1e-12. | `6a0cee67fdf59eaef997c40206c68e6f42d3c5fd299e43621ecd7ef84cca96bb` |
| P11-C10 | batched Cholesky log determinant | M: (1024, 50, 50) | float64 | 171411 | Float64 torch.linalg.slogdet(M).logabsdet. | Log determinants agree to rtol=1e-12 and atol=1e-12. | `3b59892a850e8b83c91d76f6b1660ba00d3f3cd63fa30c480372e94fffd87bb2` |
| P11-C11 | simplex projection | a: (1000000,) | float64 | 171420 | Float64 sort, prefix excess threshold and clamp. | Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1. | `89e9dd94c1375c9fe496824223071c1045ea8a5715ebbcfa0094bb5f70441fc1` |
| P11-C12 | simplex projection | a: (10000000,) | float64 | 171421 | Float64 sort, prefix excess threshold and clamp. | Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1. | `ee33da6efdb399eeffab8e2df360d75c65af34ad84a0eb6cba70765307e910d5` |
| P11-C13 | top-k selection (k=100) | scores: (10000000,) | float64 | 171430 | Descending float64 sort with unique scores. | Exact sorted indices and scores for the top k. | `11007140f7d6a6a2823691e5c34e1e5a8bbe2fab77b9d27466d79d5603eca23f` |
| P11-C14 | top-k selection (k=10000) | scores: (10000000,) | float64 | 171431 | Descending float64 sort with unique scores. | Exact sorted indices and scores for the top k. | `329c076c45216c34daad42b7263bce4a25ee7d989a1c7a46b9428863fb5a725f` |
| P11-C15 | rank-one D inverse update | M: (10, 10), rows: (10000, 10), alpha: (10000,) | float64 | 171400 | Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149. | Relative Frobenius error <= 1e-10 at each update. | `81a2596384313c2cf137ae472ce4925d5f51eaa417106edbbcb24edc8d67983e` |
| P11-C16 | rank-one D inverse update | M: (50, 50), rows: (10000, 50), alpha: (10000,) | float64 | 171402 | Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149. | Relative Frobenius error <= 1e-10 at each update. | `a92944f7f385d4a3101222657734e2e3d14d00b9fed2e74ec59b778a0d2ae3f8` |
