# Frozen P11 operator inputs

Frozen 2026-12-13; never tuned against; changes need a Scientist decision.

Hashes cover raw generator draws only; derived matrices (M) are defined by the recipe and are not hashed, because matmul bytes depend on the CPU's BLAS path. Raw-draw hashes are defined on Linux x86-64 (Windows torch 2.15.0+cpu produced different randn bytes).
Generator: Linux x86_64 (6.18.58.1-microsoft-standard-WSL2), AMD Ryzen 7 4800H with Radeon Graphics, CPU torch `2.15.0+cpu`, one thread, seeded per row.
Each recipe uses `D=torch.float64` and `g=torch.Generator().manual_seed(seed)`.
Hash input bytes are concatenated in manifest hashed_inputs order when specified, otherwise in inputs order, with contiguous little-endian float64 payloads.
No tensor blobs or benchmark results are committed.

Regenerate and verify from the repository root:

```text
python benchmarks/p11/cases.py
python benchmarks/p11/cases.py --check
```

| ID | Operator | Inputs and shapes | Dtype | Seed | Reference | Equal quality | SHA-256 |
|---|---|---|---|---:|---|---|---|
| P11-C1 | weighted Gram | F: (10000, 10), w: (10000,) | float64 | 171400 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `9c2a1d13485ddc92dd929db69e6f8bbff6d27b64e459d135031802f697028f0d` |
| P11-C2 | weighted Gram | F: (1000000, 10), w: (1000000,) | float64 | 171401 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `37e333290749398653f9d3b62faded2db0f922bf3cc52a54a2e7646bb087d4cd` |
| P11-C3 | weighted Gram | F: (1000000, 50), w: (1000000,) | float64 | 171402 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `b77401b187b8591257f48d1eddc9ee5ceedf26fb872d032c9d5db1dc62354c5b` |
| P11-C4 | weighted Gram | F: (10000000, 10), w: (10000000,) | float64 | 171403 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `9f3bef8393b103f98399f956f3ab29355bf65413827d988058978531b08e8ac9` |
| P11-C5 | sensitivities and maximum | F: (10000, 10), M: (10, 10) | float64 | 171400 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `9c2a1d13485ddc92dd929db69e6f8bbff6d27b64e459d135031802f697028f0d` |
| P11-C6 | sensitivities and maximum | F: (1000000, 10), M: (10, 10) | float64 | 171401 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `37e333290749398653f9d3b62faded2db0f922bf3cc52a54a2e7646bb087d4cd` |
| P11-C7 | sensitivities and maximum | F: (1000000, 50), M: (50, 50) | float64 | 171402 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `b77401b187b8591257f48d1eddc9ee5ceedf26fb872d032c9d5db1dc62354c5b` |
| P11-C8 | sensitivities and maximum | F: (10000000, 10), M: (10, 10) | float64 | 171403 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `9f3bef8393b103f98399f956f3ab29355bf65413827d988058978531b08e8ac9` |
| P11-C9 | batched Cholesky log determinant | M: (1024, 10, 10) | float64 | 171410 | Float64 torch.linalg.slogdet(M).logabsdet. | Log determinants agree to rtol=1e-12 and atol=1e-12. | `c112b92a538f1001115c54249328e6cf837e63dca29d7f4701c630a81949b0ee` |
| P11-C10 | batched Cholesky log determinant | M: (1024, 50, 50) | float64 | 171411 | Float64 torch.linalg.slogdet(M).logabsdet. | Log determinants agree to rtol=1e-12 and atol=1e-12. | `1d6404e15bd52fb8ed5656d3fd81e8e94a367801b636f66d299eed718dca9f4b` |
| P11-C11 | simplex projection | a: (1000000,) | float64 | 171420 | Float64 sort, prefix excess threshold and clamp. | Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1. | `22543103eacbd59a58a4216b7f73725a4258558fece19ee22bcd73c78cb39bda` |
| P11-C12 | simplex projection | a: (10000000,) | float64 | 171421 | Float64 sort, prefix excess threshold and clamp. | Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1. | `e6f7ad62ee5f0699aa944bf643f7fc72b3718fb13de8c5678513ba09727e9004` |
| P11-C13 | top-k selection (k=100) | scores: (10000000,) | float64 | 171430 | Descending float64 sort with unique scores. | Exact sorted indices and scores for the top k. | `518a43bdf05e8415a552ab563abb1f1effcf5e1de5423fe659a062e9c3cacff8` |
| P11-C14 | top-k selection (k=10000) | scores: (10000000,) | float64 | 171431 | Descending float64 sort with unique scores. | Exact sorted indices and scores for the top k. | `93f34ec70811c1e6628a31a68c47769b7138567278d4b1bab1fbe87c0067c498` |
| P11-C15 | rank-one D inverse update | M: (10, 10), rows: (10000, 10), alpha: (10000,) | float64 | 171400 | Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149. | Relative Frobenius error <= 1e-10 at each update. | `ac4dc0ff659daa0669a99dab7a84414bd0fdbf866368216b8003553d4296a8b3` |
| P11-C16 | rank-one D inverse update | M: (50, 50), rows: (10000, 50), alpha: (10000,) | float64 | 171402 | Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149. | Relative Frobenius error <= 1e-10 at each update. | `52fda78b41211ad5fa76e5b1dc71ee3a659647f7ec45aea2980809172389e570` |
