# Frozen P11 operator inputs

Frozen 2026-12-13; never tuned against; changes need a Scientist decision.

Hashes are defined on Linux x86-64; other platforms may generate different bytes (observed on Windows, torch 2.15.0+cpu).
Generator: Linux x86_64 (6.6.159+), Intel(R) Xeon(R) CPU @ 2.20GHz, CPU torch `2.15.0+cpu`, one thread, seeded per row.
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
| P11-C1 | weighted Gram | F: (10000, 10), w: (10000,) | float64 | 171400 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `9c2a1d13485ddc92dd929db69e6f8bbff6d27b64e459d135031802f697028f0d` |
| P11-C2 | weighted Gram | F: (1000000, 10), w: (1000000,) | float64 | 171401 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `37e333290749398653f9d3b62faded2db0f922bf3cc52a54a2e7646bb087d4cd` |
| P11-C3 | weighted Gram | F: (1000000, 50), w: (1000000,) | float64 | 171402 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `b77401b187b8591257f48d1eddc9ee5ceedf26fb872d032c9d5db1dc62354c5b` |
| P11-C4 | weighted Gram | F: (10000000, 10), w: (10000000,) | float64 | 171403 | Float64 F.T @ (w[:,None] * F). | Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32. | `9f3bef8393b103f98399f956f3ab29355bf65413827d988058978531b08e8ac9` |
| P11-C5 | sensitivities and maximum | F: (10000, 10), M: (10, 10) | float64 | 171400 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `aaa853da1d22c85ab7ef7e1183562c3496027dbb9863e131675ae8105550bdb2` |
| P11-C6 | sensitivities and maximum | F: (1000000, 10), M: (10, 10) | float64 | 171401 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `0bdc6a1220f52d702308da2e58ca4edf34ac87bbd47f143cb83f72f7b236f1ac` |
| P11-C7 | sensitivities and maximum | F: (1000000, 50), M: (50, 50) | float64 | 171402 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `dddeabfc36f4246bbda822332effbb8ef0976a5af912bc55af2b5a04c78e053c` |
| P11-C8 | sensitivities and maximum | F: (10000000, 10), M: (10, 10) | float64 | 171403 | Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max. | Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12. | `a2579da6ac6f489df8ab2c77fd384066a468c784f7e00966960eb89f2e162ecf` |
| P11-C9 | batched Cholesky log determinant | M: (1024, 10, 10) | float64 | 171410 | Float64 torch.linalg.slogdet(M).logabsdet. | Log determinants agree to rtol=1e-12 and atol=1e-12. | `26a5f70616a5d8890f14054f1c00aba97b155deb345ce4c5b894e8293039a1c4` |
| P11-C10 | batched Cholesky log determinant | M: (1024, 50, 50) | float64 | 171411 | Float64 torch.linalg.slogdet(M).logabsdet. | Log determinants agree to rtol=1e-12 and atol=1e-12. | `893f264fac1a719313f3e81f502a065a2bbac5cacf5f8cdec9c8bcd9b4102478` |
| P11-C11 | simplex projection | a: (1000000,) | float64 | 171420 | Float64 sort, prefix excess threshold and clamp. | Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1. | `22543103eacbd59a58a4216b7f73725a4258558fece19ee22bcd73c78cb39bda` |
| P11-C12 | simplex projection | a: (10000000,) | float64 | 171421 | Float64 sort, prefix excess threshold and clamp. | Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1. | `e6f7ad62ee5f0699aa944bf643f7fc72b3718fb13de8c5678513ba09727e9004` |
| P11-C13 | top-k selection (k=100) | scores: (10000000,) | float64 | 171430 | Descending float64 sort with unique scores. | Exact sorted indices and scores for the top k. | `518a43bdf05e8415a552ab563abb1f1effcf5e1de5423fe659a062e9c3cacff8` |
| P11-C14 | top-k selection (k=10000) | scores: (10000000,) | float64 | 171431 | Descending float64 sort with unique scores. | Exact sorted indices and scores for the top k. | `93f34ec70811c1e6628a31a68c47769b7138567278d4b1bab1fbe87c0067c498` |
| P11-C15 | rank-one D inverse update | M: (10, 10), rows: (10000, 10), alpha: (10000,) | float64 | 171400 | Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149. | Relative Frobenius error <= 1e-10 at each update. | `d19c56214d4bfdf6c7148a2fd9e558be0e1b46128582113a3b5169a22ae78292` |
| P11-C16 | rank-one D inverse update | M: (50, 50), rows: (10000, 50), alpha: (10000,) | float64 | 171402 | Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149. | Relative Frobenius error <= 1e-10 at each update. | `2378e8d7688a42d4a66ec0cdc11da10b27c1810eae1ac779c62fcfb0edb5d5e8` |
