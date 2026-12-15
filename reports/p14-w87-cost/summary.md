# P14 W86–W87 Token-Budget Selection Benchmark (Protocol v2, #1790)

Command: `..\.sae-p14-w87\venv\Scripts\python.exe benchmarks/p14/cost_run.py` (wall time 74.87 s)

## Environment
- CPU: AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), `torch_threads=4`
- OS: `Windows-11-10.0.26300-SP0`
- Software: Python 3.14.6, PyTorch `2.15.0+cpu`, `transformers` 5.27.1, `datasets` 5.2.0
- Base `main` SHA: `ea9b42e22c122d18bf038a2db5ada434581ac5da`
- Protocol: v2 L2-regularized L-BFGS linear probe on standardized frozen SmolLM2-135M features (`selected_alpha = 0.0001` from `reports/p14-w87-v2/results.json`), top-64 PCA projection `X_svd` (`ridge = 1.0`), seeds `{0, 1, 2}` for `random_budget`
- Pool token costs (`n = 9003`, truncated to `<= 32` tokens): min `3`, max `32`, mean `13.2607`

## Results
| Budget `C` (`k_ref`) | Method | `|S|` | `Σc` (tokens) | Held-out Acc (mean ± std) | Val Acc (mean ± std) | `Ψ(S)` (mean ± std) | `upper` (§258 d) | `value / upper` | Sel (s) | Train (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6630.35 (500) | `random_budget` (3 seeds) | 497.7 ± 0.6 | 6629.3 ± 0.6 | 0.4956 ± 0.0172 | 0.5057 ± 0.0195 | 28.969 ± 0.149 | — | — | 0.002 | 2.33 | 733.2 |
| 6630.35 (500) | `logdet_card` (`k=500`) | 500 | 10582 | 0.1679 | 0.1640 | 59.602 | — | — | 2.94 | 2.72 | 898.5 |
| 6630.35 (500) | `logdet_budget` | 844 | 6627 | 0.3877 | 0.3500 | 63.238 | 63.260 | 0.99966 | 7.84 | 3.40 | 898.5 |
| 26521.38 (2000) | `random_budget` (3 seeds) | 1999.7 ± 10.0 | 26520.0 ± 1.0 | 0.7251 ± 0.0069 | 0.7180 ± 0.0082 | 67.938 ± 0.364 | — | — | 0.002 | 3.67 | 898.5 |
| 26521.38 (2000) | `logdet_card` (`k=2000`) | 2000 | 32334 | 0.5240 | 0.5220 | 100.808 | — | — | 3.47 | 5.33 | 1409.3 |
| 26521.38 (2000) | `logdet_budget` | 2519 | 26518 | 0.6172 | 0.6070 | 101.189 | 101.194 | 0.99995 | 18.24 | 6.54 | 1409.3 |

## Findings
- **C = 6630.35 (`k_ref = 500`):** `logdet_budget` stays within budget (`Σc = 6627`, `|S| = 844`), achieves a certified `Ψ(S) = 63.238` (`value / upper = 0.99966`, gap `0.0218`), and improves held-out accuracy by `+0.2198` over `logdet_card` (`0.1679`, which overshoots the token budget at `Σc = 10582`), while remaining `-0.1079` below `random_budget` (`0.4956 ± 0.0172`).
- **C = 26521.38 (`k_ref = 2000`):** `logdet_budget` stays within budget (`Σc = 26518`, `|S| = 2519`), achieves a certified `Ψ(S) = 101.189` (`value / upper = 0.99995`, gap `0.0047`), and improves held-out accuracy by `+0.0932` over `logdet_card` (`0.5240`, which overshoots the token budget at `Σc = 32334`), while remaining `-0.1079` below `random_budget` (`0.7251 ± 0.0069`).
