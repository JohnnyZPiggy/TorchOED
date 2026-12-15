# P14 W85/W87 — V-Optimal Selection (§219) on Frozen BANKING77 Protocol v2 (#1854)

- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, threads `4`, OS `Windows-11-10.0.26300-SP0`, Python `3.14.6`, Torch `2.15.0+cpu`, Transformers `5.27.1`, main `59cede7f`
- **Command:** `..\.sae-p14-w87\venv\Scripts\python.exe reports/p14-w87-v/run.py --threads 4`
- **Wall time:** `58.84 s` · `alpha = 0.0001` · `B = X_pool^T X_pool / m` (PCA-64, ridge `1.0`, pool mean ‖x‖² = `0.164042`).

## k = 500 (mean ± sample sd over seeds 0–2 for `random`; single run for deterministic methods)

| Method | Held-out acc | Val acc | Φ_V(S) | Ψ(S) | Lower | Gap | Rel ‖x‖² | Sel (s) | Train (s) | Intents | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 0.4985 ± 0.0163 | 0.5077 ± 0.0241 | 0.040993 ± 0.000086 | 29.05 ± 0.21 | — | — | 0.985 ± 0.023 | 0.00 ± 0.00 | 2.63 ± 1.82 | 76.7 ± 0.6 | 697.5 |
| `logdet` | 0.1679 | 0.1640 | 0.028168 | 59.60 | — | — | 3.709 | 2.61 | 2.57 | 69.0 | 863.2 |
| `v_opt` | 0.2802 | 0.2800 | 0.025666 | 56.16 | 0.025643 | 0.000023 | 2.968 | 7.78 | 2.76 | 73.0 | 968.3 |

## k = 2000 (mean ± sample sd over seeds 0–2 for `random`; single run for deterministic methods)

| Method | Held-out acc | Val acc | Φ_V(S) | Ψ(S) | Lower | Gap | Rel ‖x‖² | Sel (s) | Train (s) | Intents | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 0.7258 ± 0.0058 | 0.7187 ± 0.0071 | 0.018760 ± 0.000107 | 67.97 ± 0.36 | — | — | 0.992 ± 0.016 | 0.00 ± 0.00 | 3.31 ± 0.35 | 77.0 ± 0.0 | 968.3 |
| `logdet` | 0.5240 | 0.5220 | 0.012318 | 100.81 | — | — | 2.611 | 2.86 | 5.12 | 77.0 | 1378.1 |
| `v_opt` | 0.6036 | 0.5890 | 0.011868 | 99.28 | 0.011867 | 0.000001 | 2.309 | 10.88 | 4.45 | 77.0 | 1802.4 |

## Factual summary
Under frozen protocol v2, `v_opt` achieves the lowest Φ_V(S) at both subset sizes (`0.025666` at `k = 500`, `0.011868` at `k = 2000`) and improves held-out accuracy over `logdet` (`0.2802` vs `0.1679` at `k = 500`; `0.6036` vs `0.5240` at `k = 2000`), but remains below `random` (`0.4985 ± 0.0163` and `0.7258 ± 0.0058`).
Both `logdet` and `v_opt` strongly favour high-norm pool rows relative to the pool mean (`3.709×` and `2.968×` at `k = 500`; `2.611×` and `2.309×` at `k = 2000`), whereas `random` stays near `1.0×`.
`random` and `logdet` accuracies reproduce the #1839 protocol v2 results exactly across all seeds and both subset sizes.
All methods complete on CPU in under one minute total (`58.84 s`).
