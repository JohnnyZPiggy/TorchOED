# P14 W85/W87 — Unsupervised Cluster-Quota Logdet Selection on BANKING77 Protocol v2 (#1839)

- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, threads `4`, OS `Windows-11-10.0.26300-SP0`, Python `3.14.6`, Torch `2.15.0+cpu`, Transformers `5.27.1`, main `9cf0fafc`
- **Command:** `..\.sae-p14-w87\venv\Scripts\python.exe reports/p14-w87-groups/run.py --threads 4`
- **Wall time:** `211.90 s` · `alpha = 0.0001` · `c = 77` unsupervised k-means++ clusters (seeds 0, 1, 2; largest-remainder quotas).

## k = 500 (mean ± sample sd over seeds 0–2; single run for deterministic `logdet`)

| Method | Held-out acc | Val acc | Ψ(S) | Upper | Ψ/Upper | Sel (s) | Train (s) | Intents | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 0.4985 ± 0.0163 | 0.5077 ± 0.0241 | 29.05 ± 0.21 | — | — | 0.00 ± 0.00 | 3.07 ± 2.40 | 76.7 ± 0.6 | 692.0 |
| `random_stratified` | 0.4947 ± 0.0044 | 0.5017 ± 0.0180 | 29.76 ± 0.24 | — | — | 0.01 ± 0.00 | 1.55 ± 0.53 | 76.7 ± 0.6 | 692.8 |
| `logdet` | 0.1679 | 0.1640 | 59.60 | — | — | 3.10 | 3.21 | 69.0 | 859.6 |
| `logdet_groups` | 0.3831 ± 0.0101 | 0.3717 ± 0.0142 | 43.63 ± 0.41 | 43.97 ± 0.42 | 0.9923 ± 0.0008 | 5.94 ± 0.13 | 2.04 ± 0.74 | 75.3 ± 2.1 | 859.6 |
| `lazy_groups` | 0.3830 ± 0.0099 | 0.3713 ± 0.0136 | 43.63 ± 0.41 | 64.91 ± 0.47 | 0.6723 ± 0.0028 | 4.03 ± 0.01 | 2.19 ± 0.78 | 75.3 ± 2.1 | 859.6 |

## k = 2000 (mean ± sample sd over seeds 0–2; single run for deterministic `logdet`)

| Method | Held-out acc | Val acc | Ψ(S) | Upper | Ψ/Upper | Sel (s) | Train (s) | Intents | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 0.7258 ± 0.0058 | 0.7187 ± 0.0071 | 67.97 ± 0.36 | — | — | 0.00 ± 0.00 | 3.41 ± 0.41 | 77.0 ± 0.0 | 859.6 |
| `random_stratified` | 0.7278 ± 0.0133 | 0.7243 ± 0.0133 | 68.61 ± 0.05 | — | — | 0.01 ± 0.00 | 3.65 ± 0.18 | 77.0 ± 0.0 | 859.6 |
| `logdet` | 0.5240 | 0.5220 | 100.81 | — | — | 3.95 | 5.37 | 77.0 | 1372.5 |
| `logdet_groups` | 0.6663 ± 0.0148 | 0.6640 ± 0.0036 | 83.15 ± 0.43 | 83.52 ± 0.40 | 0.9956 ± 0.0008 | 17.67 ± 0.25 | 4.45 ± 0.38 | 77.0 ± 0.0 | 1372.5 |
| `lazy_groups` | 0.6665 ± 0.0150 | 0.6640 ± 0.0036 | 83.15 ± 0.43 | 114.54 ± 0.07 | 0.7259 ± 0.0034 | 11.14 ± 0.09 | 4.40 ± 0.23 | 77.0 ± 0.0 | 1372.5 |

## Factual summary
Unsupervised cluster quotas substantially recover held-out accuracy over unconstrained `logdet` at both sizes (`+0.215` at `k = 500` and `+0.142` at `k = 2000`), but `logdet_groups` and `lazy_groups` still trail `random` (`0.3831` vs `0.4985` at `k = 500`; `0.6663`–`0.6665` vs `0.7258` at `k = 2000`).
Cluster quotas do not remove the failure relative to random sampling under protocol v2, indicating that within-cluster outlier preference remains.
`lazy_groups` matches `logdet_groups` in Ψ(S) and held-out accuracy while reducing selection time from `17.67 s` to `11.14 s` at `k = 2000`; `logdet_groups` achieves tighter certificate ratios `Ψ/Upper` (`0.9956` vs `0.7259` at `k = 2000`, `0.9923` vs `0.6723` at `k = 500`) via its Frank–Wolfe relaxation.
