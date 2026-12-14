# P14 W87 — Protocol v2 (Linear-Probe Head) on Frozen BANKING77 / SmolLM2-135M

## Environment and command

- **Command:** `python benchmarks/p14/run.py --protocol v2` (executed via `..\.sae-p14-w87\venv\Scripts\python.exe`; `--protocol v1` remains the default with v1 behaviour unchanged)
- **CPU / Threads:** AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), `4` Torch threads
- **OS:** `Windows-11-10.0.26300-SP0`
- **Python / Torch:** Python `3.14.6`, Torch `2.15.0+cpu`
- **Transformers / Datasets:** `transformers 5.27.1`, `datasets 5.2.0`
- **Main SHA:** `5f5a5433b8254198f41244c24cd245cf17f8df00`
- **Total wall time:** `93.84 s` (cached float32 features verified against all three recorded SHA-256 hashes; SVD `0.36 s`)

## Protocol v2 (fixed)

1. Integrity check against `benchmarks/p14/cases.json` (`PASS`), frozen splits (`pool` 9,003 / `validation` 1,000 / `held_out` 3,080), cached float32 features verified by SHA-256 (`pool`: `1d37afe3...`, `validation`: `522d21ce...`, `held_out`: `91101fe8...`), and unchanged v1 selectors (`random` seeds `{0, 1, 2}`; `diversity`, `gradient`, `logdet` deterministic) at $k \in \{500, 2000\}$.
2. Head: multinomial logistic regression in float64 on standardised features (mean and std from `pool` rows only, std floored at `1e-6`), $W \in \mathbb{R}^{77 \times 576}$ and $b \in \mathbb{R}^{77}$ zero-initialised, loss $= \text{mean cross-entropy} + (\alpha/2)\|W\|_F^2$, full-batch `torch.optim.LBFGS(lr=1, max_iter=500, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-12)`.
3. $\alpha$ chosen once on validation using the `random` $k = 2000$ seed-0 subset over $\alpha \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ (ties $\to$ larger $\alpha$); held-out accuracy evaluated only after $\alpha$ is fixed.

## $\alpha$ tuning table (`random`, $k = 2000$, seed 0)

| $\alpha$ | Val acc | Training (s) |
|---:|---:|---:|
| `1e-4` | **`0.7110`** | `6.92` |
| `1e-3` | `0.7100` | `4.12` |
| `1e-2` | `0.7100` | `5.43` |
| `1e-1` | `0.6440` | `4.75` |

Selected: **`alpha = 1e-4`**.

## Results (held-out accuracy, validation accuracy, and $\Psi(S)$)

| Method | $k$ | Held-out acc (mean ± std) | Val acc (mean ± std) | $\Psi(S)$ | Selection (s) | Training (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random` (3 seeds) | 500 | `0.4985 ± 0.0163` | `0.5077 ± 0.0241` | `29.047 ± 0.206` | `0.000` | `1.587` | `860.1` |
| `diversity` (det.) | 500 | `0.0919` (det.) | `0.1170` | `55.819` | `1.338` | `2.723` | `860.1` |
| `gradient` (det.) | 500 | `0.2847` (det.) | `0.2980` | `17.510` | `0.031` | `2.781` | `860.1` |
| `logdet` (det.) | 500 | `0.1679` (det.) | `0.1640` | `59.602` | `3.133` | `2.682` | `860.1` |
| `random` (3 seeds) | 2000 | `0.7258 ± 0.0058` | `0.7187 ± 0.0071` | `67.969 ± 0.365` | `0.000` | `3.614` | `1375.5` |
| `diversity` (det.) | 2000 | `0.5948` (det.) | `0.6100` | `96.957` | `4.561` | `4.458` | `1375.5` |
| `gradient` (det.) | 2000 | `0.5240` (det.) | `0.5390` | `45.492` | `0.024` | `5.540` | `1375.5` |
| `logdet` (det.) | 2000 | `0.5240` (det.) | `0.5220` | `100.808` | `3.770` | `5.515` | `1375.5` |

### Reference rows

| Reference | $k$ | Held-out acc | Val acc | $\Psi(S)$ | Training (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `zero_shot` ($W = 0, b = 0$) | 0 | `0.0130` | `0.0110` | `0.000` | `0.000` | `694.4` |
| `full_pool` (all 9,003; sanity gate $\ge 0.13$ PASS) | 9003 | `0.8263` | `0.7900` | `137.354` | `18.270` | `697.4` |

## Factual summary

- At $k = 500$, held-out accuracy ranks `random` (`0.4985 ± 0.0163`) > `gradient` (`0.2847`) > `logdet` (`0.1679`) > `diversity` (`0.0919`), whereas $\Psi(S)$ ranks `logdet` (`59.602`) > `diversity` (`55.819`) > `random` (`29.047`) > `gradient` (`17.510`).
- At $k = 2000$, held-out accuracy ranks `random` (`0.7258 ± 0.0058`) > `diversity` (`0.5948`) > `gradient` (`0.5240`) = `logdet` (`0.5240`), whereas $\Psi(S)$ ranks `logdet` (`100.808`) > `diversity` (`96.957`) > `random` (`67.969`) > `gradient` (`45.492`).
- At both $k = 500$ and $k = 2000$, the gaps between `random` and every deterministic selector (`0.2138`–`0.4066` at $k = 500$, `0.1310`–`0.2017` at $k = 2000$) far exceed the random-subset seed standard deviations (`0.0163` and `0.0058`), and the differences among deterministic selectors also exceed those seed standard deviations except for the tie between `gradient` and `logdet` at $k = 2000$.
