# P10 Frozen Data-Selection Benchmark Results

- **Spec:** `docs/P10_SELECTION_BENCHMARK.md` (run once, as-is, merged `select_subset` defaults)
- **CPU:** AMD Ryzen 7 4800H with Radeon Graphics
- **PyTorch:** 2.15.0+cpu (`torch.get_num_threads()=8`, Python 3.14.6)

## S1 (seed=1101, m=20000, d=16, k=32, ridge=1.0; N(0, I_d))

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` | 68.096762 | 0.357396 | 0.107396 | 1.175 | greedy=67.7742, upper=68.8890, loss=0.7922, swaps=9, iter=500 (max_iter) |
| Random (20 draws, mean ± sd) | 51.552265 ± 1.268148 | 0.434198 ± 0.075635 | 0.184198 ± 0.075635 | 0.0002 ± 0.0000 (total 0.004) | seeds 0..19 |
| k-center greedy | 66.221215 | 0.312342 | 0.062342 | 0.021 | start=0, Euclidean |

- `select_subset` highest Ψ: **True**; `select_subset` test MSE rank (1 = lowest): **2/3**.

## S2 (seed=1102, m=20000, d=32, k=64, ridge=1.0; 20-component Gaussian mixture)

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` | 189.845631 | 0.372183 | 0.122183 | 3.283 | greedy=188.1558, upper=191.7876, loss=1.9419, swaps=27, iter=500 (max_iter) |
| Random (20 draws, mean ± sd) | 159.178930 ± 2.358036 | 0.519144 ± 0.086950 | 0.269144 ± 0.086950 | 0.0002 ± 0.0000 (total 0.004) | seeds 0..19 |
| k-center greedy | 182.296505 | 0.359024 | 0.109024 | 0.100 | start=0, Euclidean |

- `select_subset` highest Ψ: **True**; `select_subset` test MSE rank (1 = lowest): **2/3**.

## S3 (seed=1103, m=50000, d=64, k=128, ridge=0.1; rank-8 + 0.05 N(0, I_64))

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` | 187.162369 | 0.292327 | 0.042327 | 16.120 | greedy=186.1424, upper=191.4070, loss=4.2446, swaps=40, iter=500 (max_iter) |
| Random (20 draws, mean ± sd) | 159.607387 ± 0.814513 | 0.330618 ± 0.016150 | 0.080618 ± 0.016150 | 0.0006 ± 0.0001 (total 0.011) | seeds 0..19 |
| k-center greedy | 168.816426 | 0.292788 | 0.042788 | 1.184 | start=0, Euclidean |

- `select_subset` highest Ψ: **True**; `select_subset` test MSE rank (1 = lowest): **1/3**.

## S4 (seed=1104, m=20000, d=16, k=16, ridge=1.0; heavy-tail t_3)

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` | 115.640179 | 0.268051 | 0.018051 | 1.030 | greedy=115.6402, upper=117.7588, loss=2.1187, swaps=0, iter=500 (max_iter) |
| Random (20 draws, mean ± sd) | 40.386437 ± 3.610074 | 1.803697 ± 0.759241 | 1.553697 ± 0.759241 | 0.0002 ± 0.0000 (total 0.004) | seeds 0..19 |
| k-center greedy | 107.470384 | 0.321921 | 0.071921 | 0.006 | start=0, Euclidean |

- `select_subset` highest Ψ: **True**; `select_subset` test MSE rank (1 = lowest): **1/3**.
