# P10 Frozen Data-Selection Benchmark — Ridge k-DPP Columns

- **Spec:** `docs/P10_SELECTION_BENCHMARK.md` (new ridge k-DPP columns only, run once as-is; prior methods quoted from `reports/p10-selection-bench/results.json`, PR #1550)
- **CPU:** AMD Ryzen 7 4800H with Radeon Graphics
- **PyTorch:** 2.15.0+cpu (`torch.get_num_threads()=8`, Python 3.14.6)

## S1 (seed=1101, m=20000, d=16, k=32, ridge=1.0; N(0, I_d))

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` (from PR #1550) | 68.096762 | 0.357396 | 0.107396 | 1.175 | loss=0.7922, swaps=9 |
| `dpp_batch` MAP (`ridge=1.0`) | 67.774233 | 0.302530 | 0.052530 | 0.032 | log_gap=15.2976 |
| `dpp_batch` sample (`ridge=1.0`, 20 draws, mean ± sd) | 52.706087 ± 1.141408 | 0.482331 ± 0.086264 | 0.232331 ± 0.086264 | 0.0125 ± 0.0016 (total 0.249) | seeds 0..19 |
| k-center greedy (from PR #1550) | 66.221215 | 0.312342 | 0.062342 | 0.021 | start=0, Euclidean |
| Random (from PR #1550, 20 draws, mean ± sd) | 51.552265 ± 1.268148 | 0.434198 ± 0.075635 | 0.184198 ± 0.075635 | 0.0002 ± 0.0000 (total 0.004) | seeds 0..19 |

- DPP-MAP Ψ rank among the five methods (1 = highest): **2/5**; k-DPP sampling higher mean Ψ than Random: **True**.

## S2 (seed=1102, m=20000, d=32, k=64, ridge=1.0; 20-component Gaussian mixture)

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` (from PR #1550) | 189.845631 | 0.372183 | 0.122183 | 3.283 | loss=1.9419, swaps=27 |
| `dpp_batch` MAP (`ridge=1.0`) | 188.155845 | 0.420177 | 0.170177 | 0.087 | log_gap=34.3747 |
| `dpp_batch` sample (`ridge=1.0`, 20 draws, mean ± sd) | 165.165623 ± 2.139757 | 0.462282 ± 0.072426 | 0.212282 ± 0.072426 | 0.0438 ± 0.0037 (total 0.877) | seeds 0..19 |
| k-center greedy (from PR #1550) | 182.296505 | 0.359024 | 0.109024 | 0.100 | start=0, Euclidean |
| Random (from PR #1550, 20 draws, mean ± sd) | 159.178930 ± 2.358036 | 0.519144 ± 0.086950 | 0.269144 ± 0.086950 | 0.0002 ± 0.0000 (total 0.004) | seeds 0..19 |

- DPP-MAP Ψ rank among the five methods (1 = highest): **2/5**; k-DPP sampling higher mean Ψ than Random: **True**.

## S3 (seed=1103, m=50000, d=64, k=128, ridge=0.1; rank-8 + 0.05 N(0, I_64))

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` (from PR #1550) | 187.162369 | 0.292327 | 0.042327 | 16.120 | loss=4.2446, swaps=40 |
| `dpp_batch` MAP (`ridge=0.1`) | 186.142392 | 0.307783 | 0.057783 | 0.611 | log_gap=56.9970 |
| `dpp_batch` sample (`ridge=0.1`, 20 draws, mean ± sd) | 160.467373 ± 0.641566 | 0.330275 ± 0.019656 | 0.080275 ± 0.019656 | 0.1899 ± 0.0291 (total 3.799) | seeds 0..19 |
| k-center greedy (from PR #1550) | 168.816426 | 0.292788 | 0.042788 | 1.184 | start=0, Euclidean |
| Random (from PR #1550, 20 draws, mean ± sd) | 159.607387 ± 0.814513 | 0.330618 ± 0.016150 | 0.080618 ± 0.016150 | 0.0006 ± 0.0001 (total 0.011) | seeds 0..19 |

- DPP-MAP Ψ rank among the five methods (1 = highest): **2/5**; k-DPP sampling higher mean Ψ than Random: **True**.

## S4 (seed=1104, m=20000, d=16, k=16, ridge=1.0; heavy-tail t_3)

| Method | Ψ(S) | Test MSE | Excess risk | Wall time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `select_subset` (from PR #1550) | 115.640179 | 0.268051 | 0.018051 | 1.030 | loss=2.1187, swaps=0 |
| `dpp_batch` MAP (`ridge=1.0`) | 115.640179 | 0.268051 | 0.018051 | 0.013 | log_gap=8.0637 |
| `dpp_batch` sample (`ridge=1.0`, 20 draws, mean ± sd) | 62.027054 ± 6.976669 | 0.823616 ± 0.374372 | 0.573616 ± 0.374372 | 0.0100 ± 0.0015 (total 0.199) | seeds 0..19 |
| k-center greedy (from PR #1550) | 107.470384 | 0.321921 | 0.071921 | 0.006 | start=0, Euclidean |
| Random (from PR #1550, 20 draws, mean ± sd) | 40.386437 ± 3.610074 | 1.803697 ± 0.759241 | 1.553697 ± 0.759241 | 0.0002 ± 0.0000 (total 0.004) | seeds 0..19 |

- DPP-MAP Ψ rank among the five methods (1 = highest): **1/5**; k-DPP sampling higher mean Ψ than Random: **True**.

