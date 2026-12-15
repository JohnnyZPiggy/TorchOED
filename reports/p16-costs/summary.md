# P16 W95 Certified Allocations Under Intervention Costs (200 seeds, #1917)

Environment: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD` (AMD Ryzen 7 4800H), Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, float64.
Command: `.venv\Scripts\python.exe reports/p16-costs/run.py` (wall time `7.52 s`, seeds `0..199`, costs: 1 observational / 3 interventional, budget `C = n`).

## P16-C1 (`q=5`, `C=50`)

| Policy | Counts `[∅, 0..4]` | Cost | Value | Loss (rel) | Identical mass (vs random) | Log mass (vs random) | SHD (vs random) | Effect SE (vs random) |
|---|---|---:|---:|---:|---|---|---|---|
| observational | `[50,0,0,0,0,0]` | 50 | — | — | `1.0000 ± 0.0000` | `-0.0000 ± 0.0000` | `0.000 ± 0.000` | `0.0268 ± 0.0028` |
| random | seed-dependent | 50 | — | — | `0.9916 ± 0.0044` | `-0.0140 ± 0.0097` | `0.005 ± 0.005` | `0.1092 ± 0.0101` |
| parameter | `[50,0,0,0,0,0]` | 50 | `25.7552` | `0` (`0`) | `1.0000 ± 0.0000` (`+0.0084 ± 0.0044`) | `-0.0000 ± 0.0000` (`+0.0140 ± 0.0097`) | `0.000 ± 0.000` (`-0.005 ± 0.005`) | `0.0268 ± 0.0028` (`-0.0824 ± 0.0107`) |
| graph | `[29,0,0,0,7,0]` | 50 | `1.6659` | `8.03e-6` (`4.82e-6`) | `1.0000 ± 0.0000` (`+0.0084 ± 0.0044`) | `-0.0000 ± 0.0000` (`+0.0140 ± 0.0097`) | `0.000 ± 0.000` (`-0.005 ± 0.005`) | `0.0360 ± 0.0038` (`-0.0732 ± 0.0110`) |
| effect | `[50,0,0,0,0,0]` | 50 | `-0.0177` | `0` (`0`) | `1.0000 ± 0.0000` (`+0.0084 ± 0.0044`) | `-0.0000 ± 0.0000` (`+0.0140 ± 0.0097`) | `0.000 ± 0.000` (`-0.005 ± 0.005`) | `0.0268 ± 0.0028` (`-0.0824 ± 0.0107`) |

## P16-C2 (`q=5`, `C=200`)

| Policy | Counts `[∅, 0..4]` | Cost | Value | Loss (rel) | Identical mass (vs random) | Log mass (vs random) | SHD (vs random) | Effect SE (vs random) |
|---|---|---:|---:|---:|---|---|---|---|
| observational | `[200,0,0,0,0,0]` | 200 | — | — | `1.0000 ± 0.0000` | `-0.0000 ± 0.0000` | `0.000 ± 0.000` | `0.0645 ± 0.0069` |
| random | seed-dependent | 200 | — | — | `0.9906 ± 0.0052` | `-0.0214 ± 0.0165` | `0.005 ± 0.005` | `0.2864 ± 0.0266` |
| parameter | `[200,0,0,0,0,0]` | 200 | `53.4841` | `0` (`0`) | `1.0000 ± 0.0000` (`+0.0094 ± 0.0052`) | `-0.0000 ± 0.0000` (`+0.0214 ± 0.0165`) | `0.000 ± 0.000` (`-0.005 ± 0.005`) | `0.0645 ± 0.0069` (`-0.2219 ± 0.0286`) |
| graph | `[200,0,0,0,0,0]` | 200 | `1.6673` | `0` (`0`) | `1.0000 ± 0.0000` (`+0.0094 ± 0.0052`) | `-0.0000 ± 0.0000` (`+0.0214 ± 0.0165`) | `0.000 ± 0.000` (`-0.005 ± 0.005`) | `0.0645 ± 0.0069` (`-0.2219 ± 0.0286`) |
| effect | `[200,0,0,0,0,0]` | 200 | `-0.0273` | `0` (`0`) | `1.0000 ± 0.0000` (`+0.0094 ± 0.0052`) | `-0.0000 ± 0.0000` (`+0.0214 ± 0.0165`) | `0.000 ± 0.000` (`-0.005 ± 0.005`) | `0.0645 ± 0.0069` (`-0.2219 ± 0.0286`) |

## P16-C3 (`q=8`, `C=100`)

| Policy | Counts `[∅, 0..7]` | Cost | Value | Loss (rel) | Identical mass (vs random) | Log mass (vs random) | SHD (vs random) | Effect SE (vs random) |
|---|---|---:|---:|---:|---|---|---|---|
| observational | `[100,0,0,0,0,0,0,0,0]` | 100 | — | — | `0.4938 ± 0.0029` | `-0.7133 ± 0.0111` | `0.030 ± 0.017` | `0.0234 ± 0.0024` |
| random | seed-dependent | 100 | — | — | `0.6237 ± 0.0167` | `-0.5745 ± 0.0358` | `0.460 ± 0.059` | `0.0653 ± 0.0056` |
| parameter | `[100,0,0,0,0,0,0,0,0]` | 100 | `33.5653` | `0` (`0`) | `0.4938 ± 0.0029` (`-0.1299 ± 0.0172`) | `-0.7133 ± 0.0111` (`-0.1389 ± 0.0382`) | `0.030 ± 0.017` (`-0.430 ± 0.062`) | `0.0234 ± 0.0024` (`-0.0419 ± 0.0060`) |
| graph | `[19,0,0,0,11,0,0,12,4]` | 100 | `1.5038` | `1.13e-4` (`7.53e-5`) | `0.6920 ± 0.0146` (`+0.0683 ± 0.0218`) | `-0.4730 ± 0.0450` (`+0.1015 ± 0.0562`) | `0.230 ± 0.045` (`-0.230 ± 0.074`) | `0.0354 ± 0.0030` (`-0.0300 ± 0.0061`) |
| effect | `[100,0,0,0,0,0,0,0,0]` | 100 | `-0.0237` | `0` (`0`) | `0.4938 ± 0.0029` (`-0.1299 ± 0.0172`) | `-0.7133 ± 0.0111` (`-0.1389 ± 0.0382`) | `0.030 ± 0.017` (`-0.430 ± 0.062`) | `0.0234 ± 0.0024` (`-0.0419 ± 0.0060`) |

## Findings

1. At 3:1 intervention-to-observation cost, `parameter` and `effect` place all budget on observational units in all three cases (zero rounding loss), while `graph` allocates 7 interventions on P16-C1 and 27 on P16-C3 with relative rounding loss at most `7.53e-5`.
2. On Effect SE, all three certified policies beat `random` by more than 2 standard errors on every case (paired z-scores from `-4.9` to `-7.8`), primarily because `random` spends nearly the whole budget on 3x-costly interventions and obtains roughly one-third as many samples.
3. On P16-C1 and P16-C2, none of the certified policies beats `random` by more than 2 standard errors on identical-class mass (z-scores `1.79` to `1.90`), log mass (`1.30` to `1.44`), or SHD (`-1.00`).
4. On P16-C3, `graph` beats `random` on identical-class mass (`+0.0683 ± 0.0218`, `z = 3.14`) but does not exceed 2 standard errors on log mass (`+0.1015 ± 0.0562`, `z = 1.81`).
5. On P16-C3, both `parameter` and `effect` are worse than `random` by more than 2 standard errors on identical-class mass (`-0.1299 ± 0.0172`, `z = -7.57`) and log mass (`-0.1389 ± 0.0382`, `z = -3.63`) because their all-observational allocations cannot separate Markov-equivalent rivals.
6. SHD cannot show missing separation on these cases because the true equivalence class contains more candidates (3 on C1/C2, 2 on C3) than any rival class (1), so unseparated ties still favor the true class under MAP selection.
