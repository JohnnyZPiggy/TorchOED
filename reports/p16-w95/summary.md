# P16 W95 Causal OED Benchmark (P16-C1..C3, #1852)

Environment: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, float64.
Command: `.venv\Scripts\python.exe reports/p16-w95/run.py` (wall time `2.66 s`, seeds `0..4`).

Note: `parameter` (§265) and `effect` (§268) know the true DAG and `sigma` (200 prior draws `w ~ N(0, 1)`, seed 95, `tau = 1`); `graph` (§267) uses the 8-candidate family with known candidate parameters.

## P16-C1 (q=5, n=50, pair=0->1)
Identifiability: candidates `[0, 5, 7]` induce identical interventional distributions across the entire menu (no design in the menu can separate them).
Integer allocations `[empty, 0..q-1]`: `observational`=[50, 0, 0, 0, 0, 0]; `random`=seed-dependent (uniform single-node); `parameter`=[0, 0, 0, 0, 0, 50]; `graph`=[5, 0, 0, 0, 25, 20]; `effect`=[17, 0, 0, 0, 17, 16].

| Policy | Identical mass | SHD | Log mass | Effect SE | §267 [L, U] | §268 v |
|---|---:|---:|---:|---:|---|---:|
| observational | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0146 ± 0.0179 | [1.664, 1.667] | 0.0177 |
| random | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0199 ± 0.0113 | [1.667, 1.667] | 0.0247 |
| parameter | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0146 ± 0.0179 | [1.664, 1.667] | 0.0177 |
| graph | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0439 ± 0.0674 | [1.667, 1.667] | 0.0177 |
| effect | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0634 ± 0.0451 | [1.667, 1.667] | 0.0177 |

## P16-C2 (q=5, n=200, pair=1->2)
Identifiability: candidates `[0, 2, 6]` induce identical interventional distributions across the entire menu (no design in the menu can separate them).
Integer allocations `[empty, 0..q-1]`: `observational`=[200, 0, 0, 0, 0, 0]; `random`=seed-dependent (uniform single-node); `parameter`=[200, 0, 0, 0, 0, 0]; `graph`=[66, 0, 0, 35, 99, 0]; `effect`=[200, 0, 0, 0, 0, 0].

| Policy | Identical mass | SHD | Log mass | Effect SE | §267 [L, U] | §268 v |
|---|---:|---:|---:|---:|---|---:|
| observational | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0401 ± 0.0569 | [1.667, 1.667] | 0.0273 |
| random | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0879 ± 0.1249 | [1.667, 1.667] | 0.0405 |
| parameter | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0401 ± 0.0569 | [1.667, 1.667] | 0.0273 |
| graph | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.2213 ± 0.2157 | [1.667, 1.667] | 0.0469 |
| effect | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0401 ± 0.0569 | [1.667, 1.667] | 0.0273 |

## P16-C3 (q=8, n=100, pair=6->4)
Identifiability: candidates `[0, 4]` induce identical interventional distributions across the entire menu (no design in the menu can separate them).
Integer allocations `[empty, 0..q-1]`: `observational`=[100, 0, 0, 0, 0, 0, 0, 0, 0]; `random`=seed-dependent (uniform single-node); `parameter`=[0, 0, 0, 0, 0, 0, 0, 100, 0]; `graph`=[0, 9, 0, 0, 11, 0, 0, 39, 41]; `effect`=[0, 0, 0, 0, 0, 0, 0, 100, 0].

| Policy | Identical mass | SHD | Log mass | Effect SE | §267 [L, U] | §268 v |
|---|---:|---:|---:|---:|---|---:|
| observational | 0.4994 ± 0.0013 | 0.00 ± 0.00 | -0.6943 ± 0.0025 | 0.0251 ± 0.0383 | [1.356, 1.386] | 0.0237 |
| random | 0.9914 ± 0.0150 | 0.00 ± 0.00 | -0.0087 ± 0.0153 | 0.0125 ± 0.0152 | [1.706, 1.902] | 0.0259 |
| parameter | 0.6666 ± 0.0001 | 0.00 ± 0.00 | -0.4056 ± 0.0002 | 0.0184 ± 0.0284 | [1.652, 1.667] | 0.0180 |
| graph | 0.9972 ± 0.0038 | 0.00 ± 0.00 | -0.0028 ± 0.0038 | 0.0109 ± 0.0104 | [1.837, 1.906] | 0.0231 |
| effect | 0.6666 ± 0.0001 | 0.00 ± 0.00 | -0.4056 ± 0.0002 | 0.0184 ± 0.0284 | [1.652, 1.667] | 0.0180 |

## Summary
1. With 5 seeds per case, no statistical significance claims are made.
2. On P16-C1 and P16-C2 all policies reach identical-class mass 1.0000; on P16-C3 `observational` (0.4994) and `parameter`/`effect` (0.6666) fail to separate all non-identical candidates while `graph` (0.9972) and `random` (0.9914) do.
3. `graph` (§267) achieves the highest §267 bound `L` and `effect` (§268) achieves the lowest surrogate variance `v` across all three cases.
4. On realized 5-seed Effect SE, `effect` does not beat `random` on P16-C1 (0.0634 vs 0.0199) or P16-C3 (0.0184 vs 0.0125), `graph` does not beat `random` on P16-C1 or P16-C2, and `parameter` does not beat `random` on P16-C3.
5. `P16-C4` and `P16-C6` (held-out) and `P16-C5` (nonlinear) are not run here.
