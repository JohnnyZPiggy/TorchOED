# P16 W95 Held-Out Evaluation — P16-C4 (#1877)

- Command: `.venv\Scripts\python.exe reports/p16-w95/run.py P16-C4` (one run, as-is; wall time `1.43 s`, seeds `0..4`).
- Environment: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, Python `3.14.6`, PyTorch `2.15.0+cpu`, 1 thread, float64; library SHA `33a18a8be7969aea0e628a75183a8a31c334b929`.
- Case: `P16-C4` (`q = 12`, `n = 200`, pair `4 -> 11`); identical class `{0, 1, 6}` (3 of 8 candidates; all rivals are singletons). `P16-C6` (nonlinear): `NOT_RUN` until the gate from [Math] #1856 and its implementation merge.
- Allocations `[empty, 0..11]`: `observational=[200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`; `random`=seed-dependent uniform single-node; `parameter=[0, 0, 0, 0, 0, 200, 0, 0, 0, 0, 0, 0, 0]`; `graph=[0, 103, 0, 0, 0, 0, 0, 0, 0, 97, 0, 0, 0]`; `effect=[0, 0, 0, 0, 0, 200, 0, 0, 0, 0, 0, 0, 0]`.

| Policy | Identical mass | SHD | Log mass | Effect SE | §267 [L, U] | §268 v |
|---|---:|---:|---:|---:|---|---:|
| observational | 0.7500 ± 0.0000 | 0.00 ± 0.00 | -0.2877 ± 0.0000 | 0.1443 ± 0.1803 | [1.386, 1.386] | 0.1990 |
| random | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.0412 ± 0.0447 | [1.647, 1.667] | 0.1920 |
| parameter | 0.7500 ± 0.0000 | 0.00 ± 0.00 | -0.2877 ± 0.0000 | 0.0540 ± 0.0648 | [1.386, 1.386] | 0.0820 |
| graph | 1.0000 ± 0.0000 | 0.00 ± 0.00 | -0.0000 ± 0.0000 | 0.1646 ± 0.1202 | [1.667, 1.667] | 0.1989 |
| effect | 0.7500 ± 0.0000 | 0.00 ± 0.00 | -0.2877 ± 0.0000 | 0.0540 ± 0.0648 | [1.386, 1.386] | 0.0820 |

- SHD cannot show missing separation when the true class has more candidates than its rivals (here three of eight); the class mass can (`0.7500` vs `1.0000`).
- `observational` does not beat `random` on graph separation (`0.7500` vs `1.0000` mass, `L` `1.386` vs `1.647`), realized 5-seed Effect SE (`0.1443` vs `0.0412`), or §268 `v` (`0.1990` vs `0.1920`).
- `parameter` does not beat `random` on graph separation (`0.7500` vs `1.0000` mass, `L` `1.386` vs `1.647`) or realized 5-seed Effect SE (`0.0540` vs `0.0412`), though it lowers §268 `v` (`0.0820` vs `0.1920`).
- `effect` (identical allocation to `parameter`) does not beat `random` on graph separation (`0.7500` vs `1.0000` mass, `L` `1.386` vs `1.647`) or realized 5-seed Effect SE (`0.0540` vs `0.0412`), though it lowers §268 `v` (`0.0820` vs `0.1920`).
- `graph` beats `random` on graph separation (`L` `1.667` vs `1.647`; mass `1.0000` vs `0.999988`), but does not beat `random` on realized 5-seed Effect SE (`0.1646` vs `0.0412`) or §268 `v` (`0.1989` vs `0.1920`).
