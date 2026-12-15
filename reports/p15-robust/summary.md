# P15 Robust (Maximin) D–A Pareto Front (§264, #1823)

- Command: `.venv\Scripts\python.exe examples/p15_robust_front.py`
- Environment: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, `Windows-11-10.0.26300-SP0`, Python `3.14.6`, PyTorch `2.15.0+cpu`, `threads=8`
- Wall time: `4.83 s` | Solves: `5` (`tau = 0.01`, cap `40`, hit cap: `False`) | Final `delta`: `0.007717`

| `lambda` | `psi_D` | `psi_A` | `gap` | Active D | Active A | Nom `psi_D` | Nom `psi_A` |
|---:|---:|---:|---:|---|---|---:|---:|
| 0.000000 | -0.051457 | -0.055774 | 0.004996 | [3] | [2] | -0.096085 | -0.186023 |
| 0.514285 | -0.035748 | -0.064093 | 0.004999 | [2] | [3] | -0.064153 | -0.174477 |
| 0.723184 | -0.023536 | -0.085338 | 0.004994 | [2] | [3] | -0.050536 | -0.181165 |
| 0.875835 | -0.016180 | -0.115439 | 0.004980 | [2] | [3] | -0.042403 | -0.198792 |
| 1.000000 | -0.013768 | -0.154237 | 0.004996 | [2] | [3] | -0.039452 | -0.229961 |

Nominal scenario-1 designs lose up to `0.044628` in worst-case log D-efficiency (relative efficiency down to `0.9564`) and up to `0.130249` in worst-case log A-efficiency (relative efficiency down to `0.8779`) relative to the robust front at the same `lambda` values.
