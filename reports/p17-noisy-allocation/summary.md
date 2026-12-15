# P17 W99 measurement design under realistic noise (§270, #1897)

Environment: `{'cpu': 'AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD', 'python': '3.14.6', 'torch': '2.15.0+cpu'}` · Wall time: `0.31 s` · Command: `.venv\Scripts\python.exe examples/p17_noisy_allocation.py`

| Family, noise | uniform max / mean | nominal max / mean | average mean | worst max (iters) | oracle max |
|---|---|---|---:|---:|---:|
| z, none | 6.570000 / 6.373650 | 6.571926 / 5.971567 | 5.941521 | 6.363242 (4) | 6.359445 |
| z, (0.1, 0.02) | 10.156788 / 9.602924 | 10.024124 / 9.178627 | 9.159197 | 9.895685 (5) | 9.895685 |
| z, (0.3, 0.05) | 14.625507 / 13.856265 | 14.506282 / 13.469620 | 13.453130 | 14.395825 (5) | 14.395825 |
| tilt, none | 6.570000 / 6.373650 | 6.703107 / 6.268440 | 6.265595 | 6.549262 (4) | 6.534021 |
| tilt, (0.1, 0.02) | 10.099451 / 9.569327 | 10.189016 / 9.452506 | 9.449655 | 10.044118 (5) | 10.044118 |
| tilt, (0.3, 0.05) | 15.213943 / 14.123781 | 15.408107 / 14.034438 | 14.031125 | 15.039814 (6) | 15.036713 |

| State | Policy | Counts | Exact N·MSE | Sim N·MSE ± SE | Frac ‖r̂‖>1 | Naive bias ‖Δ‖ | Naive N·MSE |
|---:|---|---|---:|---:|---:|---:|---:|
| 11 | uniform | [1000, 1000, 1000] | 10.1568 | 10.1957 ± 0.0623 | 0.0003 | 0.1574 | 81.3 |
| 11 | worst | [1130, 1099, 771] | 9.8957 | 9.8736 ± 0.0577 | 0.0005 | 0.1575 | 81.1 |
| 0 | uniform | [1000, 1000, 1000] | 9.7572 | 9.7497 ± 0.0621 | 0.0000 | 0.0928 | 32.6 |
| 0 | worst | [1130, 1099, 771] | 9.2433 | 9.2391 ± 0.0567 | 0.0000 | 0.0930 | 32.3 |

All results are simulated in float64 on a single qubit with X, Y, Z settings.
Worst-case gains over `uniform` are small (0.3 % to 3.1 % in the worst case; up to 6.8 % on average with `average`), while `nominal` can be worse than `uniform` in the worst case (e.g. `tilt`, every noise level).
In the 20 000-repetition simulation at N = 3 000, unbiased noisy linear inversion matches the exact inverse-Fisher N·MSE within sampling error, whereas ignoring noise introduces a large bias (‖Δ‖ ≈ 0.09–0.16, N·MSE ≈ 32–81).
