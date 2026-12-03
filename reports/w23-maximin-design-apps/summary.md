# W23 maximin_design on MM and Emax applications (#944)
Source `8119c68b9a53ab47c70895d801f9f4840d2969e1`; CPU AMD Ryzen 7 4800H (AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD), Python 3.14.6, torch 2.15.0+cpu, `torch.set_num_threads(1)`.
Inputs identical to #908 (MM, F 5x101x2) and #909 (Emax, F 5x101x3); defaults (`maximin_design(F, c)` with §164 away-step), no tuning.
| Instance | Crit | Support | Worst eff. lower | Ratio bound | Reason | Iters | Temp | Wall (s) | Best G1 local | Dense D check |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| mm | D | 5 | 0.888875 | 0.999485 | max_iter | 10000 | 6.10352e-05 | 53.829 | 0.830517 (local_D_K0.5) | PASS (min=0.888875) |
| mm | A | 10 | 0.758742 | 0.997881 | max_iter | 10000 | 0.000976562 | 58.766 | 0.675423 (local_D_K0.5) | info (min_D=0.797562) |
| emax | D | 10 | 0.890211 | 0.997363 | max_iter | 10000 | 0.000976562 | 51.995 | 0.789900 (local_D_ED502.0) | PASS (min=0.890211) |
| emax | A | 10 | 0.700158 | 0.994528 | max_iter | 10000 | 0.00195312 | 57.366 | 0.511394 (local_D_ED502.0) | info (min_D=0.846060) |
Wall times are informational only (single-threaded local CPU). Regenerate via `python reports/w23-maximin-design-apps/run.py`.
